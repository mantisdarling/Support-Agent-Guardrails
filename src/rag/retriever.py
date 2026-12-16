"""Cosine similarity policy retriever with confidence thresholding."""

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
from src.config import get_similarity_threshold
from src.rag.chunker import load_policy_chunks
from src.rag.embedder import (
    GeminiEmbeddingClient,
    IndexedCorpus,
    load_or_build_embedding_index,
)


@dataclass(frozen=True)
class SearchHit:
    """Immutable search result representing one ranked policy chunk."""

    chunk_id: str
    source_file: str
    section_heading: str
    score: float
    text: str


@dataclass(frozen=True)
class RetrievalResponse:
    """Structured retrieval result carrying ranked chunks and weak match status."""

    query: str
    top_k: int
    hits: Tuple[SearchHit, ...]
    top_score: float
    weak_match: bool
    similarity_threshold: float


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]):
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        raise ValueError("Vectors must be non empty and have matching dimensions")

    dot_product = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class PolicyRetriever:
    """Semantic retriever querying cached policy chunk vectors by cosine similarity."""

    def __init__(
        self,
        corpus: Optional[IndexedCorpus] = None,
        embedder: Optional[GeminiEmbeddingClient] = None,
        similarity_threshold: Optional[float] = None,
    ):
        """Initialize retriever with an existing corpus or lazy policy index."""
        self.embedder = embedder or GeminiEmbeddingClient()
        self._corpus = corpus
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else get_similarity_threshold()
        )

    @property
    def corpus(self):
        """Return the indexed policy corpus, loading or building cache on first use."""
        if self._corpus is None:
            chunks = load_policy_chunks()
            self._corpus = load_or_build_embedding_index(chunks, embedder=self.embedder)
        return self._corpus

    def search(
        self,
        query_text: str,
        top_k: int = 3,
        query_vector: Optional[Sequence[float]] = None,
    ):
        """Retrieve top_k policy chunks ranked by cosine similarity to query_text."""
        cleaned_query = query_text.strip()
        if len(cleaned_query) < 3:
            raise ValueError("query_text must contain at least 3 non whitespace characters")
        if top_k < 1 or top_k > 10:
            raise ValueError("top_k must be between 1 and 10")

        active_corpus = self.corpus
        active_vector = (
            tuple(float(v) for v in query_vector)
            if query_vector is not None
            else self.embedder.embed_query(cleaned_query)
        )

        scored = []
        for chunk in active_corpus.chunks:
            chunk_vec = active_corpus.vectors.get(chunk.content_hash)
            if chunk_vec is None:
                continue
            score = round(cosine_similarity(active_vector, chunk_vec), 4)
            scored.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    section_heading=chunk.section_heading,
                    score=score,
                    text=chunk.text,
                )
            )

        scored.sort(key=lambda hit: hit.score, reverse=True)
        top_hits = tuple(scored[:top_k])
        top_score = top_hits[0].score if top_hits else 0.0
        weak_match = top_score < self.similarity_threshold

        return RetrievalResponse(
            query=cleaned_query,
            top_k=top_k,
            hits=top_hits,
            top_score=top_score,
            weak_match=weak_match,
            similarity_threshold=self.similarity_threshold,
        )
