"""Hash keyed vector cache and Gemini embedding client."""

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Dict, List, Optional, Sequence, Tuple
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from src.config import get_embed_model_name, get_gemini_api_key
from src.rag.chunker import PolicyChunk

DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parent.parent.parent / "cache" / "policy_embeddings.json"
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheStats:
    """Telemetry summary for embedding cache hits, misses, and API calls."""

    total_chunks: int
    cache_hits: int
    cache_misses: int
    api_calls: int
    dimensions: int


@dataclass(frozen=True)
class IndexedCorpus:
    """Immutable indexed corpus pairing policy chunks with frozen vectors."""

    chunks: Tuple[PolicyChunk, ...]
    vectors: MappingProxyType
    stats: CacheStats
    model_name: str
    cache_path: str


def _extract_retry_delay(error: Exception, default_seconds: float = 60.0):
    """Extract retry delay hint from rate limit errors."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error), flags=re.IGNORECASE)
    if match:
        return max(float(match.group(1)) + 2.0, 5.0)
    return default_seconds


class GeminiEmbeddingClient:
    """Wrapper around google_genai embed_content with task types and backoff."""

    def __init__(
        self,
        client: Optional[genai.Client] = None,
        model_name: Optional[str] = None,
        max_retries: int = 3,
    ):
        """Initialize embedding client and model identifier."""
        self._client = client
        self.model_name = model_name or get_embed_model_name()
        self._max_retries = max_retries

    def _ensure_client(self):
        """Construct genai.Client lazily when an uncached embedding call occurs."""
        if self._client is None:
            self._client = genai.Client(api_key=get_gemini_api_key())
        return self._client

    def _call_with_backoff(self, contents: Sequence[str], task_type: str):
        """Invoke embed_content with bounded retries on HTTP 429 rate limits."""
        client = self._ensure_client()
        config = types.EmbedContentConfig(task_type=task_type)
        for attempt in range(self._max_retries + 1):
            try:
                return client.models.embed_content(
                    model=self.model_name,
                    contents=list(contents),
                    config=config,
                )
            except genai_errors.APIError as api_error:
                is_rate_limit = (
                    getattr(api_error, "code", None) == 429
                    or "429" in str(api_error)
                )
                if not is_rate_limit or attempt >= self._max_retries:
                    raise
                wait_seconds = _extract_retry_delay(api_error)
                logger.warning(
                    "Embedding rate limit on %s, waiting %.1f seconds before retry %d",
                    self.model_name,
                    wait_seconds,
                    attempt + 1,
                )
                time.sleep(wait_seconds)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 16):
        """Embed document chunks with RETRIEVAL_DOCUMENT task framing."""
        if not texts:
            return ()

        vectors: List[Tuple[float, ...]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._call_with_backoff(batch, task_type="RETRIEVAL_DOCUMENT")
            for item in response.embeddings:
                vectors.append(tuple(float(v) for v in item.values))
        return tuple(vectors)

    def embed_query(self, query_text: str):
        """Embed search queries with RETRIEVAL_QUERY task framing."""
        response = self._call_with_backoff([query_text], task_type="RETRIEVAL_QUERY")
        return tuple(float(v) for v in response.embeddings[0].values)


def _read_cache_file(cache_path: Path, expected_model: str):
    """Load cached hash to vector mappings if model matches."""
    if not cache_path.exists():
        return {}

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as read_error:
        logger.warning("Ignoring unreadable embedding cache %s: %s", cache_path, read_error)
        return {}

    if payload.get("model") != expected_model:
        return {}

    raw_vectors = payload.get("vectors", {})
    if not isinstance(raw_vectors, dict):
        return {}

    parsed: Dict[str, Tuple[float, ...]] = {}
    for chunk_hash, values in raw_vectors.items():
        if isinstance(chunk_hash, str) and isinstance(values, list) and values:
            parsed[chunk_hash] = tuple(float(v) for v in values)
    return parsed


def _write_cache_file(
    cache_path: Path,
    model_name: str,
    vectors_by_hash: Dict[str, Tuple[float, ...]],
):
    """Write hash keyed embedding vectors atomically to JSON."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "model": model_name,
        "dimensions": len(next(iter(vectors_by_hash.values()), ())),
        "vectors": {k: list(v) for k, v in vectors_by_hash.items()},
    }
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    tmp_path.replace(cache_path)


def load_or_build_embedding_index(
    chunks: Sequence[PolicyChunk],
    cache_path: Optional[Path] = None,
    embedder: Optional[GeminiEmbeddingClient] = None,
):
    """Reuse cached chunk vectors by SHA256 hash and embed only uncached chunks."""
    active_embedder = embedder or GeminiEmbeddingClient()
    target_cache = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    cached_vectors = _read_cache_file(target_cache, expected_model=active_embedder.model_name)

    resolved_vectors: Dict[str, Tuple[float, ...]] = {}
    missing_chunks: List[PolicyChunk] = []

    for chunk in chunks:
        if chunk.content_hash in cached_vectors:
            resolved_vectors[chunk.content_hash] = cached_vectors[chunk.content_hash]
        else:
            missing_chunks.append(chunk)

    cache_hits = len(chunks) - len(missing_chunks)
    cache_misses = len(missing_chunks)
    api_calls = 0

    if missing_chunks:
        new_vectors = active_embedder.embed_documents([c.text for c in missing_chunks])
        api_calls = (len(missing_chunks) + 15) // 16
        for chunk, vec in zip(missing_chunks, new_vectors):
            resolved_vectors[chunk.content_hash] = vec
        _write_cache_file(target_cache, active_embedder.model_name, resolved_vectors)
    elif not target_cache.exists() and resolved_vectors:
        _write_cache_file(target_cache, active_embedder.model_name, resolved_vectors)

    dimensions = len(next(iter(resolved_vectors.values()), ()))
    stats = CacheStats(
        total_chunks=len(chunks),
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        api_calls=api_calls,
        dimensions=dimensions,
    )

    return IndexedCorpus(
        chunks=tuple(chunks),
        vectors=MappingProxyType(resolved_vectors),
        stats=stats,
        model_name=active_embedder.model_name,
        cache_path=str(target_cache),
    )
