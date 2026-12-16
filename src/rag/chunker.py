"""Section aware policy chunker and SHA256 content hashing."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent.parent.parent / "policies"
DEFAULT_MAX_WORDS = 220
DEFAULT_OVERLAP_WORDS = 35


@dataclass(frozen=True)
class PolicyChunk:
    """Immutable policy document chunk carrying provenance and content hash."""

    chunk_id: str
    source_file: str
    section_heading: str
    chunk_index: int
    text: str
    word_count: int
    content_hash: str


def compute_content_hash(source_file: str, chunk_text_body: str):
    """Return deterministic SHA256 hex digest over source filename and text."""
    payload = f"{source_file.strip()}::{chunk_text_body.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_heading_and_body(paragraph: str):
    """Extract bracketed section heading when present alongside paragraph text."""
    lines = [line.strip() for line in paragraph.strip().splitlines() if line.strip()]
    if not lines:
        return "General", ""
    heading_match = re.match(r"^\[(.+)\]$", lines[0])
    if heading_match:
        heading = heading_match.group(1).strip()
        body = " ".join(lines[1:]).strip()
        return heading, f"{heading}: {body}" if body else heading
    return "General", " ".join(lines)


def _split_long_text(words: List[str], max_words: int, overlap_words: int):
    """Split oversized word sequences into overlapping windows."""
    step = max(1, max_words - overlap_words)
    windows = []
    start = 0
    while start < len(words):
        window = words[start : start + max_words]
        windows.append(" ".join(window))
        if start + max_words >= len(words):
            break
        start += step
    return windows


def chunk_text(
    text: str,
    source_file: str = "policy.txt",
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
):
    """Split policy text into focused chunks preserving section boundaries."""
    if max_words < 10:
        raise ValueError("max_words must be at least 10")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be non negative and smaller than max_words")

    cleaned = text.strip()
    if not cleaned:
        return ()

    paragraphs = [block.strip() for block in re.split(r"\r?\n\s*\r?\n", cleaned) if block.strip()]
    chunks: List[PolicyChunk] = []
    chunk_index = 0

    for paragraph in paragraphs:
        heading, normalized_body = _extract_heading_and_body(paragraph)
        if not normalized_body:
            continue

        words = normalized_body.split()
        pieces = (
            [normalized_body]
            if len(words) <= max_words
            else _split_long_text(words, max_words=max_words, overlap_words=overlap_words)
        )

        for piece in pieces:
            piece_words = piece.split()
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{source_file}::chunk_{chunk_index:02d}",
                    source_file=source_file,
                    section_heading=heading,
                    chunk_index=chunk_index,
                    text=piece,
                    word_count=len(piece_words),
                    content_hash=compute_content_hash(source_file, piece),
                )
            )
            chunk_index += 1

    return tuple(chunks)


def load_policy_chunks(
    policies_dir: Optional[Path] = None,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
):
    """Read and chunk every policy text file in sorted order."""
    target_dir = Path(policies_dir) if policies_dir is not None else DEFAULT_POLICIES_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Policy directory not found: {target_dir}")

    all_chunks: List[PolicyChunk] = []
    for file_path in sorted(target_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8")
        all_chunks.extend(
            chunk_text(
                text=raw_text,
                source_file=file_path.name,
                max_words=max_words,
                overlap_words=overlap_words,
            )
        )

    return tuple(all_chunks)
