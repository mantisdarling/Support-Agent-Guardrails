"""Runtime configuration for credentials, model selection, rate limits, and guardrails."""

import os
from dotenv import load_dotenv

load_dotenv()

PLACEHOLDER_KEY = "your_api_key_here"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_SIMILARITY_THRESHOLD = 0.68
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.55
DEFAULT_RATE_LIMIT_MAX_REQUESTS = 30
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60


def get_gemini_api_key():
    """Retrieve and validate the Gemini API key from environment variables.

    Rejects missing, whitespace only, or placeholder tokens and raises RuntimeError
    without exposing credential values.
    """
    raw_key = os.getenv("GEMINI_API_KEY")
    if raw_key is None:
        raise RuntimeError("GEMINI_API_KEY environment variable is not configured")

    sanitized_key = raw_key.strip()
    if not sanitized_key:
        raise RuntimeError("GEMINI_API_KEY environment variable contains only whitespace")

    if sanitized_key == PLACEHOLDER_KEY:
        raise RuntimeError("GEMINI_API_KEY is configured with placeholder value")

    return sanitized_key


def get_model_name():
    """Return the configured Gemini chat model identifier with fallback."""
    configured = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return configured or DEFAULT_MODEL


def get_embed_model_name():
    """Return the configured Gemini embedding model identifier with fallback."""
    configured = os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip()
    return configured or DEFAULT_EMBED_MODEL


def get_similarity_threshold():
    """Return the minimum cosine similarity threshold for policy retrieval matches."""
    raw = os.getenv("POLICY_SIMILARITY_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_SIMILARITY_THRESHOLD
    parsed = float(raw)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError("POLICY_SIMILARITY_THRESHOLD must be between 0.0 and 1.0")
    return parsed


def get_low_confidence_threshold():
    """Return the minimum classifier confidence required to avoid forced escalation."""
    raw = os.getenv("LOW_CONFIDENCE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_LOW_CONFIDENCE_THRESHOLD
    parsed = float(raw)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError("LOW_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")
    return parsed


def get_rate_limit_settings():
    """Return configured sliding window API rate limit tuple (max_requests, window_seconds)."""
    raw_max = os.getenv("RATE_LIMIT_MAX_REQUESTS", "").strip()
    raw_win = os.getenv("RATE_LIMIT_WINDOW_SECONDS", "").strip()
    max_requests = int(raw_max) if raw_max else DEFAULT_RATE_LIMIT_MAX_REQUESTS
    window_seconds = int(raw_win) if raw_win else DEFAULT_RATE_LIMIT_WINDOW_SECONDS
    if max_requests < 1 or window_seconds < 1:
        raise ValueError("Rate limit parameters must be positive integers")
    return max_requests, window_seconds
