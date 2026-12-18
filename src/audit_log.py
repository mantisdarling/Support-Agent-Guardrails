"""Thread safe JSONL request logger recording triage outcomes for post run review."""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from src.guardrails import GuardrailOutcome

DEFAULT_LOG_PATH = (
    Path(__file__).resolve().parent.parent / "logs" / "triage_requests.log"
)

_LOG_WRITE_LOCK = threading.Lock()


def build_log_entry(outcome: GuardrailOutcome, source: str = "api"):
    """Construct a structured dictionary log record from a guarded triage outcome."""
    result = outcome.result
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "ticket_id": result.ticket_id,
        "category": result.suggested_category,
        "classifier_confidence": result.classifier_confidence,
        "tools_called": list(result.tools_called),
        "policy_citations": list(result.policy_citations),
        "guardrail_triggered": outcome.triggered,
        "guardrail_reasons": list(outcome.reasons),
        "escalated": result.escalated,
        "latency_ms": result.latency_ms,
    }


def append_triage_log(
    outcome: GuardrailOutcome,
    log_path: Optional[Path] = None,
    source: str = "api",
):
    """Append one JSON line triage record atomically to the configured local log file."""
    target = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    entry = build_log_entry(outcome=outcome, source=source)
    serialized = json.dumps(entry, ensure_ascii=True)

    with _LOG_WRITE_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")

    return entry
