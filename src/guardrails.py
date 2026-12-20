"""Runtime guardrails: rate limiting, low confidence escalation, and safe error isolation."""

import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Deque, Dict, Optional, Tuple
from google import genai
from google.genai import errors as genai_errors
from src.agent import AgentReplyResult, run_policy_agent
from src.config import get_low_confidence_threshold, get_rate_limit_settings
from src.tickets import SupportTicket
from src.tools import classify_ticket_category, escalate_to_human

POLICY_TOPIC_PATTERN = re.compile(
    r"\b("
    r"refund|return|restocking|fee|policy|deadline|window|warranty|privacy|"
    r"gdpr|export|deletion|claim|reroute|address|price match|bitcoin|usdc|"
    r"customs|final sale|replacement"
    r")\b",
    flags=re.IGNORECASE,
)

logger = logging.getLogger(__name__)


class TriageExecutionError(Exception):
    """Sanitized service exception mapped cleanly to HTTP error payloads."""

    def __init__(self, status_code: int, error_code: str, message: str):
        """Store HTTP status, machine error code, and human readable message."""
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class RateLimitDecision:
    """Immutable decision from sliding window rate limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int


@dataclass(frozen=True)
class GuardrailOutcome:
    """Immutable result wrapping post execution guardrail status and final result."""

    triggered: bool
    reasons: Tuple[str, ...]
    result: AgentReplyResult


class SlidingWindowRateLimiter:
    """Thread safe sliding window request rate limiter keyed by client identifier."""

    def __init__(
        self,
        max_requests: Optional[int] = None,
        window_seconds: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Initialize capacity, window size, and monotonic clock callable."""
        default_max, default_win = get_rate_limit_settings()
        self.max_requests = max_requests if max_requests is not None else default_max
        self.window_seconds = window_seconds if window_seconds is not None else default_win
        if self.max_requests < 1 or self.window_seconds < 1:
            raise ValueError("Rate limit capacity and window must be positive")
        self._clock = clock
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def reset(self):
        """Clear all recorded request timestamps."""
        with self._lock:
            self._buckets.clear()

    def check_and_record(self, client_key: str):
        """Check whether client_key is within budget and record timestamp if allowed."""
        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._buckets.setdefault(client_key, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                oldest = timestamps[0]
                retry_after = max(1, math.ceil(self.window_seconds - (now - oldest)))
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            timestamps.append(now)
            remaining = max(0, self.max_requests - len(timestamps))
            return RateLimitDecision(
                allowed=True,
                remaining=remaining,
                retry_after_seconds=0,
            )


def is_policy_related_ticket(ticket: SupportTicket):
    """Return True when ticket subject or body references policy covered topics."""
    combined = f"{ticket.subject} {ticket.body}"
    return bool(POLICY_TOPIC_PATTERN.search(combined))


def apply_guardrails(
    ticket: SupportTicket,
    result: AgentReplyResult,
    low_confidence_threshold: Optional[float] = None,
):
    """Enforce deterministic confidence and grounding guardrails on agent output."""
    threshold = (
        low_confidence_threshold
        if low_confidence_threshold is not None
        else get_low_confidence_threshold()
    )
    reasons = []

    if (
        is_policy_related_ticket(ticket)
        and not result.escalated
        and (len(result.tools_called) == 0 or not result.retrieval_called)
    ):
        reasons.append("policy_ticket_without_retrieval")

    effective_confidence = result.classifier_confidence
    if effective_confidence is None:
        fallback_cls = classify_ticket_category(f"{ticket.subject} {ticket.body}")
        effective_confidence = float(fallback_cls.get("confidence", 0.0))

    has_strong_policy_grounding = bool(
        result.policy_citations and not result.retrieval_weak_match
    )
    if effective_confidence < threshold and not has_strong_policy_grounding:
        reasons.append("low_classification_confidence")

    if result.unverified_citations:
        reasons.append("unverified_policy_citations")

    if (
        result.retrieval_weak_match
        and not result.escalated
        and "cannot confirm" not in result.draft_reply.lower()
    ):
        reasons.append("ungrounded_reply_on_weak_match")

    if not reasons:
        return GuardrailOutcome(triggered=False, reasons=(), result=result)

    reason_text = f"Guardrail enforced escalation ({', '.join(reasons)})"
    logger.warning("Ticket %s %s", ticket.ticket_id, reason_text)

    updated_tools = result.tools_called
    if not result.escalated:
        esc_payload = escalate_to_human(reason_text)
        if "escalate_to_human" not in updated_tools:
            updated_tools = (*updated_tools, "escalate_to_human")
        esc_id = esc_payload.get("escalation_id", "PENDING")
        safe_reply = (
            f"I cannot confirm an automated resolution with sufficient confidence "
            f"and have escalated your ticket to a human specialist ({esc_id}) for review."
        )
        guarded_result = replace(
            result,
            escalated=True,
            escalation_reason=reason_text,
            tools_called=updated_tools,
            draft_reply=safe_reply,
        )
    else:
        guarded_result = replace(
            result,
            escalation_reason=result.escalation_reason or reason_text,
        )

    return GuardrailOutcome(
        triggered=True,
        reasons=tuple(reasons),
        result=guarded_result,
    )


def execute_guarded_triage(
    ticket: SupportTicket,
    client: Optional[genai.Client] = None,
    show_panels: bool = False,
    low_confidence_threshold: Optional[float] = None,
):
    """Run shared triage agent inside exception boundary and enforce guardrails."""
    try:
        raw_result = run_policy_agent(
            ticket,
            client=client,
            show_panels=show_panels,
        )
    except TimeoutError as timeout_err:
        raise TriageExecutionError(
            status_code=503,
            error_code="upstream_timeout",
            message=f"Support triage timed out: {str(timeout_err)}",
        ) from timeout_err
    except genai_errors.APIError as api_err:
        code = getattr(api_err, "code", None)
        status_code = 503 if code in {429, 500, 502, 503, 504} else 502
        raise TriageExecutionError(
            status_code=status_code,
            error_code="model_api_error",
            message="Upstream language model service failed to process the ticket",
        ) from api_err
    except Exception as exc:
        raise TriageExecutionError(
            status_code=502,
            error_code="triage_execution_failure",
            message=f"Triage execution failed cleanly: {str(exc)}",
        ) from exc

    return apply_guardrails(
        ticket=ticket,
        result=raw_result,
        low_confidence_threshold=low_confidence_threshold,
    )
