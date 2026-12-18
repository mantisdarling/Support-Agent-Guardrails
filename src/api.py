"""Thin FastAPI service exposing guarded support triage and batch endpoints."""

import time
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google import genai
from pydantic import BaseModel, Field, field_validator
from src.audit_log import append_triage_log
from src.config import get_embed_model_name, get_model_name
from src.guardrails import (
    SlidingWindowRateLimiter,
    TriageExecutionError,
    execute_guarded_triage,
)
from src.tickets import build_ticket


class TriageRequestPayload(BaseModel):
    """Inbound HTTP payload for single support ticket triage."""

    ticket_id: str = Field(default="TKT_API", min_length=3, max_length=32)
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=5, max_length=4000)
    customer_email: str = Field(min_length=5, max_length=254)
    order_id: Optional[str] = Field(default=None, max_length=32)

    @field_validator("ticket_id", "subject", "body")
    @classmethod
    def reject_blank_text(cls, value: str):
        """Strip whitespace and reject empty ticket text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned

    @field_validator("customer_email")
    @classmethod
    def sanitize_email(cls, value: str):
        """Normalize email casing and validate domain presence."""
        cleaned = value.strip().lower()
        local, sep, domain = cleaned.partition("@")
        if not sep or not local or "." not in domain:
            raise ValueError("Malformed customer email address")
        return cleaned

    @field_validator("order_id")
    @classmethod
    def sanitize_order_id(cls, value: Optional[str]):
        """Normalize optional order identifier casing."""
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if not cleaned.replace("_", "").isalnum():
            raise ValueError("Malformed order identifier format")
        return cleaned


class BatchTriageRequestPayload(BaseModel):
    """Inbound HTTP payload for sequential batch triage evaluation."""

    tickets: List[TriageRequestPayload] = Field(min_length=1, max_length=25)


class TriageResponsePayload(BaseModel):
    """Structured triage response returned by POST /triage."""

    ticket_id: str
    category: str
    draft_reply: str
    tools_used: List[str]
    policy_citations: List[str]
    classifier_confidence: Optional[float]
    escalated: bool
    escalation_reason: Optional[str]
    guardrail_triggered: bool
    guardrail_reasons: List[str]
    latency_ms: float


class BatchTriageResponsePayload(BaseModel):
    """Aggregate response returned by POST /triage/batch with timing breakdown."""

    total_tickets: int
    total_latency_ms: float
    results: List[TriageResponsePayload]


def _outcome_to_response(outcome):
    """Convert GuardrailOutcome into API response schema."""
    res = outcome.result
    return TriageResponsePayload(
        ticket_id=res.ticket_id,
        category=res.suggested_category,
        draft_reply=res.draft_reply,
        tools_used=list(res.tools_called),
        policy_citations=list(res.policy_citations),
        classifier_confidence=res.classifier_confidence,
        escalated=res.escalated,
        escalation_reason=res.escalation_reason,
        guardrail_triggered=outcome.triggered,
        guardrail_reasons=list(outcome.reasons),
        latency_ms=res.latency_ms,
    )


def create_app(
    client: Optional[genai.Client] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    log_path: Optional[Path] = None,
):
    """Construct configured FastAPI instance sharing the core guarded triage pipeline."""
    api = FastAPI(
        title="Support Triage Guardrails API",
        version="1.0.0",
        description="Policy grounded support ticket triage service with evals and guardrails",
    )
    limiter = rate_limiter or SlidingWindowRateLimiter()
    api.state.rate_limiter = limiter
    api.state.genai_client = client
    api.state.log_path = log_path

    @api.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """Return a clean structured JSON payload on invalid ticket inputs."""
        sanitized_details = [
            {
                "field": ".".join(str(part) for part in err.get("loc", ())),
                "message": str(err.get("msg", "Invalid field value")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error_code": "invalid_request",
                "message": "Ticket payload validation failed",
                "details": sanitized_details,
            },
        )

    @api.exception_handler(TriageExecutionError)
    async def triage_error_handler(request: Request, exc: TriageExecutionError):
        """Map guarded upstream or tool execution failures cleanly without 500 crashes."""
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error_code": exc.error_code,
                "message": exc.message,
            },
        )

    def _enforce_rate_limit(request: Request):
        """Check sliding window budget for client host and return 429 JSON if exceeded."""
        client_host = request.client.host if request.client else "unknown"
        decision = api.state.rate_limiter.check_and_record(client_host)
        if not decision.allowed:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(decision.retry_after_seconds)},
                content={
                    "status": "error",
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many triage requests; retry shortly",
                    "retry_after_seconds": decision.retry_after_seconds,
                },
            )
        return None

    @api.get("/health")
    def health_check():
        """Report service readiness and active model configuration."""
        return {
            "status": "ok",
            "chat_model": get_model_name(),
            "embedding_model": get_embed_model_name(),
        }

    @api.post("/triage", response_model=TriageResponsePayload)
    def triage_ticket(payload: TriageRequestPayload, request: Request):
        """Triage a single support ticket using the shared guarded agent pipeline."""
        limited = _enforce_rate_limit(request)
        if limited is not None:
            return limited

        ticket = build_ticket(
            ticket_id=payload.ticket_id,
            subject=payload.subject,
            body=payload.body,
            customer_email=payload.customer_email,
            order_id=payload.order_id,
        )
        outcome = execute_guarded_triage(
            ticket=ticket,
            client=api.state.genai_client,
            show_panels=False,
        )
        append_triage_log(outcome=outcome, log_path=api.state.log_path, source="api")
        return _outcome_to_response(outcome)

    @api.post("/triage/batch", response_model=BatchTriageResponsePayload)
    def triage_ticket_batch(payload: BatchTriageRequestPayload, request: Request):
        """Triage a batch of tickets sequentially and report total and per ticket timing."""
        limited = _enforce_rate_limit(request)
        if limited is not None:
            return limited

        batch_start = time.perf_counter()
        batch_results: List[TriageResponsePayload] = []

        for item in payload.tickets:
            ticket = build_ticket(
                ticket_id=item.ticket_id,
                subject=item.subject,
                body=item.body,
                customer_email=item.customer_email,
                order_id=item.order_id,
            )
            outcome = execute_guarded_triage(
                ticket=ticket,
                client=api.state.genai_client,
                show_panels=False,
            )
            append_triage_log(
                outcome=outcome,
                log_path=api.state.log_path,
                source="api_batch",
            )
            batch_results.append(_outcome_to_response(outcome))

        total_latency_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
        return BatchTriageResponsePayload(
            total_tickets=len(batch_results),
            total_latency_ms=total_latency_ms,
            results=batch_results,
        )

    return api


app = create_app()
