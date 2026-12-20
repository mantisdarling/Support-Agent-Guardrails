"""Offline tests covering FastAPI endpoints, rate limiting, guardrails, and audit logs."""

import json
from types import SimpleNamespace
from fastapi.testclient import TestClient
from google.genai import types
from src.agent import AgentReplyResult
from src.api import create_app
from src.guardrails import SlidingWindowRateLimiter, apply_guardrails
from src.rag.chunker import chunk_text
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever
from src.tickets import build_ticket
from src.tools import set_active_retriever


class StubEmbedder:
    """Deterministic offline embedding stub mapping domain words to 4D unit vectors."""

    def __init__(self, model_name: str = "stub-embed-v1"):
        """Track encode call counts for cache hit assertions."""
        self.model_name = model_name
        self.document_calls = 0
        self.query_calls = 0

    def _encode_text(self, text: str):
        low = text.lower()
        return (
            1.0 if "refund" in low or "restocking" in low else 0.05,
            1.0 if "shipping" in low or "carrier" in low else 0.05,
            1.0 if "warranty" in low or "pixel" in low else 0.05,
            1.0 if "privacy" in low or "export" in low else 0.05,
        )

    def embed_documents(self, texts):
        """Return deterministic vectors for document chunks."""
        self.document_calls += 1
        return tuple(self._encode_text(t) for t in texts)

    def embed_query(self, query_text: str):
        """Return deterministic query vector."""
        self.query_calls += 1
        return self._encode_text(query_text)


class FakeModelsEndpoint:
    """Deterministic stub mimicking client.models.generate_content."""

    def __init__(self, scripted_responses):
        """Store ordered response list."""
        self._responses = list(scripted_responses)
        self.calls = 0

    def generate_content(self, model, contents, config):
        """Return scripted response or raise exception if scripted as Exception."""
        if self.calls >= len(self._responses):
            item = self._responses[-1]
        else:
            item = self._responses[self.calls]
            self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


class FakeGenaiClient:
    """Offline substitute for google.genai.Client."""

    def __init__(self, scripted_responses):
        """Expose fake models endpoint."""
        self.models = FakeModelsEndpoint(scripted_responses)


def _tool_response(calls):
    """Build mock model response requesting tool invocations."""
    function_calls = [SimpleNamespace(name=name, args=args) for name, args in calls]
    parts = [types.Part.from_function_call(name=name, args=args) for name, args in calls]
    candidate = SimpleNamespace(content=types.Content(role="model", parts=parts))
    return SimpleNamespace(candidates=[candidate], function_calls=function_calls, text=None)


def _text_response(text):
    """Build terminal mock model response."""
    candidate = SimpleNamespace(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
    )
    return SimpleNamespace(candidates=[candidate], function_calls=None, text=text)


def _install_stub_retriever(tmp_path):
    """Configure deterministic in memory retriever backed by StubEmbedder."""
    chunks = chunk_text(
        "[Refunds]\n30 day return window and 10 percent restocking fee.\n\n"
        "[Shipping]\n7 day wait before carrier claim.",
        source_file="refund_policy.txt",
    )
    stub = StubEmbedder()
    corpus = load_or_build_embedding_index(chunks, cache_path=tmp_path / "idx.json", embedder=stub)
    set_active_retriever(PolicyRetriever(corpus=corpus, embedder=stub, similarity_threshold=0.75))


def test_api_health_and_triage_success_with_audit_log(tmp_path):
    """Verify /triage returns grounded fields and appends structured JSONL log."""
    _install_stub_retriever(tmp_path)
    log_file = tmp_path / "requests.log"
    try:
        fake_client = FakeGenaiClient(
            [
                _tool_response(
                    [
                        ("classify_ticket_category", {"text": "Return monitor restocking fee"}),
                        ("search_policy_docs", {"query": "refund restocking fee", "top_k": 3}),
                    ]
                ),
                _text_response(
                    "Category: billing\n"
                    "Policy Citations: refund_policy.txt::chunk_00\n"
                    "Draft Reply: Within the 30 day return window, a 10 percent restocking fee applies."
                ),
            ]
        )
        client = TestClient(create_app(client=fake_client, log_path=log_file))

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/triage",
            json={
                "ticket_id": "TKT_API_1",
                "subject": "Return monitor",
                "body": "Can I return my monitor and is there a restocking fee?",
                "customer_email": "maya.kapoor@example.com",
                "order_id": "ORD_7001",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == "billing"
        assert "refund_policy.txt::chunk_00" in data["policy_citations"]
        assert "search_policy_docs" in data["tools_used"]
        assert data["guardrail_triggered"] is False
        assert data["latency_ms"] >= 0.0

        log_lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(log_lines) == 1
        entry = json.loads(log_lines[0])
        assert entry["ticket_id"] == "TKT_API_1"
        assert entry["category"] == "billing"
        assert "search_policy_docs" in entry["tools_called"]
    finally:
        set_active_retriever(None)


def test_api_rejects_malformed_requests_and_isolates_timeouts(tmp_path):
    """Verify empty body returns 422 JSON error and timeout returns 503 instead of 500."""
    timeout_client = FakeGenaiClient([TimeoutError("Upstream deadline exceeded")])
    client = TestClient(create_app(client=timeout_client, log_path=tmp_path / "req.log"))

    invalid = client.post(
        "/triage",
        json={"subject": "   ", "body": "", "customer_email": "bad_email"},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error_code"] == "invalid_request"

    timed_out = client.post(
        "/triage",
        json={
            "ticket_id": "TKT_TIMEOUT",
            "subject": "Shipping update",
            "body": "Checking delivery status for my order.",
            "customer_email": "maya.kapoor@example.com",
        },
    )
    assert timed_out.status_code == 503
    assert timed_out.json()["error_code"] == "upstream_timeout"


def test_api_rate_limiter_and_batch_endpoint(tmp_path):
    """Verify sliding window 429 enforcement and /triage/batch latency reporting."""
    _install_stub_retriever(tmp_path)
    try:
        fake_now = [100.0]
        limiter = SlidingWindowRateLimiter(
            max_requests=2,
            window_seconds=60,
            clock=lambda: fake_now[0],
        )
        fake_client = FakeGenaiClient(
            [
                _tool_response([("classify_ticket_category", {"text": "Order check shipping"})]),
                _text_response("Category: shipping\nPolicy Citations: none\nDraft Reply: On time."),
                _tool_response([("classify_ticket_category", {"text": "Order check shipping"})]),
                _text_response("Category: shipping\nPolicy Citations: none\nDraft Reply: Delivered."),
            ]
        )
        client = TestClient(
            create_app(
                client=fake_client,
                rate_limiter=limiter,
                log_path=tmp_path / "batch.log",
            )
        )

        batch_resp = client.post(
            "/triage/batch",
            json={
                "tickets": [
                    {
                        "ticket_id": "TKT_B1",
                        "subject": "Order check",
                        "body": "Where is my shipment today?",
                        "customer_email": "maya.kapoor@example.com",
                    },
                    {
                        "ticket_id": "TKT_B2",
                        "subject": "Second check",
                        "body": "Confirming shipping carrier status.",
                        "customer_email": "liam.chen@example.com",
                    },
                ]
            },
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total_tickets"] == 2
        assert batch_data["total_latency_ms"] >= 0.0
        assert len(batch_data["results"]) == 2

        single_ok = client.post(
            "/triage",
            json={
                "ticket_id": "TKT_RL1",
                "subject": "Shipping inquiry",
                "body": "When will my shipment arrive?",
                "customer_email": "maya.kapoor@example.com",
            },
        )
        assert single_ok.status_code == 200

        blocked = client.post(
            "/triage",
            json={
                "ticket_id": "TKT_RL2",
                "subject": "Shipping inquiry",
                "body": "Checking delivery timeline again.",
                "customer_email": "maya.kapoor@example.com",
            },
        )
        assert blocked.status_code == 429
        assert blocked.json()["error_code"] == "rate_limit_exceeded"
        assert "Retry-After" in blocked.headers

        fake_now[0] += 61.0
        recovered = client.post(
            "/triage",
            json={
                "ticket_id": "TKT_RL3",
                "subject": "Shipping inquiry",
                "body": "Checking after window reset.",
                "customer_email": "maya.kapoor@example.com",
            },
        )
        assert recovered.status_code == 200
    finally:
        set_active_retriever(None)


def test_guardrails_escalate_low_confidence_and_zero_tool_policy_tickets():
    """Verify guardrails force escalate_to_human instead of guessing."""
    ambiguous_ticket = build_ticket(
        ticket_id="TKT_LOW",
        subject="Follow up needed",
        body="Please review my note before Friday.",
        customer_email="maya.kapoor@example.com",
    )
    low_conf_raw = AgentReplyResult(
        ticket_id="TKT_LOW",
        suggested_category="other",
        classifier_confidence=0.0,
        policy_citations=(),
        unverified_citations=(),
        retrieved_chunks=(),
        retrieval_called=False,
        retrieval_weak_match=False,
        tools_called=("classify_ticket_category",),
        tool_trace=(),
        draft_reply="Sure, I have updated your account.",
        escalated=False,
        escalation_reason=None,
        rounds_used=2,
        hit_safety_cap=False,
        latency_ms=15.0,
        model_name="m",
    )
    low_outcome = apply_guardrails(ambiguous_ticket, low_conf_raw)
    assert low_outcome.triggered is True
    assert "low_classification_confidence" in low_outcome.reasons
    assert low_outcome.result.escalated is True
    assert "escalate_to_human" in low_outcome.result.tools_called

    policy_ticket = build_ticket(
        ticket_id="TKT_ZERO",
        subject="Refund policy question",
        body="Do I pay a restocking fee on this refund?",
        customer_email="maya.kapoor@example.com",
    )
    zero_tool_raw = AgentReplyResult(
        ticket_id="TKT_ZERO",
        suggested_category="billing",
        classifier_confidence=1.0,
        policy_citations=(),
        unverified_citations=(),
        retrieved_chunks=(),
        retrieval_called=False,
        retrieval_weak_match=False,
        tools_called=(),
        tool_trace=(),
        draft_reply="No fee applies.",
        escalated=False,
        escalation_reason=None,
        rounds_used=1,
        hit_safety_cap=False,
        latency_ms=12.0,
        model_name="m",
    )
    zero_outcome = apply_guardrails(policy_ticket, zero_tool_raw)
    assert zero_outcome.triggered is True
    assert "policy_ticket_without_retrieval" in zero_outcome.reasons
    assert zero_outcome.result.escalated is True
