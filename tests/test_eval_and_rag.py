"""Offline unit tests covering evaluation scoring, RAG cache, config guards, and safety cap."""

import json
import logging
from dataclasses import FrozenInstanceError
from types import MappingProxyType
import pytest
from google.genai import errors as genai_errors
from evaluate import compute_eval_summary, load_eval_cases, run_evaluation, score_eval_case
from src.agent import AgentReplyResult, run_policy_agent
from src.config import (
    get_gemini_api_key,
    get_low_confidence_threshold,
    get_rate_limit_settings,
)
from src.database import CUSTOMERS, ORDERS
from src.guardrails import GuardrailOutcome
from src.rag.chunker import chunk_text, load_policy_chunks
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever, cosine_similarity
from src.tickets import build_ticket
from src.tools import TOOL_REGISTRY, set_active_retriever
from tests.test_api_and_guardrails import (
    FakeGenaiClient,
    StubEmbedder,
    _text_response,
    _tool_response,
)


def test_eval_tickets_dataset_and_scoring_logic():
    """Verify eval_tickets.json has at least 10 cases and scorer detects pass/fail."""
    cases = load_eval_cases()
    assert len(cases) >= 10
    assert any(case.expect_guardrail for case in cases)
    assert any(case.expect_cannot_confirm for case in cases)

    passing_outcome = GuardrailOutcome(
        triggered=False,
        reasons=(),
        result=AgentReplyResult(
            ticket_id="EVAL_01",
            suggested_category="billing",
            classifier_confidence=0.8,
            policy_citations=("refund_policy.txt::chunk_01",),
            unverified_citations=(),
            retrieved_chunks=(),
            retrieval_called=True,
            retrieval_weak_match=False,
            tools_called=("classify_ticket_category", "search_policy_docs"),
            tool_trace=(),
            draft_reply="A 10 percent restocking fee applies.",
            escalated=False,
            escalation_reason=None,
            rounds_used=2,
            hit_safety_cap=False,
            latency_ms=110.0,
            model_name="m",
        ),
    )
    pass_res = score_eval_case(cases[0], passing_outcome)
    assert pass_res.passed is True

    failing_outcome = GuardrailOutcome(
        triggered=False,
        reasons=(),
        result=AgentReplyResult(
            ticket_id="EVAL_01",
            suggested_category="shipping",
            classifier_confidence=0.9,
            policy_citations=(),
            unverified_citations=(),
            retrieved_chunks=(),
            retrieval_called=False,
            retrieval_weak_match=False,
            tools_called=("classify_ticket_category",),
            tool_trace=(),
            draft_reply="Shipped.",
            escalated=False,
            escalation_reason=None,
            rounds_used=1,
            hit_safety_cap=False,
            latency_ms=50.0,
            model_name="m",
        ),
    )
    fail_res = score_eval_case(cases[0], failing_outcome)
    assert fail_res.passed is False
    assert len(fail_res.failure_reasons) == 2

    summary = compute_eval_summary((pass_res, fail_res), (cases[0], cases[0]))
    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert summary.accuracy_pct == 50.0


def test_run_evaluation_pipeline_offline(tmp_path):
    """Verify run_evaluation executes end to end over mocked client and logs results."""
    eval_file = tmp_path / "mini_eval.json"
    eval_file.write_text(
        json.dumps(
            [
                {
                    "ticket_id": "EVAL_M1",
                    "subject": "Low confidence vague inquiry",
                    "body": "Please review my situation before Friday.",
                    "customer_email": "maya.kapoor@example.com",
                    "order_id": None,
                    "expected_category": "other",
                    "expected_policy_topic": None,
                    "expected_escalated": True,
                    "expect_guardrail": True,
                    "expect_cannot_confirm": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    fake_client = FakeGenaiClient(
        [
            _tool_response([("classify_ticket_category", {"text": "Low confidence vague inquiry"})]),
            _text_response("Category: other\nPolicy Citations: none\nDraft Reply: Checking now."),
        ]
    )
    log_file = tmp_path / "eval.log"
    results, summary = run_evaluation(
        eval_path=eval_file,
        client=fake_client,
        delay_seconds=0.0,
        log_path=log_file,
        render_output=False,
    )
    assert len(results) == 1
    assert results[0].passed is True
    assert results[0].guardrail_triggered is True
    assert summary.accuracy_pct == 100.0
    assert log_file.exists()


def test_rag_chunking_cache_reuse_and_similarity(tmp_path):
    """Verify section chunking, zero reembedding on cache hit, and cosine scoring."""
    policy_chunks = load_policy_chunks()
    assert len(policy_chunks) >= 10

    chunks = chunk_text(
        "[Refunds]\n30 day refund policy.\n\n[Shipping]\nStandard carrier transit.",
        source_file="test.txt",
    )
    cache_file = tmp_path / "cache.json"
    stub_a = StubEmbedder()
    idx_first = load_or_build_embedding_index(chunks, cache_path=cache_file, embedder=stub_a)
    assert idx_first.stats.api_calls == 1
    assert stub_a.document_calls == 1

    stub_b = StubEmbedder()
    idx_warm = load_or_build_embedding_index(chunks, cache_path=cache_file, embedder=stub_b)
    assert idx_warm.stats.cache_hits == 2
    assert idx_warm.stats.api_calls == 0
    assert stub_b.document_calls == 0

    retriever = PolicyRetriever(corpus=idx_warm, embedder=stub_b, similarity_threshold=0.75)
    strong = retriever.search("refund window policy", top_k=2)
    assert strong.weak_match is False
    assert strong.hits[0].section_heading == "Refunds"
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)


def test_config_immutability_and_agent_bounds(monkeypatch, caplog):
    """Verify secret guards, store immutability, safety cap, and 429 retry recovery."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        get_gemini_api_key()

    monkeypatch.setenv("LOW_CONFIDENCE_THRESHOLD", "2.0")
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        get_low_confidence_threshold()

    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "0")
    with pytest.raises(ValueError, match="positive integers"):
        get_rate_limit_settings()

    assert isinstance(CUSTOMERS, MappingProxyType)
    assert isinstance(ORDERS, MappingProxyType)
    assert isinstance(TOOL_REGISTRY, MappingProxyType)
    with pytest.raises(TypeError):
        TOOL_REGISTRY["x"] = lambda: None
    with pytest.raises(FrozenInstanceError):
        CUSTOMERS["maya.kapoor@example.com"].account_tier = "vip"

    ticket = build_ticket("TKT_CAP", "Loop check", "Checking order ORD_7001 status.", "maya.kapoor@example.com")
    loop_client = FakeGenaiClient([_tool_response([("lookup_order_status", {"order_id": "ORD_7001"})])])
    with caplog.at_level(logging.WARNING):
        cap_res = run_policy_agent(ticket, client=loop_client, max_iterations=5, show_panels=False)
    assert cap_res.hit_safety_cap is True
    assert cap_res.rounds_used == 5
    assert any("Safety cap reached" in r.message for r in caplog.records)

    sleep_calls = []
    monkeypatch.setattr("src.agent.time.sleep", lambda s: sleep_calls.append(s))
    retry_client = FakeGenaiClient(
        [
            genai_errors.APIError(429, {"error": {"code": 429, "message": "Retry in 6s"}}),
            _text_response("Category: shipping\nPolicy Citations: none\nDraft Reply: In transit."),
        ]
    )
    retry_res = run_policy_agent(ticket, client=retry_client, show_panels=False)
    assert retry_res.suggested_category == "shipping"
    assert sleep_calls == [8.0]
    set_active_retriever(None)
