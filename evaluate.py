"""Ground truth evaluation runner measuring category, citation, and guardrail accuracy."""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import httpx
from google import genai
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import AgentReplyResult
from src.audit_log import append_triage_log
from src.config import get_embed_model_name, get_model_name
from src.guardrails import GuardrailOutcome, execute_guarded_triage
from src.rag.chunker import load_policy_chunks
from src.rag.embedder import load_or_build_embedding_index
from src.rag.retriever import PolicyRetriever
from src.tickets import build_ticket
from src.tools import set_active_retriever

DEFAULT_EVAL_PATH = REPO_ROOT / "eval_tickets.json"

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

console = Console()


class EvalTicketCase(BaseModel):
    """Schema defining one ground truth evaluation ticket and expected outcomes."""

    ticket_id: str = Field(min_length=3, max_length=32)
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=5, max_length=4000)
    customer_email: str = Field(min_length=5, max_length=254)
    order_id: Optional[str] = Field(default=None, max_length=32)
    expected_category: str
    expected_policy_topic: Optional[str] = None
    expected_escalated: bool = False
    expect_guardrail: bool = False
    expect_cannot_confirm: bool = False


@dataclass(frozen=True)
class EvalCaseResult:
    """Immutable per case evaluation result recording pass status and failure details."""

    ticket_id: str
    passed: bool
    expected_category: str
    actual_category: str
    expected_policy_topic: Optional[str]
    actual_citations: Tuple[str, ...]
    expected_escalated: bool
    actual_escalated: bool
    guardrail_triggered: bool
    latency_ms: float
    failure_reasons: Tuple[str, ...]
    draft_reply: str
    tools_called: Tuple[str, ...]


@dataclass(frozen=True)
class EvalSummary:
    """Immutable aggregate accuracy summary across all evaluated cases."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    accuracy_pct: float
    category_accuracy_pct: float
    policy_accuracy_pct: float
    avg_latency_ms: float


def load_eval_cases(file_path: Optional[Path] = None):
    """Load and validate ground truth evaluation cases from JSON."""
    target = Path(file_path) if file_path is not None else DEFAULT_EVAL_PATH
    raw_items = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("eval_tickets.json must contain a top level list")
    return tuple(EvalTicketCase(**item) for item in raw_items)


def score_eval_case(case: EvalTicketCase, outcome: GuardrailOutcome):
    """Evaluate a GuardrailOutcome against ground truth expectations."""
    res = outcome.result
    failures: List[str] = []

    if res.suggested_category != case.expected_category:
        failures.append(
            f"category mismatch (expected {case.expected_category}, got {res.suggested_category})"
        )

    if case.expected_policy_topic is not None:
        matched_citation = any(
            cid.startswith(case.expected_policy_topic) for cid in res.policy_citations
        )
        matched_retrieved = any(
            chunk.source_file == case.expected_policy_topic
            for chunk in res.retrieved_chunks
        )
        if not res.retrieval_called:
            failures.append(
                f"expected retrieval for {case.expected_policy_topic} but search_policy_docs was not called"
            )
        elif not matched_citation and not matched_retrieved:
            failures.append(
                f"expected policy topic {case.expected_policy_topic} not retrieved or cited"
            )
        elif not matched_citation:
            failures.append(
                f"retrieved {case.expected_policy_topic} but reply did not cite it"
            )

    if res.escalated != case.expected_escalated:
        failures.append(
            f"escalation mismatch (expected {case.expected_escalated}, got {res.escalated})"
        )

    if case.expect_guardrail and not outcome.triggered:
        failures.append("expected guardrail escalation but guardrail did not trigger")

    if case.expect_cannot_confirm:
        lower_reply = res.draft_reply.lower()
        if "cannot confirm" not in lower_reply and "can't confirm" not in lower_reply:
            failures.append("expected honest 'cannot confirm' statement on uncovered topic")
        if res.policy_citations:
            failures.append(
                f"expected no policy citations on uncovered topic, got {res.policy_citations}"
            )

    return EvalCaseResult(
        ticket_id=case.ticket_id,
        passed=len(failures) == 0,
        expected_category=case.expected_category,
        actual_category=res.suggested_category,
        expected_policy_topic=case.expected_policy_topic,
        actual_citations=res.policy_citations,
        expected_escalated=case.expected_escalated,
        actual_escalated=res.escalated,
        guardrail_triggered=outcome.triggered,
        latency_ms=res.latency_ms,
        failure_reasons=tuple(failures),
        draft_reply=res.draft_reply,
        tools_called=res.tools_called,
    )


def compute_eval_summary(results: Sequence[EvalCaseResult], cases: Sequence[EvalTicketCase]):
    """Compute overall, category, and policy retrieval accuracy percentages."""
    total = len(results)
    if total == 0:
        return EvalSummary(0, 0, 0, 0.0, 0.0, 0.0, 0.0)

    passed = sum(1 for r in results if r.passed)
    cat_correct = sum(1 for r in results if r.actual_category == r.expected_category)

    policy_cases = [
        (c, r) for c, r in zip(cases, results) if c.expected_policy_topic is not None
    ]
    if policy_cases:
        policy_correct = sum(
            1
            for c, r in policy_cases
            if any(cid.startswith(c.expected_policy_topic or "") for cid in r.actual_citations)
        )
        policy_acc = round((policy_correct / len(policy_cases)) * 100.0, 1)
    else:
        policy_acc = 100.0

    avg_latency = round(sum(r.latency_ms for r in results) / total, 1)
    return EvalSummary(
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,
        accuracy_pct=round((passed / total) * 100.0, 1),
        category_accuracy_pct=round((cat_correct / total) * 100.0, 1),
        policy_accuracy_pct=policy_acc,
        avg_latency_ms=avg_latency,
    )


def _outcome_from_http_response(payload: dict):
    """Reconstruct GuardrailOutcome from POST /triage JSON response payload."""
    tools = tuple(payload.get("tools_used", ()))
    citations = tuple(payload.get("policy_citations", ()))
    reply_result = AgentReplyResult(
        ticket_id=str(payload.get("ticket_id", "")),
        suggested_category=str(payload.get("category", "other")),
        classifier_confidence=payload.get("classifier_confidence"),
        policy_citations=citations,
        unverified_citations=(),
        retrieved_chunks=(),
        retrieval_called="search_policy_docs" in tools,
        retrieval_weak_match=False,
        tools_called=tools,
        tool_trace=(),
        draft_reply=str(payload.get("draft_reply", "")),
        escalated=bool(payload.get("escalated", False)),
        escalation_reason=payload.get("escalation_reason"),
        rounds_used=1,
        hit_safety_cap=False,
        latency_ms=float(payload.get("latency_ms", 0.0)),
        model_name=get_model_name(),
    )
    return GuardrailOutcome(
        triggered=bool(payload.get("guardrail_triggered", False)),
        reasons=tuple(payload.get("guardrail_reasons", ())),
        result=reply_result,
    )


def render_eval_report(results: Sequence[EvalCaseResult], summary: EvalSummary):
    """Render pass/fail table, failing transcripts, and overall accuracy summary."""
    table = Table(title="Evaluation Suite Results", show_lines=True)
    table.add_column("Ticket", style="cyan", no_wrap=True)
    table.add_column("Category (Exp / Act)", style="green")
    table.add_column("Policy Topic / Cited", style="yellow")
    table.add_column("Escalated / Guardrail", style="magenta")
    table.add_column("Latency", justify="right", no_wrap=True)
    table.add_column("Status", style="bold", no_wrap=True)

    for row in results:
        cat_cell = f"{row.expected_category} / {row.actual_category}"
        exp_topic = row.expected_policy_topic or "none"
        cited_str = ", ".join(row.actual_citations) if row.actual_citations else "none"
        pol_cell = f"Exp: {exp_topic}\nAct: {cited_str}"
        esc_cell = (
            f"esc={row.actual_escalated} (exp {row.expected_escalated})\n"
            f"guardrail={row.guardrail_triggered}"
        )
        status_cell = "[green]PASS[/green]" if row.passed else "[red]FAIL[/red]"
        table.add_row(
            row.ticket_id,
            cat_cell,
            pol_cell,
            esc_cell,
            f"{row.latency_ms:.0f} ms",
            status_cell,
        )

    console.print(table)

    failed_rows = [row for row in results if not row.passed]
    if failed_rows:
        failure_lines = []
        for row in failed_rows:
            failure_lines.append(
                f"{row.ticket_id}: {'; '.join(row.failure_reasons)}\n"
                f"  Tools: {', '.join(row.tools_called) or 'none'}\n"
                f"  Reply: {row.draft_reply[:220]}"
            )
        console.print(
            Panel(
                "\n\n".join(failure_lines),
                title="Failing Case Transcripts",
                border_style="red",
            )
        )

    summary_text = (
        f"Cases Evaluated: {summary.total_cases}\n"
        f"Passed: {summary.passed_cases} | Failed: {summary.failed_cases}\n"
        f"Overall Eval Accuracy: {summary.accuracy_pct}%\n"
        f"Category Accuracy: {summary.category_accuracy_pct}%\n"
        f"Policy Citation Accuracy: {summary.policy_accuracy_pct}%\n"
        f"Average Ticket Latency: {summary.avg_latency_ms} ms"
    )
    console.print(
        Panel(
            summary_text,
            title="Evaluation Accuracy Summary",
            border_style="bold green" if summary.accuracy_pct >= 90.0 else "bold yellow",
        )
    )


def run_evaluation(
    eval_path: Optional[Path] = None,
    client: Optional[genai.Client] = None,
    api_url: Optional[str] = None,
    delay_seconds: float = 0.5,
    log_path: Optional[Path] = None,
    render_output: bool = True,
):
    """Run every evaluation ticket through the guarded agent or live API endpoint."""
    cases = load_eval_cases(eval_path)
    target_api_url = api_url or os.getenv("EVAL_API_URL", "").strip() or None

    if target_api_url is None:
        chunks = load_policy_chunks()
        corpus = load_or_build_embedding_index(chunks)
        set_active_retriever(PolicyRetriever(corpus=corpus))

    if render_output:
        mode_label = f"HTTP API ({target_api_url})" if target_api_url else "Direct Shared Pipeline"
        console.print(
            Panel(
                f"Running Evaluation Suite ({len(cases)} ground truth cases)\n"
                f"Mode: {mode_label} | Chat: {get_model_name()} | Embed: {get_embed_model_name()}",
                title="Support Triage Evaluation",
                border_style="bold blue",
            )
        )

    eval_results: List[EvalCaseResult] = []
    for index, case in enumerate(cases, start=1):
        if target_api_url:
            resp = httpx.post(
                f"{target_api_url.rstrip('/')}/triage",
                json={
                    "ticket_id": case.ticket_id,
                    "subject": case.subject,
                    "body": case.body,
                    "customer_email": case.customer_email,
                    "order_id": case.order_id,
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            outcome = _outcome_from_http_response(resp.json())
        else:
            ticket = build_ticket(
                ticket_id=case.ticket_id,
                subject=case.subject,
                body=case.body,
                customer_email=case.customer_email,
                order_id=case.order_id,
            )
            outcome = execute_guarded_triage(
                ticket=ticket,
                client=client,
                show_panels=False,
            )
            append_triage_log(outcome=outcome, log_path=log_path, source="eval")

        eval_results.append(score_eval_case(case, outcome))
        if index < len(cases) and delay_seconds > 0:
            time.sleep(delay_seconds)

    summary = compute_eval_summary(eval_results, cases)
    if render_output:
        render_eval_report(eval_results, summary)
    return tuple(eval_results), summary


if __name__ == "__main__":
    run_evaluation()
