"""Bounded multi round triage execution engine with citation and timing telemetry."""

import json
import logging
import re
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Optional, Tuple
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from rich.console import Console
from rich.panel import Panel
from src.config import get_gemini_api_key, get_model_name
from src.instructions import AGENT_SYSTEM_INSTRUCTION
from src.tickets import SupportTicket, format_ticket_query
from src.tools import GEMINI_TOOLS, TOOL_REGISTRY

MAX_ITERATIONS = 5
VALID_CATEGORIES = ("billing", "shipping", "bug", "other")

logger = logging.getLogger(__name__)
console = Console()


@dataclass(frozen=True)
class ToolTraceEntry:
    """Immutable audit entry recording a single tool invocation and result."""

    round_number: int
    tool_name: str
    arguments: MappingProxyType
    result: MappingProxyType


@dataclass(frozen=True)
class RetrievedChunkRecord:
    """Immutable record of a policy chunk returned by search_policy_docs."""

    chunk_id: str
    source_file: str
    section_heading: str
    score: float
    text: str


@dataclass(frozen=True)
class AgentReplyResult:
    """Immutable execution summary carrying category, citations, confidence, and latency."""

    ticket_id: str
    suggested_category: str
    classifier_confidence: Optional[float]
    policy_citations: Tuple[str, ...]
    unverified_citations: Tuple[str, ...]
    retrieved_chunks: Tuple[RetrievedChunkRecord, ...]
    retrieval_called: bool
    retrieval_weak_match: bool
    tools_called: Tuple[str, ...]
    tool_trace: Tuple[ToolTraceEntry, ...]
    draft_reply: str
    escalated: bool
    escalation_reason: Optional[str]
    rounds_used: int
    hit_safety_cap: bool
    latency_ms: float
    model_name: str


def _category_and_confidence_from_trace(tool_trace: Tuple[ToolTraceEntry, ...]):
    """Extract the last category and confidence score returned by classify_ticket_category."""
    for entry in reversed(tool_trace):
        if entry.tool_name == "classify_ticket_category":
            candidate = str(entry.result.get("category", "")).strip().lower()
            raw_conf = entry.result.get("confidence")
            conf = float(raw_conf) if raw_conf is not None else None
            if candidate in VALID_CATEGORIES:
                return candidate, conf
            return "other", conf
    return "other", None


def _parse_citation_tokens(raw_citations: str):
    """Split raw citation string into unique normalized chunk identifiers."""
    tokens = []
    for part in raw_citations.split(","):
        cleaned = part.strip().strip("`").strip()
        if not cleaned or cleaned.lower() in {"none", "n/a", "na"}:
            continue
        if cleaned not in tokens:
            tokens.append(cleaned)
    return tuple(tokens)


def parse_policy_response(
    response_text: str,
    tool_trace: Tuple[ToolTraceEntry, ...],
    retrieved_chunk_ids: Iterable[str],
):
    """Parse category, citations, and draft reply while isolating unverified IDs."""
    cleaned_text = response_text.strip()
    trace_cat, _ = _category_and_confidence_from_trace(tool_trace)

    category_match = re.search(
        r"(?im)^Category\s*:\s*(billing|shipping|bug|other)\b",
        cleaned_text,
    )
    suggested_category = category_match.group(1).lower() if category_match else trace_cat

    citations_match = re.search(
        r"(?im)^Policy\s*Citations\s*:\s*(.+)$",
        cleaned_text,
    )
    raw_citations = (
        _parse_citation_tokens(citations_match.group(1))
        if citations_match
        else ()
    )

    allowed_ids = set(retrieved_chunk_ids)
    verified = tuple(cid for cid in raw_citations if cid in allowed_ids)
    unverified = tuple(cid for cid in raw_citations if cid not in allowed_ids)

    reply_match = re.search(
        r"(?is)Draft\s*Reply\s*:\s*(.+)$",
        cleaned_text,
    )
    if reply_match:
        reply_body = re.sub(
            r"(?im)^(Category|Policy\s*Citations)\s*:\s*.*$",
            "",
            reply_match.group(1),
        ).strip()
    else:
        reply_body = cleaned_text

    return suggested_category, verified, unverified, reply_body


def _dispatch_tool(function_name: str, function_arguments: Dict[str, Any]):
    """Execute a registered tool safely while isolating unexpected errors."""
    if function_name not in TOOL_REGISTRY:
        return {
            "status": "error",
            "message": f"Unregistered tool invocation requested: {function_name}",
        }

    try:
        tool_callable = TOOL_REGISTRY[function_name]
        return tool_callable(**function_arguments)
    except Exception as execution_error:
        return {
            "status": "error",
            "message": f"Tool execution exception: {str(execution_error)}",
        }


def _extract_retry_delay_seconds(error: Exception, default_seconds: float = 60.0):
    """Extract retry delay hint from rate limit errors or return safe default."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error), flags=re.IGNORECASE)
    if match:
        return max(float(match.group(1)) + 2.0, 5.0)
    return default_seconds


def _generate_with_backoff(
    client: genai.Client,
    model_name: str,
    contents: List[types.Content],
    generation_config: types.GenerateContentConfig,
    max_retries: int = 3,
):
    """Call generate_content with bounded backoff retries on HTTP 429 limits."""
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=generation_config,
            )
        except genai_errors.APIError as api_error:
            is_rate_limit = (
                getattr(api_error, "code", None) == 429
                or "429" in str(api_error)
            )
            if not is_rate_limit or attempt >= max_retries:
                raise
            wait_seconds = _extract_retry_delay_seconds(api_error)
            logger.warning(
                "Rate limit encountered on %s, waiting %.1f seconds before retry %d",
                model_name,
                wait_seconds,
                attempt + 1,
            )
            time.sleep(wait_seconds)


def run_policy_agent(
    ticket: SupportTicket,
    client: Optional[genai.Client] = None,
    max_iterations: int = MAX_ITERATIONS,
    show_panels: bool = True,
):
    """Execute bounded multi round policy retrieval and triage for one ticket."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    started_at = time.perf_counter()

    if client is None:
        api_key = get_gemini_api_key()
        client = genai.Client(api_key=api_key)

    model_name = get_model_name()
    user_query = format_ticket_query(ticket)

    if show_panels:
        console.print(Panel(user_query, title="User Query", border_style="cyan"))

    contents: List[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
    ]

    generation_config = types.GenerateContentConfig(
        system_instruction=AGENT_SYSTEM_INSTRUCTION,
        tools=GEMINI_TOOLS,
        temperature=0.0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    iteration_counter = 0
    tools_called: List[str] = []
    tool_trace: List[ToolTraceEntry] = []
    retrieved_chunks: List[RetrievedChunkRecord] = []
    seen_chunk_ids = set()
    retrieval_called = False
    retrieval_weak_match = False
    escalated = False
    escalation_reason: Optional[str] = None

    while iteration_counter < max_iterations:
        iteration_counter += 1

        response = _generate_with_backoff(
            client=client,
            model_name=model_name,
            contents=contents,
            generation_config=generation_config,
        )

        candidates = getattr(response, "candidates", None) or []
        if not candidates or candidates[0].content is None:
            trace_tuple = tuple(tool_trace)
            fallback_category, classifier_conf = _category_and_confidence_from_trace(trace_tuple)
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.warning(
                "Model returned no candidate content on round %d for ticket %s",
                iteration_counter,
                ticket.ticket_id,
            )
            if show_panels:
                console.print(
                    Panel(
                        f"Empty model response on round {iteration_counter} for {ticket.ticket_id}",
                        title="Empty Model Candidate",
                        border_style="red",
                    )
                )
            return AgentReplyResult(
                ticket_id=ticket.ticket_id,
                suggested_category=fallback_category,
                classifier_confidence=classifier_conf,
                policy_citations=(),
                unverified_citations=(),
                retrieved_chunks=tuple(retrieved_chunks),
                retrieval_called=retrieval_called,
                retrieval_weak_match=retrieval_weak_match,
                tools_called=tuple(tools_called),
                tool_trace=trace_tuple,
                draft_reply=(
                    "We could not complete automated resolution for this ticket and "
                    "routed it to a human specialist for review."
                ),
                escalated=True,
                escalation_reason=escalation_reason or "Empty model candidate response",
                rounds_used=iteration_counter,
                hit_safety_cap=False,
                latency_ms=elapsed_ms,
                model_name=model_name,
            )

        candidate_content = candidates[0].content
        contents.append(candidate_content)

        function_calls = response.function_calls

        if not function_calls:
            final_text = response.text or ""
            trace_tuple = tuple(tool_trace)
            _, classifier_conf = _category_and_confidence_from_trace(trace_tuple)
            (
                suggested_category,
                verified_citations,
                unverified_citations,
                draft_reply,
            ) = parse_policy_response(
                final_text,
                trace_tuple,
                seen_chunk_ids,
            )
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

            if unverified_citations:
                logger.warning(
                    "Ticket %s cited unretrieved chunk IDs: %s",
                    ticket.ticket_id,
                    ", ".join(unverified_citations),
                )

            if show_panels:
                citations_label = ", ".join(verified_citations) if verified_citations else "none"
                panel_body = (
                    f"Category: {suggested_category}\n"
                    f"Policy Citations: {citations_label}\n"
                    f"Tools Called: {', '.join(tools_called) if tools_called else 'none'}\n"
                    f"Escalated: {escalated}\n\n"
                    f"{draft_reply}"
                )
                console.print(
                    Panel(
                        panel_body,
                        title="Final Grounded Response",
                        border_style="green",
                    )
                )

            return AgentReplyResult(
                ticket_id=ticket.ticket_id,
                suggested_category=suggested_category,
                classifier_confidence=classifier_conf,
                policy_citations=verified_citations,
                unverified_citations=unverified_citations,
                retrieved_chunks=tuple(retrieved_chunks),
                retrieval_called=retrieval_called,
                retrieval_weak_match=retrieval_weak_match,
                tools_called=tuple(tools_called),
                tool_trace=trace_tuple,
                draft_reply=draft_reply,
                escalated=escalated,
                escalation_reason=escalation_reason,
                rounds_used=iteration_counter,
                hit_safety_cap=False,
                latency_ms=elapsed_ms,
                model_name=model_name,
            )

        response_parts: List[types.Part] = []

        for call in function_calls:
            function_name = call.name or ""
            function_arguments = dict(call.args) if call.args else {}
            call_payload = {
                "round": iteration_counter,
                "function": function_name,
                "arguments": function_arguments,
            }

            log_fn = logger.debug if show_panels else logger.info
            log_fn(
                "Ticket %s round %d tool call: %s",
                ticket.ticket_id,
                iteration_counter,
                json.dumps(call_payload),
            )

            if show_panels:
                console.print(
                    Panel(
                        json.dumps(call_payload, indent=2),
                        title="Model Reasoning / Tool Call",
                        border_style="yellow",
                    )
                )

            tool_output = _dispatch_tool(function_name, function_arguments)
            tools_called.append(function_name)
            tool_trace.append(
                ToolTraceEntry(
                    round_number=iteration_counter,
                    tool_name=function_name,
                    arguments=MappingProxyType(dict(function_arguments)),
                    result=MappingProxyType(dict(tool_output)),
                )
            )

            if function_name == "search_policy_docs":
                retrieval_called = True
                if tool_output.get("weak_match"):
                    retrieval_weak_match = True
                for chunk_data in tool_output.get("chunks", []):
                    cid = str(chunk_data.get("chunk_id", ""))
                    if cid and cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        retrieved_chunks.append(
                            RetrievedChunkRecord(
                                chunk_id=cid,
                                source_file=str(chunk_data.get("source_file", "")),
                                section_heading=str(chunk_data.get("section_heading", "")),
                                score=float(chunk_data.get("score", 0.0)),
                                text=str(chunk_data.get("text", "")),
                            )
                        )

            if function_name == "escalate_to_human" and tool_output.get("status") == "escalated":
                escalated = True
                escalation_reason = str(tool_output.get("reason", ""))

            log_fn(
                "Ticket %s tool result (%s): %s",
                ticket.ticket_id,
                function_name,
                json.dumps(tool_output),
            )

            if show_panels:
                console.print(
                    Panel(
                        json.dumps(tool_output, indent=2),
                        title="Execution Output",
                        border_style="magenta",
                    )
                )

            response_parts.append(
                types.Part.from_function_response(
                    name=function_name,
                    response=tool_output,
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=response_parts,
            )
        )

    trace_tuple = tuple(tool_trace)
    fallback_category, classifier_conf = _category_and_confidence_from_trace(trace_tuple)
    elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    logger.warning(
        "Safety cap reached at %d rounds for ticket %s without a terminal reply",
        max_iterations,
        ticket.ticket_id,
    )

    if show_panels:
        console.print(
            Panel(
                f"Bounded execution loop reached safety cap of {max_iterations} rounds for {ticket.ticket_id}",
                title="Execution Limit Exceeded",
                border_style="red",
            )
        )

    return AgentReplyResult(
        ticket_id=ticket.ticket_id,
        suggested_category=fallback_category,
        classifier_confidence=classifier_conf,
        policy_citations=(),
        unverified_citations=(),
        retrieved_chunks=tuple(retrieved_chunks),
        retrieval_called=retrieval_called,
        retrieval_weak_match=retrieval_weak_match,
        tools_called=tuple(tools_called),
        tool_trace=trace_tuple,
        draft_reply=(
            "This ticket exceeded the automated tool call safety cap and has been "
            "routed to a human specialist for manual review."
        ),
        escalated=True,
        escalation_reason=escalation_reason or "Exceeded maximum tool call round limit",
        rounds_used=iteration_counter,
        hit_safety_cap=True,
        latency_ms=elapsed_ms,
        model_name=model_name,
    )
