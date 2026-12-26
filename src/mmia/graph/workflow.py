"""LangGraph multi-agent investigation workflow with conditional routing & verification."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ..observability.tracing import Tracer
from ..providers.base import LLMProvider
from ..schemas import (
    AnomalyMetrics,
    DataQualityReport,
    DataQualityStatus,
    FactorDecomposition,
    HumanReviewStatus,
    InvestigationNote,
    NewsEvidence,
    RootCause,
)
from ..skills.core import (
    deterministic_synthesis,
    run_check_data_quality,
    run_decompose_factor_move,
    run_retrieve_news,
    synthesize_with_llm,
)
from ..skills.grounding import verify_numerical_grounding
from ..tools.registry import ToolRegistry
from .state import InvestigationState


def _mark_node(state: InvestigationState, name: str, tracer: Tracer) -> list[str]:
    visited = list(state.get("visited_nodes", []))
    visited.append(name)
    tracer.record("node_started", node=name, ticker=state["ticker"], as_of_date=state["as_of_date"])
    return visited


def _record_edge(state: InvestigationState, src: str, dst: str, reason: str, tracer: Tracer) -> list[dict[str, str]]:
    transitions = list(state.get("transitions", []))
    edge = {"from": src, "to": dst, "condition": reason}
    transitions.append(edge)
    tracer.record("transition", ticker=state["ticker"], **edge)
    return transitions


def build_investigation_graph(
    tools: ToolRegistry,
    provider: LLMProvider,
    tracer: Tracer,
    *,
    max_revisions: int = 1,
    enable_hitl: bool = False,
    checkpointer: Any | None = None,
    retrieval_mode: str = "auto",
) -> Any:
    """Compile a LangGraph StateGraph for investigating one flagged equity movement."""
    if enable_hitl and checkpointer is None:
        raise ValueError("A LangGraph checkpointer is required when HITL is enabled.")

    async def node_data_quality(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "data_quality", tracer)
        try:
            dq = await run_check_data_quality(tools, state["ticker"], state["as_of_date"])
            tracer.record("node_finished", node="data_quality", status=dq.status.value, ticker=state["ticker"])
            return {
                "data_quality": dq.model_dump(mode="json"),
                "visited_nodes": visited,
                "transitions": _record_edge(state, START, "data_quality", "investigation_started", tracer),
            }
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="data_quality", status="error", error=err)
            return {
                "source_error": err,
                "visited_nodes": visited,
                "transitions": _record_edge(state, START, "data_quality", "investigation_started", tracer),
            }

    async def node_market_sector(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "market_sector", tracer)
        try:
            factors = await run_decompose_factor_move(tools, state["ticker"], state["as_of_date"])
            tracer.record(
                "node_finished",
                node="market_sector",
                status="ok",
                dominant_driver=factors.dominant_driver,
                ticker=state["ticker"],
            )
            return {"factors": factors.model_dump(mode="json"), "visited_nodes": visited}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="market_sector", status="error", error=err)
            return {"source_error": err, "visited_nodes": visited}

    async def node_issuer_news(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "issuer_news", tracer)
        anomaly = AnomalyMetrics.model_validate(state["anomaly"])
        query = f"{anomaly.ticker} {anomaly.sector} earnings guidance shock market"
        try:
            evidence = await run_retrieve_news(
                tools,
                ticker=anomaly.ticker,
                sector=anomaly.sector,
                cutoff_ts=state["cutoff_ts"],
                query=query,
                top_k=5,
                mode=retrieval_mode,
            )
            last_res = tools.tool_results[-1]["result"] if tools.tool_results else {}
            tracer.record(
                "node_finished",
                node="issuer_news",
                status="ok",
                hits=len(evidence),
                retrieval_mode=last_res.get("retrieval_mode", ""),
                embedding_backend=last_res.get("embedding_backend"),
                fallback_reason=last_res.get("fallback_reason", ""),
                ticker=state["ticker"],
            )
            return {
                "news_evidence": [e.model_dump(mode="json") for e in evidence],
                "visited_nodes": visited,
                "transitions": _record_edge(state, "issuer_news", "synthesize", "news_retrieved", tracer),
            }
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="issuer_news", status="error", error=err)
            return {
                "source_error": err,
                "visited_nodes": visited,
                "transitions": _record_edge(state, "issuer_news", "synthesize", "news_retrieval_failed", tracer),
            }

    async def node_synthesize(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "synthesize", tracer)
        anomaly = AnomalyMetrics.model_validate(state["anomaly"])
        dq = DataQualityReport.model_validate(state["data_quality"]) if state.get("data_quality") else None
        factors = FactorDecomposition.model_validate(state["factors"]) if state.get("factors") else None
        news = [NewsEvidence.model_validate(row) for row in state.get("news_evidence", [])]
        source_error = state.get("source_error", "")
        lat = float(state.get("latency_ms", 0.0))
        p_tok = int(state.get("prompt_tokens", 0))
        c_tok = int(state.get("completion_tokens", 0))
        cost = float(state.get("estimated_cost_usd", 0.0))
        revs = int(state.get("revision_count", 0))
        if state.get("revision_feedback"):
            revs += 1

        if source_error or (dq and dq.status == DataQualityStatus.CONFIRMED_FAULT) or provider.name == "replay":
            note = deterministic_synthesis(anomaly, dq, factors, news, source_error=source_error)
        else:
            try:
                note, resp = synthesize_with_llm(
                    provider,
                    anomaly,
                    dq,
                    factors,
                    news,
                    revision_feedback=state.get("revision_feedback", ""),
                )
                lat += resp.latency_ms
                p_tok += resp.prompt_tokens
                c_tok += resp.completion_tokens
                cost += resp.estimated_cost_usd
            except Exception as exc:
                note = deterministic_synthesis(
                    anomaly, dq, factors, news, source_error=f"LLM error: {type(exc).__name__}: {exc}"
                )

        tracer.record(
            "node_finished",
            node="synthesize",
            root_cause=note.root_cause.value,
            status=note.status,
            revision=revs,
            ticker=state["ticker"],
        )
        return {
            "note": note.model_dump(mode="json"),
            "revision_count": revs,
            "latency_ms": lat,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "estimated_cost_usd": cost,
            "visited_nodes": visited,
            "transitions": _record_edge(state, "synthesize", "verify_grounding", "note_synthesized", tracer),
        }

    async def node_verify_grounding(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "verify_grounding", tracer)
        note = InvestigationNote.model_validate(state["note"])
        allowed_docs = {str(item.get("doc_id", "")) for item in state.get("news_evidence", [])}
        # Include the initial anomaly metrics dict (produced by deterministic detector)
        visible_results = list(tools.tool_results) + [{"tool": "anomaly_detector", "result": state["anomaly"]}]
        audit = verify_numerical_grounding(
            note.summary,
            visible_results,
            allowed_docs,
            cited_doc_ids=note.cited_doc_ids,
        )
        note.grounding_audit = audit
        feedback = ""
        if not audit.passed:
            feedback = (
                f"Ungrounded numbers: {audit.ungrounded_numbers}; "
                f"invalid citations: {audit.invalid_doc_ids}. Use ONLY values from tool outputs."
            )
            if int(state.get("revision_count", 0)) >= int(state.get("max_revisions", max_revisions)):
                note.status = "unverified"
                note.root_cause = RootCause.UNEXPLAINED_UNCERTAIN
                note.uncertainty_note = f"Failed grounding verification: {feedback}"

        tracer.record(
            "grounding_check",
            ticker=state["ticker"],
            passed=audit.passed,
            ungrounded_numbers=audit.ungrounded_numbers,
            invalid_doc_ids=audit.invalid_doc_ids,
        )
        return {
            "note": note.model_dump(mode="json"),
            "grounding": audit.model_dump(mode="json"),
            "revision_feedback": feedback,
            "visited_nodes": visited,
        }

    def node_route_after_dq(state: InvestigationState) -> dict[str, Any]:
        if state.get("source_error"):
            destination, reason = "synthesize", "data_quality_check_failed"
        elif (state.get("data_quality") or {}).get("status") == DataQualityStatus.CONFIRMED_FAULT.value:
            destination, reason = "synthesize", "confirmed_data_quality_fault"
        else:
            destination, reason = "market_sector", "data_quality_acceptable"
        return {
            "route": destination,
            "transitions": _record_edge(state, "data_quality", destination, reason, tracer),
        }

    def node_route_after_market(state: InvestigationState) -> dict[str, Any]:
        if state.get("source_error"):
            destination, reason = "synthesize", "factor_decomposition_failed"
        else:
            factors = state.get("factors") or {}
            driver = factors.get("dominant_driver")
            if driver in {"market", "sector"}:
                destination, reason = "synthesize", f"pure_{driver}_driver"
            else:
                destination, reason = "issuer_news", f"{driver or 'unknown'}_driver_needs_news"
        return {
            "route": destination,
            "transitions": _record_edge(state, "market_sector", destination, reason, tracer),
        }

    def node_route_after_verify(state: InvestigationState) -> dict[str, Any]:
        grounding = state.get("grounding") or {}
        if grounding.get("passed", False):
            destination, reason = "human_review", "grounding_passed"
        elif int(state.get("revision_count", 0)) < int(state.get("max_revisions", max_revisions)):
            destination, reason = "synthesize", "grounding_failed_retry_available"
        else:
            destination, reason = "human_review", "grounding_failed_retries_exhausted"
        return {
            "route": destination,
            "transitions": _record_edge(state, "verify_grounding", destination, reason, tracer),
        }

    async def node_human_review(state: InvestigationState) -> dict[str, Any]:
        note = InvestigationNote.model_validate(state["note"])
        if enable_hitl:
            decision = interrupt(
                {
                    "ticker": state["ticker"],
                    "note": note.model_dump(mode="json"),
                    "allowed_decisions": [
                        HumanReviewStatus.APPROVED.value,
                        HumanReviewStatus.EDITED.value,
                        HumanReviewStatus.REJECTED.value,
                        HumanReviewStatus.ESCALATED.value,
                    ],
                }
            )
            if not isinstance(decision, dict):
                raise ValueError("HITL response must be an object containing a decision.")
            try:
                status = HumanReviewStatus(decision["decision"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("HITL decision must be approved, edited, rejected, or escalated.") from exc
            if status == HumanReviewStatus.PENDING:
                raise ValueError("HITL decision cannot remain pending.")
            comment = decision.get("comment", "")
            if not isinstance(comment, str):
                raise ValueError("HITL comment must be a string.")
            if status == HumanReviewStatus.EDITED:
                summary = decision.get("summary")
                if not isinstance(summary, str) or not summary.strip():
                    raise ValueError("An edited review must provide a non-empty summary.")
                note.summary = summary
            note.review_status = status
            note.human_comment = comment

        tracer.record(
            "human_review",
            ticker=state["ticker"],
            review_status=note.review_status.value,
        )
        return {
            "note": note.model_dump(mode="json"),
            "transitions": _record_edge(state, "human_review", END, "review_complete", tracer),
        }

    def route_for(state: InvestigationState) -> str:
        return state["route"]

    graph = StateGraph(InvestigationState)
    graph.add_node("data_quality", node_data_quality)
    graph.add_node("market_sector", node_market_sector)
    graph.add_node("issuer_news", node_issuer_news)
    graph.add_node("synthesize", node_synthesize)
    graph.add_node("verify_grounding", node_verify_grounding)
    graph.add_node("route_after_dq", node_route_after_dq)
    graph.add_node("route_after_market", node_route_after_market)
    graph.add_node("route_after_verify", node_route_after_verify)
    graph.add_node("human_review", node_human_review)

    graph.add_edge(START, "data_quality")
    graph.add_edge("data_quality", "route_after_dq")
    graph.add_conditional_edges(
        "route_after_dq", route_for, {"synthesize": "synthesize", "market_sector": "market_sector"}
    )
    graph.add_edge("market_sector", "route_after_market")
    graph.add_conditional_edges(
        "route_after_market",
        route_for,
        {"synthesize": "synthesize", "issuer_news": "issuer_news"},
    )
    graph.add_edge("issuer_news", "synthesize")
    graph.add_edge("synthesize", "verify_grounding")
    graph.add_edge("verify_grounding", "route_after_verify")
    graph.add_conditional_edges(
        "route_after_verify",
        route_for,
        {"synthesize": "synthesize", "human_review": "human_review"},
    )
    graph.add_edge("human_review", END)
    return graph.compile(checkpointer=checkpointer)
