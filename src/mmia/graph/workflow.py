"""LangGraph multi-agent investigation workflow with conditional routing & verification."""

from __future__ import annotations

import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from ..observability.tracing import Tracer
from ..providers.base import LLMProvider
from ..providers.replay import ReplayMiss
from ..schemas import (
    AnomalyMetrics,
    DataQualityReport,
    DataQualityStatus,
    FactorDecomposition,
    GroundingIssue,
    HypothesisScore,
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
from .analysts import factor_view, issuer_view
from .state import InvestigationState


def _mark_node(state: InvestigationState, name: str, tracer: Tracer) -> list[str]:
    visited = list(state.get("visited_nodes", []))
    visited.append(name)
    tracer.record("node_started", node=name, ticker=state["ticker"], as_of_date=state["as_of_date"])
    return visited


def _record_edge(
    state: InvestigationState, src: str, dst: str, reason: str, tracer: Tracer
) -> list[dict[str, str]]:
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
) -> Any:
    """Compile a LangGraph StateGraph for investigating one flagged equity movement."""

    async def node_data_quality(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "data_quality", tracer)
        tracer.record("detector_result", ticker=state["ticker"], result=state["anomaly"])
        try:
            dq = await run_check_data_quality(tools, state["ticker"], state["as_of_date"])
            tracer.record(
                "node_finished", node="data_quality", status=dq.status.value, ticker=state["ticker"]
            )
            return {"data_quality": dq.model_dump(mode="json"), "visited_nodes": visited}
        except Exception as exc:  # noqa: BLE001 - Isolate external provider failures to this security and record the error.
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="data_quality", status="error", error=err)
            return {"source_error": err, "visited_nodes": visited}

    async def node_market(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "market", tracer)
        try:
            factors = await run_decompose_factor_move(tools, state["ticker"], state["as_of_date"])
            view = factor_view(factors, RootCause.MARKET_EFFECT).model_dump(mode="json")
            tracer.record(
                "node_finished",
                node="market",
                hypothesis=view,
                status="ok",
                dominant_driver=factors.dominant_driver,
                ticker=state["ticker"],
            )
            return {
                "hypotheses": [view],
                "factors": factors.model_dump(mode="json"),
                "visited_nodes": visited,
            }
        except Exception as exc:  # noqa: BLE001 - Isolate external provider failures to this security and record the error.
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="market", status="error", error=err)
            return {"source_error": err, "visited_nodes": visited}

    async def node_sector(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "sector", tracer)
        factors = FactorDecomposition.model_validate(state["factors"])
        view = factor_view(factors, RootCause.SECTOR_EFFECT).model_dump(mode="json")
        tracer.record(
            "node_finished",
            node="sector",
            ticker=state["ticker"],
            hypothesis=view,
            peers=list(factors.peer_returns),
        )
        return {"visited_nodes": visited, "hypotheses": [*state["hypotheses"], view]}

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
            )
            view = issuer_view(anomaly.ticker, evidence).model_dump(mode="json")
            tracer.record(
                "node_finished",
                node="issuer_news",
                hypothesis=view,
                status="ok",
                hits=len(evidence),
                ticker=state["ticker"],
            )
            return {
                "hypotheses": [*state["hypotheses"], view],
                "news_evidence": [e.model_dump(mode="json") for e in evidence],
                "visited_nodes": visited,
            }
        except Exception as exc:  # noqa: BLE001 - Isolate external provider failures to this security and record the error.
            err = f"{type(exc).__name__}: {exc}"
            tracer.record("node_finished", node="issuer_news", status="error", error=err)
            return {"source_error": err, "visited_nodes": visited}

    async def node_synthesize(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "synthesize", tracer)
        anomaly = AnomalyMetrics.model_validate(state["anomaly"])
        dq = (
            DataQualityReport.model_validate(state["data_quality"])
            if state.get("data_quality")
            else None
        )
        factors = (
            FactorDecomposition.model_validate(state["factors"]) if state.get("factors") else None
        )
        news = [NewsEvidence.model_validate(row) for row in state.get("news_evidence", [])]
        source_error = state.get("source_error", "")
        lat = float(state.get("latency_ms", 0.0))
        p_tok = int(state.get("prompt_tokens", 0))
        c_tok = int(state.get("completion_tokens", 0))
        cost = float(state.get("estimated_cost_usd", 0.0))
        revs = int(state.get("revision_count", 0))
        if state.get("revision_feedback"):
            revs += 1

        views = [HypothesisScore.model_validate(h) for h in state.get("hypotheses", [])]
        mode = "rules"
        if source_error or (dq and dq.status == DataQualityStatus.CONFIRMED_FAULT):
            note = deterministic_synthesis(anomaly, dq, factors, news, source_error=source_error)
        else:
            try:
                note, resp = synthesize_with_llm(
                    provider,
                    anomaly,
                    dq,
                    factors,
                    news,
                    hypotheses=views,
                    revision_feedback=state.get("revision_feedback", ""),
                )
                mode = "recorded" if resp.from_replay else "live"
                tracer.record(
                    "generation",
                    ticker=state["ticker"],
                    mode=mode,
                    model=resp.model,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=resp.estimated_cost_usd,
                )
                lat += resp.latency_ms
                p_tok += resp.prompt_tokens
                c_tok += resp.completion_tokens
                cost += resp.estimated_cost_usd
            except ReplayMiss:
                mode = "rules_cache_miss"
                tracer.record("replay_miss", ticker=state["ticker"])
                note = deterministic_synthesis(anomaly, dq, factors, news)
            except Exception as exc:  # noqa: BLE001 - Isolate provider and validation errors.
                mode = "generation_error"
                note = deterministic_synthesis(
                    anomaly,
                    dq,
                    factors,
                    news,
                    source_error=f"LLM error: {type(exc).__name__}",
                )

        driver = {RootCause.MARKET_EFFECT: "market", RootCause.SECTOR_EFFECT: "sector"}.get(
            note.root_cause
        )
        if driver and (
            not factors
            or factors.dominant_driver != driver
            or not any(h.cause == note.root_cause and h.plausibility > 0 for h in views)
        ):
            tracer.record(
                "factor_attribution_rejected",
                ticker=state["ticker"],
                proposed=driver,
                dominant=factors.dominant_driver if factors else "unknown",
            )
            note.root_cause = RootCause.UNEXPLAINED_UNCERTAIN
            note.status = "abstained"
            note.confidence = 0.0
            note.cited_doc_ids = []
            note.summary = (
                f"{anomaly.ticker} returned {anomaly.simple_return:+.2%}. No verified attribution."
            )
            note.uncertainty_note = (
                f"The {driver} component lacks dominant, directionally aligned support."
            )
        note.synthesis_mode = mode
        if views:
            note.competing_hypotheses = views
        tracer.record(
            "node_finished",
            node="synthesize",
            root_cause=note.root_cause.value,
            status=note.status,
            revision=revs,
            synthesis_mode=mode,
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
        }

    async def node_verify_grounding(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "verify_grounding", tracer)
        note = InvestigationNote.model_validate(state["note"])
        allowed_docs = {str(item.get("doc_id", "")) for item in state.get("news_evidence", [])}
        # Include the initial anomaly metrics dict (produced by deterministic detector)
        visible_results = list(tools.tool_results) + [
            {"tool": "anomaly_detector", "result": state["anomaly"]}
        ]
        audit = verify_numerical_grounding(
            note.summary
            + (" " + note.uncertainty_note if note.synthesis_mode in {"live", "recorded"} else ""),
            visible_results,
            allowed_docs,
            cited_doc_ids=note.cited_doc_ids,
        )
        if note.synthesis_mode in {"live", "recorded"}:
            prose = note.summary.partition("%. ")[2] + note.uncertainty_note
            sources = " ".join(
                n["headline"] + " " + n["snippet"]
                for n in state.get("news_evidence", [])
                if n["doc_id"] in note.cited_doc_ids
            )
            for year in set(re.findall(r"\b20[0-9]{2}\b", sources)):
                prose = re.sub(rf"(?<![+\-.,])\b{year}\b(?![.,]\d|\s*(?:%|bps))", "", prose)
            if re.search(
                r"directly explains|definitely caused|proves that|certainly caused|guarantees",
                prose,
                re.IGNORECASE,
            ):
                audit.passed = False
                audit.issues.append(
                    GroundingIssue(
                        issue_type="causal_overclaim",
                        detail="Describe a possible association, never a proven cause.",
                    )
                )
            if any(c.isdigit() or c == "%" for c in prose):
                audit.passed = False
                audit.issues.append(
                    GroundingIssue(
                        issue_type="generated_number",
                        detail="Use qualitative prose only. The detector inserts the return.",
                    )
                )
        if note.root_cause == RootCause.ISSUER_EVENT:
            confirmed = {
                item["doc_id"]
                for item in state.get("news_evidence", [])
                if state["ticker"] in item["issuer_tickers"]
                and item["reliability_tag"] == "confirmed"
                and item["event_type"] not in {"macro", "sector"}
            }
            if not confirmed.intersection(note.cited_doc_ids):
                audit.passed = False
                audit.issues.append(
                    GroundingIssue(
                        issue_type="invalid_citation",
                        detail="Issuer attribution requires a confirmed article for this ticker.",
                        value="issuer_event",
                    )
                )
        note.grounding_audit = audit
        feedback = ""
        if not audit.passed:
            feedback = (
                f"Ungrounded numbers: {audit.ungrounded_numbers}; "
                f"invalid citations: {audit.invalid_doc_ids}. Issues: {[i.detail for i in audit.issues]}. Use only tool outputs."
            )
            if int(state.get("revision_count", 0)) >= min(
                max_revisions, state.get("max_revisions", max_revisions)
            ):
                note.status = "unverified"
                note.root_cause = RootCause.UNEXPLAINED_UNCERTAIN
                note.summary = "Explanation withheld because evidence verification failed."
                note.cited_doc_ids = []
                note.confidence = 0.0
                note.uncertainty_note = "Review the grounding_check event in the trace."

        tracer.record(
            "grounding_check",
            ticker=state["ticker"],
            passed=audit.passed,
            ungrounded_numbers=audit.ungrounded_numbers,
            invalid_doc_ids=audit.invalid_doc_ids,
            issues=[i.detail for i in audit.issues],
        )
        return {
            "note": note.model_dump(mode="json"),
            "grounding": audit.model_dump(mode="json"),
            "revision_feedback": feedback,
            "visited_nodes": visited,
        }

    async def review(state: InvestigationState) -> dict[str, Any]:
        visited = _mark_node(state, "human_review", tracer)
        tracer.record("review_pending", ticker=state["ticker"], status=state["note"]["status"])
        return {"visited_nodes": visited}

    def destination(name, state):
        if name in ("data_quality", "market") and state.get("source_error"):
            return "synthesize", "source_failure"
        if name == "data_quality":
            status = state["data_quality"]["status"]
            if status == DataQualityStatus.CONFIRMED_FAULT.value:
                return "synthesize", status
            return "market", status
        if name == "verify_grounding":
            if state["grounding"]["passed"]:
                return "human_review", "checks_passed"
            if state["revision_count"] < min(
                max_revisions, state.get("max_revisions", max_revisions)
            ):
                return "synthesize", "revision_requested"
            return "human_review", "revision_limit"
        return {
            "market": ("sector", "decomposition_ready"),
            "sector": ("issuer_news", "check_alternative_explanations"),
            "issuer_news": (
                "synthesize",
                "source_failure" if state.get("source_error") else "evidence_ready",
            ),
            "synthesize": ("verify_grounding", "draft_ready"),
            "human_review": (END, "pending_external_review"),
        }[name]

    def traced(name, action):
        async def run(state: InvestigationState):
            update = await action(state)
            target, reason = destination(name, {**state, **update})
            update["transitions"] = _record_edge(state, name, target, reason, tracer)
            return update

        return run

    def next_node(state: InvestigationState) -> str:
        return state["transitions"][-1]["to"]

    graph = StateGraph(InvestigationState)
    graph.add_edge(START, "data_quality")
    for name, action, targets in [
        ("data_quality", node_data_quality, ["market", "synthesize"]),
        ("market", node_market, ["sector", "synthesize"]),
        ("sector", node_sector, ["issuer_news"]),
        ("issuer_news", node_issuer_news, ["synthesize"]),
        ("synthesize", node_synthesize, ["verify_grounding"]),
        ("verify_grounding", node_verify_grounding, ["human_review", "synthesize"]),
        ("human_review", review, [END]),
    ]:
        graph.add_node(name, traced(name, action))
        graph.add_conditional_edges(name, next_node, targets)
    return graph.compile()
