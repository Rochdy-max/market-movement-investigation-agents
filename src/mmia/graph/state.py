"""Shared LangGraph workflow state."""

from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):
    ticker: str
    as_of_date: str
    cutoff_ts: str
    anomaly: dict[str, Any]
    data_quality: dict[str, Any] | None
    factors: dict[str, Any] | None
    news_evidence: list[dict[str, Any]]
    note: dict[str, Any] | None
    grounding: dict[str, Any] | None
    revision_count: int
    max_revisions: int
    revision_feedback: str
    source_error: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    visited_nodes: list[str]
    transitions: list[dict[str, str]]
    hypotheses: list[dict[str, Any]]
