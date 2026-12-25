"""Guardrails for MCP tool execution (allow-list, budgets, strict argument validation)."""

from __future__ import annotations

import re
from typing import Any


class GuardrailViolation(ValueError):
    """Raised before an unsafe, unpermitted, or over-budget tool call runs."""


ALLOWED_TOOLS = frozenset(
    {
        "get_portfolio_positions",
        "get_price_series",
        "compute_anomaly_metrics",
        "check_data_quality",
        "decompose_factor_move",
        "get_corporate_actions",
        "search_news_snapshot",
        "get_news_article",
    }
)

_TICKER_RE = re.compile(r"^[A-Z0-9^._-]{1,20}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_RETRIEVAL_MODES = frozenset({"auto", "hybrid", "bm25", "dense"})


class ToolGuardrails:
    def __init__(self, max_calls: int = 10):
        self.max_calls = max_calls

    def validate(self, tool_name: str, arguments: dict[str, Any], calls_used: int) -> None:
        if tool_name not in ALLOWED_TOOLS:
            raise GuardrailViolation(f"Tool '{tool_name}' is not in the allow-list")
        if calls_used >= self.max_calls:
            raise GuardrailViolation(f"Tool call budget exhausted (max {self.max_calls})")
        if not isinstance(arguments, dict):
            raise GuardrailViolation("Tool arguments must be a dictionary")

        if "ticker" in arguments:
            ticker = arguments["ticker"]
            if ticker != "" and (not isinstance(ticker, str) or not _TICKER_RE.fullmatch(ticker)):
                raise GuardrailViolation(f"Invalid ticker argument: {ticker!r}")
        for date_key in ("as_of_date", "start_date", "end_date"):
            if date_key in arguments and arguments[date_key] != "":
                val = arguments[date_key]
                if not isinstance(val, str) or not _DATE_RE.fullmatch(val):
                    raise GuardrailViolation(f"Invalid date format for {date_key}: {val!r}")
        if tool_name == "search_news_snapshot":
            q = arguments.get("query", "")
            if not isinstance(q, str) or not q.strip() or len(q) > 300:
                raise GuardrailViolation("query must be a non-empty string <= 300 chars")
            if not isinstance(arguments.get("cutoff_ts"), str) or not arguments["cutoff_ts"].strip():
                raise GuardrailViolation("cutoff_ts is required for temporal filtering")
            top_k = arguments.get("top_k", 5)
            if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 10:
                raise GuardrailViolation("top_k must be an integer between 1 and 10")
            if "mode" in arguments:
                mode = arguments["mode"]
                if not isinstance(mode, str) or mode.strip().lower() not in _RETRIEVAL_MODES:
                    raise GuardrailViolation(
                        f"mode must be one of {sorted(_RETRIEVAL_MODES)}, got {mode!r}"
                    )
        elif tool_name == "get_news_article":
            doc_id = arguments.get("doc_id")
            if not isinstance(doc_id, str) or not _DOC_ID_RE.fullmatch(doc_id):
                raise GuardrailViolation(f"Invalid doc_id: {doc_id!r}")
            if not isinstance(arguments.get("cutoff_ts"), str) or not arguments["cutoff_ts"].strip():
                raise GuardrailViolation("cutoff_ts is required for temporal filtering")
