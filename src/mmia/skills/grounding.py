"""Check numerical claims and document references against visible tool results."""

from __future__ import annotations

import math
import re
from typing import Any

from ..schemas import GroundingAudit, GroundingIssue

_NUMBER = re.compile(
    r"(?<![\w])([+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))(?:\s*(%|bps?\b|basis points?\b))?",
    re.I,
)
_CITATION = re.compile(r"\[([A-Za-z0-9_][A-Za-z0-9_.-]*)\]")
_CONTEXT = re.compile(
    r"\bCAC\s*40\b(?!\s*%)|\b\d{4}-\d{2}-\d{2}(?:T[\d:.+-]+Z?)?"
    r"|^\s*\d+[.)]\s+", re.I | re.M,
)
_DOWN = re.compile(r"\b(?:fell|lost|dropped|declined|down|decreased|plunged|loss|drop|decline)"
                   r"(?:\s+(?:by|of))?\s*$", re.I)
_RATIO_FIELDS = {
    "portfolio_weight", "weight", "market_component", "sector_component",
    "idiosyncratic_residual", "alpha", "bounce_back", "peer_returns",
}


def _collect(obj: Any, values: dict[str, list[float]], key: str = "") -> None:
    if isinstance(obj, dict):
        for name, value in obj.items():
            _collect(value, values, key if key == "peer_returns" else name)
    elif isinstance(obj, list):
        for item in obj:
            _collect(item, values, key)
    elif isinstance(obj, (float, int)) and not isinstance(obj, bool) and math.isfinite(obj):
        if key == "score":
            return  # Search relevance is not a financial observation.
        if key.endswith("_bps") or key == "bps":
            values["bps"].append(obj)
        elif key.endswith(("_pct", "_percent")):
            values["%"].append(obj)
        else:
            values[""].append(obj)
            if key.endswith("_return") or key == "return" or key in _RATIO_FIELDS:
                values["%"].append(obj * 100)
                values["bps"].append(obj * 10_000)


def verify_numerical_grounding(
    text: str,
    tool_results: list[dict[str, Any]],
    allowed_doc_ids: set[str],
    *,
    cited_doc_ids: list[str] | None = None,
    rel_tol: float = 1e-9,
    abs_tol: float = 0.005,
) -> GroundingAudit:
    """Check values at the report's two-decimal precision, preserving units and signs."""
    values: dict[str, list[float]] = {"": [], "%": [], "bps": []}
    for entry in tool_results:
        _collect(entry.get("result", entry), values)

    citations = set(cited_doc_ids or [])
    for label in _CITATION.findall(text):
        if label in allowed_doc_ids or not label.upper().endswith(".PA"):
            citations.add(label)
    invalid = sorted(citations - allowed_doc_ids)
    cleaned = _CONTEXT.sub(" ", _CITATION.sub(" ", text)).replace("−", "-")
    checked, unsupported = [], []
    for match in _NUMBER.finditer(cleaned):
        raw, suffix = match.groups()
        unit = "bps" if suffix and suffix != "%" else suffix or ""
        if not unit and re.fullmatch(r"20\d{2}", raw):
            continue  # Calendar year in a headline.
        token = raw + (suffix or "")
        checked.append(token)
        value = float(raw.replace(",", "."))
        if raw[0] not in "+-" and _DOWN.search(cleaned[:match.start()]):
            value = -value
        if not any(
            value * known >= 0
            and math.isclose(value, known, rel_tol=rel_tol, abs_tol=abs_tol + 1e-12)
            for known in values[unit]
        ):
            unsupported.append(token)

    issues = [
        GroundingIssue(issue_type="ungrounded_number", value=n,
                       detail=f"Number '{n}' not supported by visible tool results.")
        for n in unsupported
    ] + [
        GroundingIssue(issue_type="invalid_citation", value=doc,
                       detail=f"Document '{doc}' was not returned by the news search.")
        for doc in invalid
    ]
    return GroundingAudit(
        passed=not issues, checked_numbers=checked, ungrounded_numbers=unsupported,
        cited_doc_ids=sorted(citations), invalid_doc_ids=invalid, issues=issues,
    )
