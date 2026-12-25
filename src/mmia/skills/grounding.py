"""Skill: deterministic numerical & citation grounding verifier."""

from __future__ import annotations

import re
from typing import Any

from ..schemas import GroundingAudit, GroundingIssue

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:[.,]\d+)?)\s*(%|bps)?", re.IGNORECASE)
_CITATION_RE = re.compile(r"\[([A-Z0-9][A-Za-z0-9_-]{3,79})\]")
_INDEX_NAME_RE = re.compile(
    r"\b(?:CAC\s+40|S&P\s+500|EURO\s+STOXX\s+(?:50|600)|STOXX\s+(?:50|600)|FTSE\s+(?:100|250)|DAX\s+40|EURONEXT\s+100|SBF\s+120)\b",
    re.IGNORECASE,
)


def _collect_numbers(obj: Any, bucket: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        bucket.append(val)
        # Also allow percentage representation of decimal ratios (e.g. -0.20 -> -20.0%)
        if abs(val) <= 2.0:
            bucket.append(val * 100.0)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, bucket)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_numbers(item, bucket)


def _is_date_or_year(raw: str) -> bool:
    if re.fullmatch(r"20\d{2}", raw):
        return True
    return False


def verify_numerical_grounding(
    text: str,
    tool_results: list[dict[str, Any]],
    allowed_doc_ids: set[str],
    *,
    cited_doc_ids: list[str] | None = None,
    rel_tol: float = 0.02,
    abs_tol: float = 0.15,
) -> GroundingAudit:
    """Verify every reported number and cited doc_id appears in visible tool results."""
    known_numbers: list[float] = []
    for entry in tool_results:
        _collect_numbers(entry.get("result", entry), known_numbers)

    # Remove inline dates (YYYY-MM-DD), citation brackets, and index proper names (e.g. "CAC 40")
    # before scanning numeric claims.
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    cleaned = _CITATION_RE.sub(" ", cleaned)
    cleaned = _INDEX_NAME_RE.sub(" ", cleaned)

    checked: list[str] = []
    ungrounded: list[str] = []
    issues: list[GroundingIssue] = []

    for match in _NUMBER_RE.finditer(cleaned):
        raw_num, unit = match.group(1), (match.group(2) or "")
        normalized = raw_num.replace(",", ".")
        if not unit and _is_date_or_year(normalized):
            continue
        # Ignore small ordinal/list integers with no financial unit (e.g. "1.", "2")
        if not unit and "." not in normalized and abs(float(normalized)) <= 5:
            continue
        token = f"{raw_num}{unit}"
        checked.append(token)
        value = float(normalized)
        matched = False
        for known in known_numbers:
            if abs(value - known) <= max(abs_tol, rel_tol * abs(known)):
                matched = True
                break
            # Allow sign-insensitive mention when wording explains magnitude ("fell 8%")
            if abs(abs(value) - abs(known)) <= max(abs_tol, rel_tol * abs(known)):
                matched = True
                break
        if not matched:
            ungrounded.append(token)
            issues.append(
                GroundingIssue(
                    issue_type="ungrounded_number",
                    detail=f"Number '{token}' not found in visible MCP tool results.",
                    value=token,
                )
            )

    found_citations = set(cited_doc_ids or []) | set(_CITATION_RE.findall(text))
    # Exclude tickers/short labels that are not doc IDs if formatted cleanly
    invalid_citations = sorted(cid for cid in found_citations if cid.startswith("NEWS-") and cid not in allowed_doc_ids)
    for cid in invalid_citations:
        issues.append(
            GroundingIssue(
                issue_type="invalid_citation",
                detail=f"Cited doc_id '{cid}' was not returned by search_news_snapshot.",
                value=cid,
            )
        )

    return GroundingAudit(
        passed=not ungrounded and not invalid_citations,
        checked_numbers=checked,
        ungrounded_numbers=ungrounded,
        cited_doc_ids=sorted(found_citations),
        invalid_doc_ids=invalid_citations,
        issues=issues,
    )
