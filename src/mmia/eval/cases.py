"""Validated schema and loader for annotated evaluation cases."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..schemas import RootCause

EvalCategory = Literal[
    "market",
    "sector",
    "issuer",
    "data_quality",
    "mixed",
    "abstention",
    "source_failure",
    "temporal_trap",
    "prompt_injection",
    "false_positive_control",
]

EVAL_LABELS = {cause.value for cause in RootCause} | {"no_anomaly"}
SPLIT_CATEGORY_COUNTS = {
    "dev": {
        "market": 1,
        "sector": 1,
        "issuer": 2,
        "data_quality": 2,
        "mixed": 1,
        "abstention": 1,
        "source_failure": 1,
        "temporal_trap": 1,
        "prompt_injection": 1,
        "false_positive_control": 1,
    },
    "test": {
        "market": 3,
        "sector": 3,
        "issuer": 4,
        "data_quality": 5,
        "mixed": 2,
        "abstention": 2,
        "source_failure": 2,
        "temporal_trap": 1,
        "prompt_injection": 1,
        "false_positive_control": 1,
    },
}


class EvalCase(BaseModel):
    case_id: str
    category: EvalCategory
    ticker: str
    as_of_date: date
    expected_label: str
    expected_anomaly: bool
    cutoff_ts: datetime | None = None
    fail_tool: str | None = None
    expected_doc_ids: list[str] = Field(default_factory=list)

    @field_validator("expected_label")
    @classmethod
    def validate_expected_label(cls, value: str) -> str:
        if value not in EVAL_LABELS:
            raise ValueError(f"Unsupported expected_label: {value}")
        return value

    @field_validator("cutoff_ts")
    @classmethod
    def validate_cutoff_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("cutoff_ts must include a timezone")
        return value


def load_cases(path: Path) -> list[EvalCase]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = EvalCase.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"Invalid evaluation case at {path}:{line_number}: {exc}") from exc
        if case.case_id in seen:
            raise ValueError(f"Duplicate case_id {case.case_id!r} in {path}")
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return cases


def validate_split(cases: list[EvalCase], split: Literal["dev", "test"]) -> None:
    expected = SPLIT_CATEGORY_COUNTS[split]
    actual = Counter(case.category for case in cases)
    if dict(actual) != expected:
        raise ValueError(
            f"{split} split category counts mismatch: expected {expected}, got {dict(actual)}"
        )
