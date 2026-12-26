"""Read-only helpers for local Streamlit dashboard data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..data.snapshot import load_prices


def available_market_dates(snapshot_dir: Path) -> list[str]:
    prices = load_prices(snapshot_dir)
    if "^FCHI" not in prices:
        raise KeyError("Market index ^FCHI is missing from the configured snapshot.")
    return [stamp.date().isoformat() for stamp in prices["^FCHI"].index]


def list_trace_files(traces_dir: Path) -> list[Path]:
    if not traces_dir.exists():
        return []
    if not traces_dir.is_dir():
        raise NotADirectoryError(f"Trace path is not a directory: {traces_dir}")
    return sorted(
        traces_dir.glob("trace_*.jsonl"), key=lambda path: path.stat().st_mtime, reverse=True
    )


def load_trace_events(trace_path: Path) -> list[dict[str, Any]]:
    if trace_path.suffix != ".jsonl" or not trace_path.name.startswith("trace_"):
        raise ValueError(f"Not an MMIA trace file: {trace_path.name}")
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        trace_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {trace_path}:{line_number}: {exc}") from exc
        if not isinstance(event, dict):
            raise TypeError(f"Trace event at {trace_path}:{line_number} must be a JSON object.")
        events.append(event)
    return events
