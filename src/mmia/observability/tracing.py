"""Redacted JSONL tracer + optional LangSmith config helper (adapted from TD5)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from ..config import Settings


REDACTED_KEYS = {"api_key", "openai_api_key", "langchain_api_key", "authorization", "token", "secret"}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if k.lower() in REDACTED_KEYS else _redact(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class Tracer:
    def __init__(self, path: Path, run_id: str):
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, Any]] = []

    def record(self, event: str, **details: Any) -> dict[str, Any]:
        row = {
            "time": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **_redact(details),
        }
        self.events.append(row)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")
        return row


def configure_langsmith(settings: Settings) -> bool:
    """Enable LangSmith tracing only when explicitly configured; never fail offline runs."""
    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        return True
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False
