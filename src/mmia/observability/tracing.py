"""Redacted JSONL tracer + optional LangSmith config helper (adapted from TD5)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langsmith import Client, tracing_context

from ..config import Settings

REDACTED_KEYS = {
    "langsmith_api_key",
    "api_key",
    "openai_api_key",
    "langchain_api_key",
    "authorization",
    "token",
    "secret",
}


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
            "time": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **_redact(details),
        }
        self.events.append(row)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")
        return row


@contextmanager
def configure_langsmith(settings: Settings, provider: str, tracer: Tracer):
    """Scope tracing to this run. Offline replay overrides ambient tracing flags."""
    enabled = settings.langsmith_tracing
    if enabled is None:
        enabled = settings.langchain_tracing_v2
    key = settings.langsmith_api_key or settings.langchain_api_key
    project = settings.langsmith_project or settings.langchain_project
    client = None
    status = "disabled"
    if provider == "replay":
        status = "offline"
    elif enabled and not key:
        status = "missing_key"
    elif enabled:
        try:
            client = Client(
                api_key=key,
                api_url=settings.langsmith_endpoint,
                hide_inputs=True,
                hide_outputs=True,
            )
            status = "configured"
        except (ValueError, RuntimeError, OSError):
            status = "client_error"
    tracer.record("langsmith", status=status, project=project)
    with tracing_context(
        enabled=client is not None,
        client=client,
        project_name=project,
        metadata={"mmia_run_id": tracer.run_id, "engine": provider},
    ):
        yield
    if client is not None:
        try:
            client.flush()
        except (RuntimeError, ValueError, OSError):
            tracer.record("langsmith_flush_error")
