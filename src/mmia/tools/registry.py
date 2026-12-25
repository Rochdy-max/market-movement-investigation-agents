"""Guarded MCP ToolRegistry with bounded retries, timeouts, and inspectable trace records."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..mcp.client import call_tool as mcp_call_tool
from ..observability.tracing import Tracer
from .guardrails import GuardrailViolation, ToolGuardrails


class ToolRegistry:
    def __init__(
        self,
        client: Any,
        tracer: Tracer,
        *,
        max_calls: int = 10,
        max_retries: int = 2,
        timeout_seconds: float = 30.0,
    ):
        self.client = client
        self.tracer = tracer
        self.guardrails = ToolGuardrails(max_calls=max_calls)
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.calls_used = 0
        self.tool_results: list[dict[str, Any]] = []

    async def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            self.guardrails.validate(name, arguments, self.calls_used)
        except GuardrailViolation as exc:
            self.tracer.record("mcp_call_blocked", tool=name, reason=str(exc))
            raise

        self.calls_used += 1
        call_num = self.calls_used
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            t0 = time.perf_counter()
            self.tracer.record(
                "mcp_call_started",
                tool=name,
                call_number=call_num,
                attempt=attempt,
                arguments=arguments,
            )
            try:
                result = await asyncio.wait_for(
                    mcp_call_tool(self.client, name, arguments),
                    timeout=self.timeout_seconds,
                )
                if not isinstance(result, dict):
                    raise ValueError(f"Expected dict from {name}, got {type(result).__name__}")
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.tool_results.append(
                    {"tool": name, "call_number": call_num, "arguments": arguments, "result": result}
                )
                self.tracer.record(
                    "mcp_call_finished",
                    tool=name,
                    call_number=call_num,
                    attempt=attempt,
                    status="ok",
                    latency_ms=latency_ms,
                    result=result,
                )
                return result
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_exc = exc
                self.tracer.record(
                    "mcp_call_finished",
                    tool=name,
                    call_number=call_num,
                    attempt=attempt,
                    status="error",
                    latency_ms=latency_ms,
                    error_type=type(exc).__name__,
                    error=str(exc)[:300],
                )
                if attempt <= self.max_retries:
                    await asyncio.sleep(0.1 * attempt)

        assert last_exc is not None
        raise last_exc
