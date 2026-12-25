"""LLM provider protocol and response metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    from_replay: bool = False


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        schema: dict[str, object] | None = None,
    ) -> LLMResponse: ...

    def embed(self, texts: list[str]) -> list[list[float]] | None: ...
