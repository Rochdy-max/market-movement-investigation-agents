"""Deterministic offline replay provider (zero API keys, zero network)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..config import Settings
from .base import LLMResponse


class ReplayProvider:
    name = "replay"
    model = "deterministic-replay-v1"

    def __init__(self, settings: Settings):
        self.cache_path: Path = settings.replay_cache_path
        self._cache: dict[str, str] = {}
        if self.cache_path.is_file():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = {str(k): str(v) for k, v in loaded.items()}
            except json.JSONDecodeError:
                self._cache = {}

    @staticmethod
    def _key(system: str, prompt: str) -> str:
        raw = f"{system}\n---\n{prompt}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        key = self._key(system, prompt)
        if key in self._cache:
            return LLMResponse(
                text=self._cache[key],
                provider=self.name,
                model=self.model,
                latency_ms=1.0,
                from_replay=True,
            )
        # Fallback deterministic JSON shell: downstream grounding/synthesis handles structured facts.
        fallback = json.dumps(
            {
                "mode": "replay_fallback",
                "note": "No cached LLM output found; deterministic structured synthesis used.",
            }
        )
        return LLMResponse(
            text=fallback,
            provider=self.name,
            model=self.model,
            latency_ms=1.0,
            from_replay=True,
        )

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None
