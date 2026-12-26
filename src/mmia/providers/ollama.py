"""Local Ollama provider adapter (default)."""

from __future__ import annotations

import json
import time
from urllib.request import Request, urlopen

from ..config import Settings
from .base import LLMResponse


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings):
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.embed_model = settings.ollama_embed_model
        self.timeout = settings.request_timeout_seconds

    def _post(self, endpoint: str, payload: dict[str, object]) -> dict:
        req = Request(
            self.base_url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        body: dict[str, object] = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": temperature, "num_predict": 1536},
        }
        if schema is not None:
            body["format"] = schema
        t0 = time.perf_counter()
        result = self._post("/api/chat", body)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = result.get("message", {}).get("content")
        if content is None:
            raise ValueError("Ollama returned no message content")
        return LLMResponse(
            text=content,
            provider=self.name,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=int(result.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(result.get("eval_count", 0) or 0),
            estimated_cost_usd=0.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.embed_model:
            return None
        result = self._post(
            "/api/embed",
            {"model": self.embed_model, "input": texts, "truncate": False},
        )
        return result.get("embeddings")
