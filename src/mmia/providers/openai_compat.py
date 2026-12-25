"""OpenAI-compatible API adapter (supports DeepSeek via https://api.deepseek.com)."""

from __future__ import annotations

import json
import time

from ..config import Settings
from .base import LLMResponse


class OpenAICompatProvider:
    name = "openai"

    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai (set it in .env, never commit it)"
            )
        from openai import OpenAI

        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_model
        self.embed_model = settings.openai_embed_model.strip()
        self.timeout = settings.request_timeout_seconds
        self.in_cost = settings.openai_input_cost_per_1m
        self.out_cost = settings.openai_output_cost_per_1m
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=self.base_url)

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        schema: dict[str, object] | None = None,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "timeout": self.timeout,
        }
        if schema is not None:
            # json_object is broadly compatible with DeepSeek and OpenAI-compatible endpoints.
            kwargs["response_format"] = {"type": "json_object"}
            messages[0]["content"] = (
                f"{system}\n\nReturn strictly valid JSON matching this schema:\n"
                f"{json.dumps(schema)}"
            )

        t0 = time.perf_counter()
        result = self.client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content = result.choices[0].message.content
        if not content:
            raise ValueError("OpenAI-compatible endpoint returned empty content")

        usage = getattr(result, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = (p_tok * self.in_cost + c_tok * self.out_cost) / 1_000_000.0

        return LLMResponse(
            text=content,
            provider=self.name,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_cost_usd=round(cost, 8),
        )

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        # DeepSeek does not expose /embeddings: gracefully fall back to lexical retrieval.
        if not self.embed_model:
            return None
        result = self.client.embeddings.create(model=self.embed_model, input=texts)
        return [row.embedding for row in result.data]
