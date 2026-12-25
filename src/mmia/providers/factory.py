"""Provider factory."""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import LLMProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider
from .replay import ReplayProvider


def get_provider(provider_name: str | None = None, settings: Settings | None = None) -> LLMProvider:
    cfg = settings or get_settings()
    chosen = (provider_name or cfg.llm_provider).strip().lower()
    if chosen == "ollama":
        return OllamaProvider(cfg)
    if chosen == "openai":
        return OpenAICompatProvider(cfg)
    if chosen == "replay":
        return ReplayProvider(cfg)
    raise ValueError(f"Unsupported LLM_PROVIDER: {chosen!r} (expected 'ollama', 'openai', or 'replay')")
