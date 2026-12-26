"""Environment-backed configuration (no secrets committed)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider routing
    llm_provider: Literal["ollama", "openai", "replay"] = "ollama"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    request_timeout_seconds: int = Field(default=60, ge=1, le=600)

    # Embeddings routing (decoupled from chat LLM so e.g. DeepSeek chat + llama-server embeddings work)
    # "auto" prefers LLAMA_SERVER_URL when set, otherwise the active chat provider, otherwise None (BM25 only).
    embed_provider: Literal["auto", "llama_server", "ollama", "openai", "none"] = "auto"

    # llama-server container (OpenAI-compatible `/v1/embeddings` or native `/embedding`)
    llama_server_url: str = ""
    llama_server_embed_model: str = ""
    llama_server_embed_endpoint: str = "/v1/embeddings"
    llama_server_api_key: str = ""

    # Ollama (local open-source default)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    ollama_embed_model: str = "nomic-embed-text"

    # OpenAI-compatible API (DeepSeek, OpenAI, llama-server, etc.)
    openai_base_url: str = "https://api.deepseek.com"
    openai_api_key: str = ""
    openai_model: str = "deepseek-chat"
    openai_embed_model: str = ""
    openai_input_cost_per_1m: float = 0.0
    openai_output_cost_per_1m: float = 0.0

    # LangSmith (optional, disabled by default for offline runs)
    langsmith_tracing: bool | None = None
    langsmith_api_key: str = Field(default="", repr=False)
    langsmith_project: str = ""
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "market-movement-investigation-agents"

    # Execution guardrails & limits
    max_graph_steps: int = Field(default=12, ge=1, le=50)
    max_tool_calls: int = Field(default=10, ge=1, le=50)
    max_tool_retries: int = Field(default=2, ge=0, le=5)
    max_revision_loops: int = Field(default=1, ge=0, le=3)

    # Local paths
    data_dir: Path = Path("data")
    portfolio_db_path: Path = Path("data/portfolio.db")
    snapshot_dir: Path = Path("data/snapshots/v1")
    traces_dir: Path = Path("artifacts/traces")
    reports_dir: Path = Path("artifacts/reports")
    replay_cache_path: Path = Path("data/replay_cache.json")

    def resolved_snapshot_dir(self) -> Path:
        return self.snapshot_dir.resolve()

    def resolved_portfolio_db(self) -> Path:
        return self.portfolio_db_path.resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
