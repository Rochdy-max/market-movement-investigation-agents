"""Async stdio MCP client adapter (adapted from TD5/lab07)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from typing import Any, AsyncGenerator

from mcp import Client, StdioServerParameters

from ..config import Settings, get_settings


def _needs_openai_key_for_embeddings(cfg: Settings) -> bool:
    choice = cfg.embed_provider.strip().lower()
    if choice == "openai":
        return True
    if choice == "auto":
        return (
            not cfg.llama_server_url.strip()
            and cfg.llm_provider == "openai"
            and bool(cfg.openai_embed_model.strip())
        )
    return False


def build_mcp_env(
    snapshot_dir: Path,
    portfolio_db: Path,
    settings: Settings | None = None,
) -> dict[str, str]:
    """Build a minimal, least-privilege env dict from Settings for the stdio MCP server.

    The MCP SDK merges these overrides onto its safe default env vars (PATH, HOME, etc.).
    Chat-only keys (e.g. DeepSeek OPENAI_API_KEY, LANGCHAIN_API_KEY) are never leaked.
    """
    cfg = settings or get_settings()
    env = {
        "MMIA_SNAPSHOT_DIR": str(snapshot_dir.resolve()),
        "MMIA_PORTFOLIO_DB": str(portfolio_db.resolve()),
        "DATA_DIR": str(cfg.data_dir),
        "REQUEST_TIMEOUT_SECONDS": str(cfg.request_timeout_seconds),
        "LLM_PROVIDER": cfg.llm_provider,
        "EMBED_PROVIDER": cfg.embed_provider,
        "LLAMA_SERVER_URL": cfg.llama_server_url,
        "LLAMA_SERVER_EMBED_MODEL": cfg.llama_server_embed_model,
        "LLAMA_SERVER_EMBED_ENDPOINT": cfg.llama_server_embed_endpoint,
        "LLAMA_SERVER_API_KEY": cfg.llama_server_api_key,
        "OLLAMA_BASE_URL": cfg.ollama_base_url,
        "OLLAMA_EMBED_MODEL": cfg.ollama_embed_model,
        "OPENAI_BASE_URL": cfg.openai_base_url,
        "OPENAI_EMBED_MODEL": cfg.openai_embed_model,
        # Explicitly blank when unused so the subprocess cannot re-read a chat key from .env.
        "OPENAI_API_KEY": cfg.openai_api_key if _needs_openai_key_for_embeddings(cfg) else "",
    }
    return env


@asynccontextmanager
async def connect(
    snapshot_dir: Path,
    portfolio_db: Path,
    settings: Settings | None = None,
) -> AsyncGenerator[Any, None]:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mmia.mcp.server"],
        env=build_mcp_env(snapshot_dir, portfolio_db, settings),
    )
    async with Client(server) as client:
        yield client


async def list_tools(
    snapshot_dir: Path,
    portfolio_db: Path,
    settings: Settings | None = None,
) -> list[str]:
    async with connect(snapshot_dir, portfolio_db, settings) as client:
        result = await client.list_tools()
        return [tool.name for tool in result.tools]


async def call_tool(client: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments)
    if getattr(result, "is_error", False):
        text_parts = [getattr(block, "text", "") for block in getattr(result, "content", [])]
        detail = " ".join(part for part in text_parts if part).strip() or f"MCP tool {name} failed"
        raise RuntimeError(detail)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in getattr(result, "content", []):
        text = getattr(block, "text", None)
        if text:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
    raise ValueError(f"MCP tool {name} returned no structured payload")
