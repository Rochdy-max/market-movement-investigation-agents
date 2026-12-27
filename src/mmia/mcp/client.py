"""Async stdio MCP client adapter (adapted from TD5/lab07)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any, AsyncGenerator

from mcp import Client, StdioServerParameters


# The stdio server runs in a separate process. Forward only embedding settings.
_EMBED_ENV = (
    "EMBED_PROVIDER", "LLM_PROVIDER", "REQUEST_TIMEOUT_SECONDS",
    "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_EMBED_MODEL",
    "OLLAMA_BASE_URL", "OLLAMA_EMBED_MODEL",
    "LLAMA_SERVER_URL", "LLAMA_SERVER_EMBED_MODEL", "LLAMA_SERVER_EMBED_ENDPOINT",
    "LLAMA_SERVER_API_KEY",
)


@asynccontextmanager
async def connect(snapshot_dir: Path, portfolio_db: Path) -> AsyncGenerator[Any, None]:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mmia.mcp.server"],
        env={
            **{key: os.environ[key] for key in _EMBED_ENV if key in os.environ},
            "MMIA_SNAPSHOT_DIR": str(snapshot_dir.resolve()),
            "MMIA_PORTFOLIO_DB": str(portfolio_db.resolve()),
        },
    )
    async with Client(server) as client:
        yield client


async def list_tools(snapshot_dir: Path, portfolio_db: Path) -> list[str]:
    async with connect(snapshot_dir, portfolio_db) as client:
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
