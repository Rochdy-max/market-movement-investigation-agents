"""Decoupled embedding providers (llama-server, Ollama, OpenAI-compatible, or none).

Allows mixing chat and embedding backends cleanly — for example:
- DeepSeek chat (`LLM_PROVIDER=openai`) + `llama-server` container embeddings
  (`EMBED_PROVIDER=llama_server`, `LLAMA_SERVER_URL=http://llama-server:8080`)
- Ollama chat + `llama-server` embeddings
- DeepSeek chat + lexical BM25 only (`EMBED_PROVIDER=none`)
"""

from __future__ import annotations

import json
from typing import Any, Protocol
from urllib.request import Request, urlopen

from ..config import Settings


class EmbeddingProvider(Protocol):
    name: str
    model: str
    embedding_id: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def normalize_llama_embeddings_url(base_url: str, endpoint: str = "/v1/embeddings") -> str:
    """Build a valid embeddings URL from either `http://host:8080` or `http://host:8080/v1`."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("LLAMA_SERVER_URL is empty")
    ep = endpoint.strip()
    if not ep.startswith("/"):
        ep = "/" + ep
    if cleaned.endswith("/v1") and ep.startswith("/v1/"):
        return cleaned + ep[3:]
    if cleaned.endswith("/embeddings") or cleaned.endswith("/embedding"):
        return cleaned
    return cleaned + ep


def _parse_embeddings_response(payload: Any, expected_count: int) -> list[list[float]]:
    """Parse OpenAI-compatible `/v1/embeddings` and native llama.cpp `/embedding` payloads."""
    # OpenAI format: {"data": [{"index": 0, "embedding": [...]}, ...]}
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        rows = sorted(payload["data"], key=lambda r: int(r.get("index", 0)))
        vectors = [list(map(float, row["embedding"])) for row in rows]
        if len(vectors) != expected_count:
            raise ValueError(f"Expected {expected_count} embeddings, got {len(vectors)}")
        return vectors

    # Native llama.cpp batch format: [{"index": 0, "embedding": [[...]]}, ...]
    if isinstance(payload, list):
        rows = sorted(
            payload,
            key=lambda r: int(r.get("index", 0)) if isinstance(r, dict) else 0,
        )
        vectors = []
        for row in rows:
            emb = row.get("embedding") if isinstance(row, dict) else row
            if isinstance(emb, list) and emb and isinstance(emb[0], list):
                emb = emb[0]
            if not isinstance(emb, list):
                raise ValueError("Malformed native llama-server embedding item")
            vectors.append([float(x) for x in emb])
        if len(vectors) != expected_count:
            raise ValueError(f"Expected {expected_count} embeddings, got {len(vectors)}")
        return vectors

    # Single-object llama.cpp format: {"embedding": [...]} or {"embedding": [[...]]}
    if isinstance(payload, dict) and "embedding" in payload:
        emb = payload["embedding"]
        if isinstance(emb, list) and emb and isinstance(emb[0], list):
            emb = emb[0]
        if not isinstance(emb, list):
            raise ValueError("Malformed llama-server embedding field")
        if expected_count != 1:
            raise ValueError(f"Single embedding returned for batch of {expected_count}")
        return [[float(x) for x in emb]]

    raise ValueError(f"Unrecognized embeddings payload shape: {type(payload).__name__}")


class LlamaServerEmbeddings:
    """Client for a dedicated `llama-server --embeddings` container (no SDK required)."""

    name = "llama_server"

    def __init__(self, settings: Settings):
        if not settings.llama_server_url.strip():
            raise ValueError(
                "LLAMA_SERVER_URL is required when EMBED_PROVIDER=llama_server "
                "(e.g. http://llama-server:8080)"
            )
        self.base_url = settings.llama_server_url.strip().rstrip("/")
        self.endpoint = settings.llama_server_embed_endpoint.strip() or "/v1/embeddings"
        self.url = normalize_llama_embeddings_url(self.base_url, self.endpoint)
        self.model = settings.llama_server_embed_model.strip() or "default"
        self.api_key = settings.llama_server_api_key.strip()
        self.timeout = settings.request_timeout_seconds
        self.embedding_id = f"llama_server:{self.base_url}:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if self.url.endswith("/embedding"):
            # Native single-prompt llama.cpp endpoint fallback
            vectors: list[list[float]] = []
            for text in texts:
                body = json.dumps({"content": text}).encode("utf-8")
                req = Request(self.url, data=body, headers=headers)
                with urlopen(req, timeout=self.timeout) as resp:
                    payload = json.load(resp)
                vectors.extend(_parse_embeddings_response(payload, expected_count=1))
            return vectors

        # Standard OpenAI-compatible `/v1/embeddings` endpoint on llama-server
        payload_dict: dict[str, object] = {"input": texts}
        if self.model and self.model != "default":
            payload_dict["model"] = self.model
        req = Request(self.url, data=json.dumps(payload_dict).encode("utf-8"), headers=headers)
        with urlopen(req, timeout=self.timeout) as resp:
            payload = json.load(resp)
        return _parse_embeddings_response(payload, expected_count=len(texts))


class OllamaEmbeddings:
    name = "ollama"

    def __init__(self, settings: Settings):
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_embed_model.strip()
        if not self.model:
            raise ValueError("OLLAMA_EMBED_MODEL is required when EMBED_PROVIDER=ollama")
        self.timeout = settings.request_timeout_seconds
        self.embedding_id = f"ollama:{self.base_url}:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = json.dumps(
            {"model": self.model, "input": texts, "truncate": False}
        ).encode("utf-8")
        req = Request(
            self.base_url + "/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=self.timeout) as resp:
            result = json.load(resp)
        return [[float(x) for x in vec] for vec in result["embeddings"]]


class OpenAIEmbeddings:
    name = "openai"

    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBED_PROVIDER=openai")
        if not settings.openai_embed_model.strip():
            raise ValueError(
                "OPENAI_EMBED_MODEL is required when EMBED_PROVIDER=openai "
                "(DeepSeek does not expose /embeddings; use EMBED_PROVIDER=llama_server or none)"
            )
        from openai import OpenAI

        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_embed_model.strip()
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=self.base_url)
        self.embedding_id = f"openai:{self.base_url}:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self.client.embeddings.create(model=self.model, input=texts)
        return [[float(x) for x in row.embedding] for row in result.data]


def get_embedding_provider(settings: Settings) -> EmbeddingProvider | None:
    """Resolve the configured embedding backend, returning None for lexical-only BM25."""
    choice = settings.embed_provider.strip().lower()
    if choice == "none":
        return None
    if choice == "llama_server":
        return LlamaServerEmbeddings(settings)
    if choice == "ollama":
        return OllamaEmbeddings(settings)
    if choice == "openai":
        return OpenAIEmbeddings(settings)
    if choice == "auto":
        if settings.llama_server_url.strip():
            return LlamaServerEmbeddings(settings)
        if settings.llm_provider == "ollama" and settings.ollama_embed_model.strip():
            return OllamaEmbeddings(settings)
        if (
            settings.llm_provider == "openai"
            and settings.openai_api_key.strip()
            and settings.openai_embed_model.strip()
        ):
            return OpenAIEmbeddings(settings)
        return None
    raise ValueError(
        f"Unsupported EMBED_PROVIDER: {choice!r} "
        "(expected 'auto', 'llama_server', 'ollama', 'openai', or 'none')"
    )
