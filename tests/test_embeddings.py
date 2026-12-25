import json

import pytest

from mmia.config import Settings
from mmia.providers.embeddings import (
    LlamaServerEmbeddings,
    _parse_embeddings_response,
    get_embedding_provider,
    normalize_llama_embeddings_url,
)


def test_normalize_llama_embeddings_url():
    assert normalize_llama_embeddings_url("http://llama-server:8080") == "http://llama-server:8080/v1/embeddings"
    assert normalize_llama_embeddings_url("http://llama-server:8080/v1") == "http://llama-server:8080/v1/embeddings"
    assert normalize_llama_embeddings_url("http://localhost:8080/", "/embedding") == "http://localhost:8080/embedding"


def test_parse_openai_and_native_llama_payloads():
    openai_payload = {
        "data": [
            {"index": 1, "embedding": [0.3, 0.4]},
            {"index": 0, "embedding": [0.1, 0.2]},
        ]
    }
    assert _parse_embeddings_response(openai_payload, expected_count=2) == [[0.1, 0.2], [0.3, 0.4]]

    native_batch = [
        {"index": 0, "embedding": [[1.0, 2.0]]},
        {"index": 1, "embedding": [[3.0, 4.0]]},
    ]
    assert _parse_embeddings_response(native_batch, expected_count=2) == [[1.0, 2.0], [3.0, 4.0]]

    native_single = {"embedding": [5.0, 6.0]}
    assert _parse_embeddings_response(native_single, expected_count=1) == [[5.0, 6.0]]


def test_embedding_provider_routing_and_deepseek_combo():
    # Auto prefers llama-server when URL is configured (even when chat is DeepSeek/openai)
    s_llama = Settings(
        llm_provider="openai",
        openai_api_key="dummy",
        openai_embed_model="",
        embed_provider="auto",
        llama_server_url="http://llama-server:8080",
        llama_server_embed_model="bge-m3",
    )
    emb = get_embedding_provider(s_llama)
    assert isinstance(emb, LlamaServerEmbeddings)
    assert emb.url == "http://llama-server:8080/v1/embeddings"
    assert emb.model == "bge-m3"

    # DeepSeek without llama-server cleanly returns None (BM25 lexical fallback)
    s_bm25 = Settings(
        llm_provider="openai",
        openai_api_key="dummy",
        openai_embed_model="",
        embed_provider="auto",
        llama_server_url="",
    )
    assert get_embedding_provider(s_bm25) is None

    # Explicit llama_server without URL fails clearly
    s_missing = Settings(embed_provider="llama_server", llama_server_url="")
    with pytest.raises(ValueError, match="LLAMA_SERVER_URL"):
        get_embedding_provider(s_missing)


def test_llama_server_embed_sends_request(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"data": [{"index": 0, "embedding": [0.5, -0.5]}]}).encode("utf-8")

    def _fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["auth"] = req.headers.get("Authorization")
        return _FakeResp()

    monkeypatch.setattr("mmia.providers.embeddings.urlopen", _fake_urlopen)
    emb = LlamaServerEmbeddings(
        Settings(
            embed_provider="llama_server",
            llama_server_url="http://llama-server:8080",
            llama_server_embed_model="nomic-embed",
            llama_server_api_key="local-token",
        )
    )
    vectors = emb.embed(["Sanofi guidance cut"])
    assert vectors == [[0.5, -0.5]]
    assert captured["url"] == "http://llama-server:8080/v1/embeddings"
    assert captured["body"] == {"input": ["Sanofi guidance cut"], "model": "nomic-embed"}
    assert captured["auth"] == "Bearer local-token"
