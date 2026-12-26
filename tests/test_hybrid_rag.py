from datetime import datetime, timezone
from pathlib import Path

import pytest

from mmia.config import Settings
from mmia.data.snapshot import generate_synthetic_snapshot
from mmia.mcp import server as mcp_server
from mmia.mcp.client import build_mcp_env
from mmia.rag.hybrid import (
    bm25_scores,
    clear_embedding_cache,
    cosine_scores,
    reciprocal_rank_fusion,
    search_news_hybrid,
)
from mmia.schemas import NewsArticle
from mmia.tools.guardrails import GuardrailViolation, ToolGuardrails


class _FakeEmbedder:
    name = "fake"
    model = "fake-embed-v1"
    embedding_id = "fake:test:v1"

    def __init__(self, vectors_by_substring: dict[str, list[float]]):
        self.vectors_by_substring = vectors_by_substring
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out: list[list[float]] = []
        for text in texts:
            low = text.lower()
            vec = [0.0, 1.0, 0.0]
            for needle, target in self.vectors_by_substring.items():
                if needle.lower() in low:
                    vec = list(target)
                    break
            out.append(vec)
        return out


class _FailingEmbedder:
    name = "broken"
    model = "broken"
    embedding_id = "broken:test:v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("llama-server unreachable")


def _sample_articles() -> list[NewsArticle]:
    return [
        NewsArticle(
            doc_id="DOC-LEX",
            published_at=datetime(2023, 10, 27, 7, 0, tzinfo=timezone.utc),
            source="Wire",
            issuer_tickers=["SAN.PA"],
            sector="Healthcare",
            event_type="guidance",
            headline="Sanofi trims margin target",
            body="Exact keyword overlap for margin target revision.",
            reliability_tag="confirmed",
        ),
        NewsArticle(
            doc_id="DOC-SEM",
            published_at=datetime(2023, 10, 27, 8, 0, tzinfo=timezone.utc),
            source="Wire",
            issuer_tickers=[],
            sector="Healthcare",
            event_type="sector",
            headline="Biotech lab investment weighs on profitability outlook",
            body="Drugmaker spending hike reduces near-term earnings expectations.",
            reliability_tag="confirmed",
        ),
        NewsArticle(
            doc_id="DOC-LATE",
            published_at=datetime(2023, 10, 28, 9, 0, tzinfo=timezone.utc),
            source="Wire",
            issuer_tickers=["SAN.PA"],
            sector="Healthcare",
            event_type="analyst_note",
            headline="Post-close downgrade leak",
            body="FUTURE ARTICLE published after cutoff.",
            reliability_tag="synthetic_test",
        ),
    ]


def test_bm25_cosine_and_rrf():
    articles = _sample_articles()[:2]
    b = bm25_scores("Sanofi margin", articles)
    assert b["DOC-LEX"] > b["DOC-SEM"]

    c = cosine_scores([1.0, 0.0], [[0.9, 0.1], [0.0, 1.0]], ["DOC-SEM", "DOC-LEX"])
    assert c["DOC-SEM"] > c["DOC-LEX"]

    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_scores([1.0, 0.0], [[1.0, 0.0, 0.0]], ["DOC-SEM"])

    fused = reciprocal_rank_fusion([(["A", "B", "C"], 1.0), (["B", "A", "D"], 1.0)], rrf_k=60)
    assert fused["A"] == pytest.approx(fused["B"])
    assert fused["A"] > fused["C"]
    assert fused["C"] == pytest.approx(fused["D"])


def test_hybrid_search_fuses_semantic_and_enforces_temporal_cutoff(tmp_path: Path):
    clear_embedding_cache()
    articles = _sample_articles()
    emb = _FakeEmbedder(
        {
            "biotech lab investment": [1.0, 0.0, 0.0],
            "earnings pressure": [1.0, 0.0, 0.0],
            "sanofi trims margin": [0.2, 0.9, 0.0],
            "future article": [1.0, 0.0, 0.0],
        }
    )
    cutoff = datetime(2023, 10, 27, 17, 35, tzinfo=timezone.utc)
    res = search_news_hybrid(
        articles,
        query="margin earnings pressure",
        cutoff=cutoff,
        top_k=5,
        embedding_provider=emb,
        mode="hybrid",
        cache_dir=tmp_path / "cache",
    )
    assert res.retrieval_mode == "hybrid"
    assert res.embedding_backend == "fake:test:v1"
    ids = [r["doc_id"] for r in res.results]
    assert "DOC-LATE" not in ids
    assert "DOC-SEM" in ids
    assert "DOC-LEX" in ids
    # Temporal guard: post-cutoff doc text must NEVER be sent to the embedding backend.
    all_embedded = " ".join(text for batch in emb.calls for text in batch)
    assert "FUTURE ARTICLE" not in all_embedded

    # Second call reuses cache — only query (1 text) is embedded again.
    emb.calls.clear()
    search_news_hybrid(
        articles,
        query="margin earnings pressure",
        cutoff=cutoff,
        top_k=5,
        embedding_provider=emb,
        mode="hybrid",
        cache_dir=tmp_path / "cache",
    )
    assert emb.calls == [["margin earnings pressure"]]


def test_hybrid_search_falls_back_to_bm25_on_embedding_error():
    clear_embedding_cache()
    res = search_news_hybrid(
        _sample_articles(),
        query="Sanofi margin",
        cutoff=datetime(2023, 10, 27, 17, 35, tzinfo=timezone.utc),
        ticker="SAN.PA",
        embedding_provider=_FailingEmbedder(),
        mode="auto",
    )
    assert res.retrieval_mode == "bm25_fallback"
    assert "ConnectionError" in res.fallback_reason
    assert res.results[0]["doc_id"] == "DOC-LEX"


def test_hybrid_search_disk_cache_persists_across_memory_clear(tmp_path: Path):
    clear_embedding_cache()
    cache_dir = tmp_path / "emb_cache"
    articles = _sample_articles()[:2]
    emb = _FakeEmbedder({"sanofi": [0.9, 0.1, 0.0], "biotech": [0.1, 0.9, 0.0]})
    cutoff = datetime(2023, 10, 27, 17, 35, tzinfo=timezone.utc)

    search_news_hybrid(articles, "sanofi", cutoff, embedding_provider=emb, cache_dir=cache_dir)
    assert len(emb.calls[0]) == 2  # initial doc embeddings

    clear_embedding_cache()
    emb.calls.clear()
    search_news_hybrid(articles, "sanofi", cutoff, embedding_provider=emb, cache_dir=cache_dir)
    assert emb.calls == [["sanofi"]]  # docs served from disk cache


def test_mcp_search_news_snapshot_hybrid_and_mode_guardrails(tmp_path: Path, monkeypatch):
    clear_embedding_cache()
    snap = generate_synthetic_snapshot(tmp_path / "snap")
    monkeypatch.setenv("MMIA_SNAPSHOT_DIR", str(snap))
    monkeypatch.setenv("MMIA_EMBED_CACHE_DIR", str(tmp_path / "cache"))

    emb = _FakeEmbedder({"sanofi lowers 2024": [1.0, 0.0, 0.0], "immunology pipeline": [1.0, 0.0, 0.0]})
    monkeypatch.setattr(mcp_server, "get_embedding_provider", lambda settings: emb)

    res = mcp_server.search_news_snapshot(
        query="immunology pipeline margin",
        cutoff_ts="2023-10-27T17:35:00+00:00",
        ticker="SAN.PA",
        sector="Healthcare",
        top_k=5,
        mode="hybrid",
    )
    assert res["retrieval_mode"] == "hybrid"
    assert res["results"][0]["doc_id"] == "NEWS-2023-10-27-SAN-01"
    assert all(r["doc_id"] != "NEWS-2023-10-28-SAN-LATE" for r in res["results"])

    # Guardrails accept valid mode and reject unknown mode
    g = ToolGuardrails(max_calls=5)
    g.validate(
        "search_news_snapshot",
        {"query": "sanofi", "cutoff_ts": "2023-10-27T17:35:00+00:00", "mode": "hybrid"},
        calls_used=0,
    )
    with pytest.raises(GuardrailViolation, match="mode"):
        g.validate(
            "search_news_snapshot",
            {"query": "sanofi", "cutoff_ts": "2023-10-27T17:35:00+00:00", "mode": "invalid"},
            calls_used=0,
        )


def test_build_mcp_env_uses_settings_without_leaking_secrets(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("UNRELATED_SECRET", "top-secret-value")
    snap = tmp_path / "snap"
    db = tmp_path / "portfolio.db"

    # DeepSeek chat + llama-server embeddings: OPENAI_API_KEY must NOT be passed through.
    s_llama = Settings(
        llm_provider="openai",
        openai_api_key="sk-deepseek-chat-only",
        openai_embed_model="",
        embed_provider="auto",
        llama_server_url="http://llama-server:8080",
        llama_server_embed_model="nomic-embed-text",
        langchain_api_key="ls-secret",
    )
    env_llama = build_mcp_env(snap, db, s_llama)
    assert env_llama["EMBED_PROVIDER"] == "auto"
    assert env_llama["LLAMA_SERVER_URL"] == "http://llama-server:8080"
    assert env_llama["LLAMA_SERVER_EMBED_MODEL"] == "nomic-embed-text"
    assert env_llama["OPENAI_API_KEY"] == ""
    assert "LANGCHAIN_API_KEY" not in env_llama
    assert "UNRELATED_SECRET" not in env_llama

    # Explicit OpenAI embeddings: OPENAI_API_KEY IS forwarded.
    s_openai = Settings(
        embed_provider="openai",
        openai_api_key="sk-embed-key",
        openai_embed_model="text-embedding-3-small",
    )
    env_openai = build_mcp_env(snap, db, s_openai)
    assert env_openai["OPENAI_API_KEY"] == "sk-embed-key"
    assert env_openai["OPENAI_EMBED_MODEL"] == "text-embedding-3-small"
