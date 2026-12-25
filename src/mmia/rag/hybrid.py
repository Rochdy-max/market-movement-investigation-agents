"""Temporal-safe hybrid news retriever (BM25 + dense embeddings + RRF).

Follows the TD4 hybrid RAG pattern while enforcing the project's strict temporal
filter *before* building BM25 statistics or scoring dense vectors, so no article
published after `cutoff_ts` can ever influence ranking or IDF.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from ..providers.embeddings import EmbeddingProvider
from ..schemas import NewsArticle

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "of", "on", "or", "the", "to", "was", "with", "after", "amid", "into",
    }
)

RetrievalMode = Literal["auto", "hybrid", "bm25", "dense"]

_CACHE_MEM: dict[tuple[str, str, str], list[float]] = {}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer matching the project's lexical pipeline."""
    return [
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) > 1 and tok not in STOP_WORDS
    ]


def article_to_text(art: NewsArticle) -> str:
    """Canonical text representation used for both BM25 and dense embeddings."""
    tickers = " ".join(art.issuer_tickers)
    parts = [art.headline, art.body]
    if art.sector:
        parts.append(f"Sector: {art.sector}")
    if tickers:
        parts.append(f"Tickers: {tickers}")
    return "\n".join(parts)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _cache_file_for(cache_dir: Path, embedding_id: str) -> Path:
    safe_id = hashlib.sha256(embedding_id.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"emb_{safe_id}.json"


def _load_disk_cache(path: Path) -> dict[str, list[float]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(k): [float(x) for x in v]
                for k, v in raw.items()
                if isinstance(v, list)
            }
    except Exception:
        return {}
    return {}


def _save_disk_cache(path: Path, data: dict[str, list[float]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        # Cache writes are best-effort and must never break retrieval.
        pass


def get_article_embeddings(
    articles: list[NewsArticle],
    provider: EmbeddingProvider,
    *,
    cache_dir: Path | None = None,
) -> list[list[float]]:
    """Embed articles using in-memory + optional disk cache keyed by (embedding_id, doc_id, hash)."""
    if not articles:
        return []
    emb_id = provider.embedding_id
    disk_path = _cache_file_for(cache_dir, emb_id) if cache_dir else None
    disk_cache = _load_disk_cache(disk_path) if disk_path else {}
    disk_dirty = False

    vectors: dict[str, list[float]] = {}
    missing_articles: list[NewsArticle] = []
    missing_texts: list[str] = []
    missing_hashes: list[str] = []

    for art in articles:
        text = article_to_text(art)
        h = _content_hash(text)
        mem_key = (emb_id, art.doc_id, h)
        disk_key = f"{art.doc_id}:{h}"
        if mem_key in _CACHE_MEM:
            vectors[art.doc_id] = _CACHE_MEM[mem_key]
        elif disk_key in disk_cache:
            vec = disk_cache[disk_key]
            _CACHE_MEM[mem_key] = vec
            vectors[art.doc_id] = vec
        else:
            missing_articles.append(art)
            missing_texts.append(text)
            missing_hashes.append(h)

    if missing_texts:
        computed = provider.embed(missing_texts)
        if len(computed) != len(missing_articles):
            raise ValueError(
                f"Embedding count mismatch: expected {len(missing_articles)}, got {len(computed)}"
            )
        for art, h, vec in zip(missing_articles, missing_hashes, computed):
            clean_vec = [float(x) for x in vec]
            _CACHE_MEM[(emb_id, art.doc_id, h)] = clean_vec
            vectors[art.doc_id] = clean_vec
            if disk_path is not None:
                disk_cache[f"{art.doc_id}:{h}"] = clean_vec
                disk_dirty = True

    if disk_dirty and disk_path is not None:
        _save_disk_cache(disk_path, disk_cache)

    return [vectors[art.doc_id] for art in articles]


def bm25_scores(
    query: str,
    articles: list[NewsArticle],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """Standard Okapi BM25 scores computed strictly over the provided eligible articles."""
    if not articles:
        return {}
    q_terms = tokenize(query)
    if not q_terms:
        return {art.doc_id: 0.0 for art in articles}

    doc_tokens: dict[str, list[str]] = {}
    doc_freq: Counter[str] = Counter()
    total_len = 0
    for art in articles:
        toks = tokenize(article_to_text(art))
        doc_tokens[art.doc_id] = toks
        total_len += len(toks)
        for term in set(toks):
            doc_freq[term] += 1

    n_docs = len(articles)
    avgdl = max(total_len / n_docs, 1.0)
    unique_q = set(q_terms)

    scores: dict[str, float] = {}
    for art in articles:
        toks = doc_tokens[art.doc_id]
        dl = len(toks)
        counts = Counter(toks)
        score = 0.0
        for term in unique_q:
            tf = counts[term]
            if tf <= 0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (tf * (k1 + 1.0)) / denom
        scores[art.doc_id] = score
    return scores


def cosine_scores(
    query_vec: list[float],
    doc_vecs: list[list[float]],
    doc_ids: list[str],
) -> dict[str, float]:
    """Cosine similarity scores between query vector and document vectors."""
    if not doc_vecs or not query_vec:
        return {}
    q = np.asarray(query_vec, dtype=np.float64)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0 or not np.isfinite(q_norm):
        return {doc_id: 0.0 for doc_id in doc_ids}

    mat = np.asarray(doc_vecs, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != q.shape[0]:
        raise ValueError(
            f"Embedding dimension mismatch: query={q.shape[0]}, docs={mat.shape}"
        )
    norms = np.linalg.norm(mat, axis=1)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    sims = (mat @ q) / (safe_norms * q_norm)
    sims = np.where((norms > 0.0) & np.isfinite(sims), sims, 0.0)
    return {doc_id: float(sim) for doc_id, sim in zip(doc_ids, sims)}


def reciprocal_rank_fusion(
    rankings: list[tuple[list[str], float]],
    *,
    rrf_k: int = 60,
) -> dict[str, float]:
    """Combine ranked doc_id lists via weighted Reciprocal Rank Fusion (TD4 pattern).

    Args:
        rankings: list of (ordered_doc_ids, weight) pairs (best rank first).
        rrf_k: smoothing constant (default 60).
    """
    fused: dict[str, float] = {}
    for ordered_ids, weight in rankings:
        if weight <= 0.0:
            continue
        for rank, doc_id in enumerate(ordered_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (rrf_k + rank)
    return fused


@dataclass
class HybridSearchResponse:
    cutoff_ts: str
    results: list[dict[str, Any]]
    retrieval_mode: str
    embedding_backend: str | None = None
    fallback_reason: str = ""
    candidates_considered: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cutoff_ts": self.cutoff_ts,
            "retrieval_mode": self.retrieval_mode,
            "embedding_backend": self.embedding_backend,
            "candidates_considered": self.candidates_considered,
            "results": self.results,
        }
        if self.fallback_reason:
            payload["fallback_reason"] = self.fallback_reason
        if self.extra:
            payload.update(self.extra)
        return payload


def search_news_hybrid(
    articles: list[NewsArticle],
    query: str,
    cutoff: datetime,
    *,
    ticker: str = "",
    sector: str = "",
    top_k: int = 5,
    embedding_provider: EmbeddingProvider | None = None,
    mode: RetrievalMode = "auto",
    cache_dir: Path | None = None,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    ticker_boost: float = 0.015,
    sector_boost: float = 0.005,
) -> HybridSearchResponse:
    """Search timestamped news articles with strict temporal cutoff + BM25/Dense RRF fusion.

    Temporal safety: articles with `published_at > cutoff` are filtered out *before*
    tokenization, IDF calculation, embedding calls, or ranking.
    """
    # Strict pre-ranking temporal guard (prevents post-cutoff leakage in IDF and vectors).
    eligible = [a for a in articles if a.published_at <= cutoff]
    if not eligible:
        return HybridSearchResponse(
            cutoff_ts=cutoff.isoformat(),
            results=[],
            retrieval_mode="bm25_only" if embedding_provider is None else mode,
            embedding_backend=embedding_provider.embedding_id if embedding_provider else None,
            candidates_considered=0,
        )

    want_bm25 = mode in ("auto", "hybrid", "bm25")
    want_dense = mode in ("auto", "hybrid", "dense")

    bm25_map: dict[str, float] = {}
    if want_bm25:
        bm25_map = bm25_scores(query, eligible)

    dense_map: dict[str, float] = {}
    fallback_reason = ""
    used_dense = False
    emb_backend = embedding_provider.embedding_id if embedding_provider else None

    if want_dense and embedding_provider is not None:
        try:
            doc_vecs = get_article_embeddings(eligible, embedding_provider, cache_dir=cache_dir)
            q_vecs = embedding_provider.embed([query])
            if len(q_vecs) != 1:
                raise ValueError(f"Expected 1 query embedding, got {len(q_vecs)}")
            dense_map = cosine_scores(q_vecs[0], doc_vecs, [a.doc_id for a in eligible])
            used_dense = True
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            if mode == "dense":
                return HybridSearchResponse(
                    cutoff_ts=cutoff.isoformat(),
                    results=[],
                    retrieval_mode="dense_error",
                    embedding_backend=emb_backend,
                    fallback_reason=fallback_reason,
                    candidates_considered=len(eligible),
                )
            # Fall back cleanly to BM25 on dense failure.
            if not bm25_map:
                bm25_map = bm25_scores(query, eligible)
    elif mode == "dense" and embedding_provider is None:
        return HybridSearchResponse(
            cutoff_ts=cutoff.isoformat(),
            results=[],
            retrieval_mode="dense_unavailable",
            embedding_backend=None,
            fallback_reason="No embedding provider configured",
            candidates_considered=len(eligible),
        )
    elif mode == "hybrid" and embedding_provider is None:
        fallback_reason = "No embedding provider configured"

    if used_dense and want_bm25:
        active_mode = "hybrid"
    elif used_dense and not want_bm25:
        active_mode = "dense_only"
    elif fallback_reason:
        active_mode = "bm25_fallback"
    else:
        active_mode = "bm25_only"

    # Build ranked lists for RRF fusion (only include positive-scoring items in each ranker).
    bm25_ranked = [
        doc_id
        for doc_id, score in sorted(bm25_map.items(), key=lambda kv: (-kv[1], kv[0]))
        if score > 0.0
    ]
    dense_pool_limit = max(top_k * 3, 15)
    dense_ranked = [
        doc_id
        for doc_id, score in sorted(dense_map.items(), key=lambda kv: (-kv[1], kv[0]))
        if score > 0.0
    ][:dense_pool_limit]

    rankings: list[tuple[list[str], float]] = []
    if bm25_ranked and active_mode in ("hybrid", "bm25_only", "bm25_fallback"):
        rankings.append((bm25_ranked, bm25_weight))
    if dense_ranked and active_mode in ("hybrid", "dense_only"):
        rankings.append((dense_ranked, dense_weight))
    rrf_map = reciprocal_rank_fusion(rankings, rrf_k=rrf_k)

    bm25_hits = set(bm25_ranked)
    dense_hits = set(dense_ranked)

    ranked_rows: list[dict[str, Any]] = []
    for art in eligible:
        ticker_hit = bool(ticker and ticker in art.issuer_tickers)
        sector_hit = bool(sector and art.sector.lower() == sector.lower())
        in_bm25 = art.doc_id in bm25_hits
        in_dense = art.doc_id in dense_hits
        if not (ticker_hit or sector_hit or in_bm25 or in_dense):
            continue

        b_score = bm25_map.get(art.doc_id, 0.0)
        d_score = dense_map.get(art.doc_id) if used_dense else None
        r_score = rrf_map.get(art.doc_id, 0.0)

        if active_mode == "hybrid":
            final_score = r_score + (ticker_boost if ticker_hit else 0.0) + (sector_boost if sector_hit else 0.0)
        elif active_mode == "dense_only":
            final_score = (d_score or 0.0) + (0.2 if ticker_hit else 0.0) + (0.08 if sector_hit else 0.0)
        else:
            # Keep lexical scale intuitive and strongly prioritize exact ticker matches.
            final_score = b_score + (2.0 if ticker_hit else 0.0) + (0.8 if sector_hit else 0.0)

        ranked_rows.append(
            {
                "doc_id": art.doc_id,
                "published_at": art.published_at.isoformat(),
                "source": art.source,
                "headline": art.headline,
                "snippet": art.body[:400],
                "score": round(final_score, 4),
                "bm25_score": round(b_score, 4) if want_bm25 else None,
                "dense_score": round(d_score, 4) if d_score is not None else None,
                "rrf_score": round(r_score, 6) if active_mode == "hybrid" else None,
                "retrieval_mode": active_mode,
                "issuer_tickers": art.issuer_tickers,
                "sector": art.sector,
                "event_type": art.event_type,
                "reliability_tag": art.reliability_tag,
            }
        )

    ranked_rows.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return HybridSearchResponse(
        cutoff_ts=cutoff.isoformat(),
        results=ranked_rows[:top_k],
        retrieval_mode=active_mode,
        embedding_backend=emb_backend,
        fallback_reason=fallback_reason,
        candidates_considered=len(eligible),
    )


def clear_embedding_cache() -> None:
    """Clear in-memory embedding cache (useful in tests)."""
    _CACHE_MEM.clear()
