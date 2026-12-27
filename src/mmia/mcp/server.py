"""Read-only MCP server exposing market, portfolio, detection, and news tools over stdio.

Follows the TD5 (lab07) MCPServer pattern so the LangGraph harness enforces an explicit
tool boundary with inspectable inputs and outputs.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import logging
import math
import os
from pathlib import Path
import re

from mcp.server import MCPServer
import pandas as pd

from ..config import get_settings
from ..providers.embeddings import get_embedding_provider
from ..schemas import NewsArticle, NewsEvidence
from ..skills.dense_retrieval import dense_retrieve
from ..skills.rrf import reciprocal_rank_fusion
from ..data.portfolio_db import get_positions
from ..data.snapshot import load_corporate_actions, load_news, load_prices
from ..detection.data_quality import check_data_quality as dq_check
from ..detection.quantitative import (
    compute_anomaly_metrics as quant_metrics,
    decompose_factor_move as quant_decompose,
)

logger = logging.getLogger(__name__)
server = MCPServer("Market Movement Investigation Tools")

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "the", "to", "was", "with", "after", "amid", "into",
}
_TICKER_RE = re.compile(r"^[A-Z0-9^._-]{1,20}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def _snapshot_dir() -> Path:
    return Path(os.getenv("MMIA_SNAPSHOT_DIR", "data/snapshots/v1")).resolve()


def _portfolio_db() -> Path:
    return Path(os.getenv("MMIA_PORTFOLIO_DB", "data/portfolio.db")).resolve()


def _tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) > 1 and tok not in STOP_WORDS
    ]


def _parse_cutoff(cutoff_ts: str) -> datetime:
    dt = datetime.fromisoformat(cutoff_ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _weight_for(ticker: str, as_of_date: str) -> float:
    for pos in get_positions(_portfolio_db(), as_of_date):
        if pos.ticker == ticker:
            return pos.weight
    return 0.0


@server.tool()
def get_portfolio_positions(as_of_date: str = "") -> dict:
    """Return fictional equity portfolio positions from the SQLite database."""
    positions = get_positions(_portfolio_db(), as_of_date or None)
    return {"positions": [p.model_dump(mode="json") for p in positions]}


@server.tool()
def get_price_series(ticker: str, start_date: str, end_date: str) -> dict:
    """Return daily OHLCV/adjusted close rows for one ticker from the frozen snapshot."""
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker: {ticker}")
    prices = load_prices(_snapshot_dir())
    if ticker not in prices:
        raise KeyError(f"Ticker not found in snapshot: {ticker}")
    df = prices[ticker]
    sliced = df.loc[pd.Timestamp(start_date) : pd.Timestamp(end_date)]
    rows = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "close": round(float(r["close"]), 4),
            "adj": round(float(r["adj"]), 4),
            "volume": round(float(r["volume"]), 1),
        }
        for idx, r in sliced.iterrows()
    ]
    return {"ticker": ticker, "count": len(rows), "rows": rows}


@server.tool()
def compute_anomaly_metrics(ticker: str, as_of_date: str) -> dict:
    """Compute quantitative anomaly metrics independently of any LLM."""
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker: {ticker}")
    prices = load_prices(_snapshot_dir())
    if ticker not in prices:
        raise KeyError(f"Ticker not found in snapshot: {ticker}")
    weight = _weight_for(ticker, as_of_date)
    metrics = quant_metrics(ticker, as_of_date, prices, portfolio_weight=weight)
    return metrics.model_dump(mode="json")


@server.tool()
def check_data_quality(ticker: str, as_of_date: str) -> dict:
    """Run deterministic data-quality rules (calendar, stale price, scale error, actions)."""
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker: {ticker}")
    snap = _snapshot_dir()
    prices = load_prices(snap)
    if ticker not in prices:
        raise KeyError(f"Ticker not found in snapshot: {ticker}")
    corp_actions = load_corporate_actions(snap)
    report = dq_check(ticker, as_of_date, prices[ticker], corp_actions)
    return report.model_dump(mode="json")


@server.tool()
def decompose_factor_move(ticker: str, as_of_date: str) -> dict:
    """Decompose a stock's move into market, sector (orthogonal peer basket), and residual."""
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker: {ticker}")
    prices = load_prices(_snapshot_dir())
    if ticker not in prices:
        raise KeyError(f"Ticker not found in snapshot: {ticker}")
    weight = _weight_for(ticker, as_of_date)
    decomp = quant_decompose(ticker, as_of_date, prices, portfolio_weight=weight)
    return decomp.model_dump(mode="json")


@server.tool()
def get_corporate_actions(ticker: str, as_of_date: str, window_days: int = 5) -> dict:
    """Return corporate actions near as_of_date for the requested ticker."""
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker: {ticker}")
    if not 0 <= window_days <= 30:
        raise ValueError("window_days must be between 0 and 30")
    target = date.fromisoformat(as_of_date)
    actions = [
        ca.model_dump(mode="json")
        for ca in load_corporate_actions(_snapshot_dir())
        if ca.ticker == ticker and abs((ca.ex_date - target).days) <= window_days
    ]
    return {"ticker": ticker, "as_of_date": as_of_date, "actions": actions}


def _lexical_rank(
    query: str, articles: list[NewsArticle], ticker: str, sector: str
) -> list[NewsEvidence]:
    q_terms = set(_tokens(query))

    # Simple BM25-inspired lexical scoring with ticker/sector boosting
    doc_freq: Counter[str] = Counter()
    doc_tokens: dict[str, list[str]] = {}
    for art in articles:
        toks = _tokens(f"{art.headline} {art.body} {art.sector} {' '.join(art.issuer_tickers)}")
        doc_tokens[art.doc_id] = toks
        for term in set(toks):
            doc_freq[term] += 1

    n_docs = max(len(articles), 1)
    ranked: list[dict] = []
    for art in articles:
        # Respect soft relevance matching: ticker match, sector match, or query overlap
        ticker_hit = bool(ticker and ticker in art.issuer_tickers)
        sector_hit = bool(sector and art.sector.lower() == sector.lower())
        toks = doc_tokens[art.doc_id]
        counts = Counter(toks)
        lex_score = 0.0
        for term in q_terms:
            tf = counts[term]
            if tf > 0:
                idf = math.log(1.0 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                lex_score += idf * (tf / (tf + 1.2))
        total_score = lex_score + (2.0 if ticker_hit else 0.0) + (0.8 if sector_hit else 0.0)
        if ticker_hit or sector_hit or lex_score > 0.0:
            ranked.append(
                {
                    "doc_id": art.doc_id,
                    "published_at": art.published_at.isoformat(),
                    "source": art.source,
                    "headline": art.headline,
                    "snippet": art.body[:400],
                    "score": round(total_score, 4),
                    "issuer_tickers": art.issuer_tickers,
                    "sector": art.sector,
                    "event_type": art.event_type,
                    "reliability_tag": art.reliability_tag,
                }
            )

    ranked.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return [NewsEvidence.model_validate(row) for row in ranked]


def hybrid_rank(
    query: str,
    articles: list[NewsArticle],
    cutoff: datetime,
    ticker: str,
    sector: str,
    top_k: int,
) -> list[NewsEvidence]:
    """Fuse both rankings over the same time-eligible news snapshot."""
    eligible = [article for article in articles if article.published_at <= cutoff]
    if not eligible:
        return []
    lexical = _lexical_rank(query, eligible, ticker, sector)
    # Only the optional embedding backend may degrade to lexical search.
    # Snapshot, lexical ranking and fusion errors must remain visible.
    try:
        provider = get_embedding_provider(get_settings())
        if provider is None:
            return lexical[:top_k]

        # Keep both rankings complete until fusion.
        dense = dense_retrieve(query, eligible, cutoff, provider, top_k=len(eligible))
    except Exception as exc:
        # SDK exceptions can include credentials or request text.
        logger.warning("Embedding failure (%s): lexical fallback", type(exc).__name__)
        return lexical[:top_k]

    return reciprocal_rank_fusion(lexical, dense, top_k=top_k)


@server.tool()
def search_news_snapshot(
    query: str,
    cutoff_ts: str,
    ticker: str = "",
    sector: str = "",
    top_k: int = 5,
) -> dict:
    """Search timestamped news snapshot with strict published_at <= cutoff_ts filtering."""
    if not query.strip() or len(query) > 300:
        raise ValueError("query must contain 1-300 characters")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    cutoff = _parse_cutoff(cutoff_ts)
    ranked = hybrid_rank(query, load_news(_snapshot_dir()), cutoff, ticker, sector, top_k)
    return {
        "cutoff_ts": cutoff.isoformat(),
        "results": [hit.model_dump(mode="json") for hit in ranked],
    }


@server.tool()
def get_news_article(doc_id: str, cutoff_ts: str) -> dict:
    """Read one news article if and only if published_at <= cutoff_ts."""
    if not _DOC_ID_RE.fullmatch(doc_id):
        raise ValueError("invalid doc_id")
    cutoff = _parse_cutoff(cutoff_ts)
    for art in load_news(_snapshot_dir()):
        if art.doc_id == doc_id:
            if art.published_at > cutoff:
                raise PermissionError(
                    f"Temporal guard blocked {doc_id}: published after cutoff {cutoff.isoformat()}"
                )
            return art.model_dump(mode="json")
    raise FileNotFoundError(f"News article not found: {doc_id}")


if __name__ == "__main__":
    server.run(transport="stdio")
