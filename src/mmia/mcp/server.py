"""Read-only MCP server exposing market, portfolio, detection, and news tools over stdio.

Follows the TD5 (lab07) MCPServer pattern so the LangGraph harness enforces an explicit
tool boundary with inspectable inputs and outputs.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import os
from pathlib import Path
import re

from mcp.server import MCPServer
import pandas as pd

from ..config import Settings
from ..data.portfolio_db import get_positions
from ..data.snapshot import load_corporate_actions, load_news, load_prices
from ..detection.data_quality import check_data_quality as dq_check
from ..detection.quantitative import (
    compute_anomaly_metrics as quant_metrics,
    decompose_factor_move as quant_decompose,
)
from ..providers.embeddings import get_embedding_provider
from ..rag.hybrid import search_news_hybrid

server = MCPServer("Market Movement Investigation Tools")

_TICKER_RE = re.compile(r"^[A-Z0-9^._-]{1,20}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_ALLOWED_MODES = frozenset({"auto", "hybrid", "bm25", "dense"})


def _snapshot_dir() -> Path:
    return Path(os.getenv("MMIA_SNAPSHOT_DIR", "data/snapshots/v1")).resolve()


def _portfolio_db() -> Path:
    return Path(os.getenv("MMIA_PORTFOLIO_DB", "data/portfolio.db")).resolve()


def _embed_cache_dir(settings: Settings, snap_dir: Path) -> Path | None:
    override = os.getenv("MMIA_EMBED_CACHE_DIR", "").strip()
    if override:
        return Path(override).resolve()
    if snap_dir == settings.resolved_snapshot_dir():
        return Path(".cache/mmia_embeddings").resolve()
    return None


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


@server.tool()
def search_news_snapshot(
    query: str,
    cutoff_ts: str,
    ticker: str = "",
    sector: str = "",
    top_k: int = 5,
    mode: str = "auto",
) -> dict:
    """Search timestamped news with strict published_at <= cutoff_ts and hybrid BM25+dense RRF."""
    if not query.strip() or len(query) > 300:
        raise ValueError("query must contain 1-300 characters")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    normalized_mode = mode.strip().lower()
    if normalized_mode not in _ALLOWED_MODES:
        raise ValueError(f"mode must be one of {sorted(_ALLOWED_MODES)}")

    cutoff = _parse_cutoff(cutoff_ts)
    snap_dir = _snapshot_dir()
    articles = load_news(snap_dir)
    settings = Settings()

    emb_provider = None
    init_error = ""
    if normalized_mode in ("auto", "hybrid", "dense"):
        try:
            emb_provider = get_embedding_provider(settings)
        except Exception as exc:
            init_error = f"{type(exc).__name__}: {exc}"

    response = search_news_hybrid(
        articles,
        query=query,
        cutoff=cutoff,
        ticker=ticker,
        sector=sector,
        top_k=top_k,
        embedding_provider=emb_provider,
        mode=normalized_mode,  # type: ignore[arg-type]
        cache_dir=_embed_cache_dir(settings, snap_dir),
    )
    if init_error and not response.fallback_reason:
        response.fallback_reason = init_error
        if response.retrieval_mode == "bm25_only":
            response.retrieval_mode = "bm25_fallback"
    return response.to_dict()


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
