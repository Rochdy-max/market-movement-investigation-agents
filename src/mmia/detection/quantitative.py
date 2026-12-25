"""Quantitative anomaly detection (0 LLM), adapted and extended from P18 notebook.

Key extension over P18: adds a leave-one-out sector peer basket so we compute both
the single-factor market residual (z_market_residual) and a bifactor market+sector
residual (z_bifactor_residual) for distinguishing market, sector, and issuer moves.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from ..data.euronext_calendar import trading_days
from ..data.universe import MARKET_INDEX, SECTOR_BY_TICKER, peers_for
from ..schemas import AnomalyMetrics, FactorDecomposition

# Thresholds aligned with P18 notebook
FIXED_RETURN_THRESHOLD = 0.05
Z_VOL_THRESHOLD = 3.0
HAMPEL_K = 5
HAMPEL_THRESHOLD = 3.5
MM_WINDOW = 250
MM_MIN_PERIODS = 60
MM_THRESHOLD = 4.0
VOL_WINDOW = 20


def clean_calendar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DatetimeIndex]:
    """Remove unexpected non-trading rows and identify missing Euronext sessions (P18)."""
    if df.empty:
        empty = pd.DatetimeIndex([])
        return df.copy(), empty, empty
    expected = trading_days(df.index.min(), df.index.max())
    present = df.index[df["close"].notna()]
    unexpected = present.difference(expected)
    missing = expected.difference(present)
    return df.loc[present.difference(unexpected)].copy(), missing, unexpected


def stale_price_rule(df: pd.DataFrame) -> pd.Series:
    """Rule: identical close to previous day AND zero volume (P18)."""
    return (df["close"].diff() == 0) & (df["volume"] == 0)


def robust_scale(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """1.4826 * rolling MAD (robust standard deviation, P18)."""
    med = series.rolling(window, min_periods=min_periods).median()
    return 1.4826 * (series - med).abs().rolling(window, min_periods=min_periods).median()


def hampel_scores(series: pd.Series, k: int = HAMPEL_K) -> pd.Series:
    """Centered Hampel filter score (P18)."""
    vals = series.to_numpy(float)
    if len(vals) < 2 * k + 1:
        return pd.Series(0.0, index=series.index)
    windows = sliding_window_view(np.pad(vals, k, constant_values=np.nan), 2 * k + 1)
    med = np.nanmedian(windows, axis=1)
    mad = np.nanmedian(np.abs(windows - med[:, None]), axis=1)
    scale = 1.4826 * mad
    median_scale = np.nanmedian(scale)
    floor = 0.3 * median_scale if np.isfinite(median_scale) and median_scale > 0 else 1e-4
    scale = np.maximum(scale, floor)
    return pd.Series(np.abs(vals - med) / scale, index=series.index)


def compute_sector_peer_return(
    ticker: str,
    prices: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
) -> pd.Series:
    """Equal-weighted leave-one-out log return of sector peers."""
    peers = [p for p in peers_for(ticker) if p in prices]
    if not peers:
        return pd.Series(0.0, index=index)
    peer_cols = []
    for p in peers:
        cleaned, _, _ = clean_calendar(prices[p])
        s = cleaned["adj"].reindex(index).ffill()
        peer_cols.append(np.log(s).diff())
    mat = pd.concat(peer_cols, axis=1)
    return mat.mean(axis=1, skipna=True).fillna(0.0)


def compute_feature_frame(
    ticker: str,
    prices: dict[str, pd.DataFrame],
    market_ticker: str = MARKET_INDEX,
) -> pd.DataFrame:
    """Compute all past-only quantitative features for one ticker."""
    stock_df, _, _ = clean_calendar(prices[ticker])
    mkt_df, _, _ = clean_calendar(prices[market_ticker])

    r = np.log(stock_df["adj"]).diff()
    r_simple = stock_df["adj"].pct_change()
    mkt_adj = mkt_df["adj"].reindex(stock_df.index).ffill()
    rm = np.log(mkt_adj).diff()
    r_sec_peer = compute_sector_peer_return(ticker, prices, stock_df.index)
    r_sec_orth = r_sec_peer - rm  # excess sector move vs broad market

    sig = robust_scale(r, VOL_WINDOW, 10).shift(1).clip(lower=1e-4)
    sig_m = robust_scale(rm, VOL_WINDOW, 10).shift(1).clip(lower=1e-4)

    # Past-only winsorization & rolling market model (P18)
    cr = 6.0 * robust_scale(r, MM_WINDOW, MM_MIN_PERIODS).shift(1)
    cm = 6.0 * robust_scale(rm, MM_WINDOW, MM_MIN_PERIODS).shift(1)
    rw = r.clip(-cr, cr)
    mw = rm.clip(-cm, cm)
    fen = {"window": MM_WINDOW, "min_periods": MM_MIN_PERIODS}
    var_m = mw.rolling(**fen).var()
    beta_m = (rw.rolling(**fen).cov(mw) / var_m.replace(0.0, np.nan)).clip(-5.0, 5.0)
    alpha_m = rw.rolling(**fen).mean() - beta_m * mw.rolling(**fen).mean()
    beta_m_s = beta_m.shift(1)
    alpha_m_s = alpha_m.shift(1)
    resid_m = r - alpha_m_s - beta_m_s * rm
    s_resid_m = robust_scale(resid_m, MM_WINDOW, MM_MIN_PERIODS).shift(1).clip(lower=1e-4)

    # Rolling orthogonal sector beta on excess sector return (r_sec_peer - rm)
    cs = 6.0 * robust_scale(r_sec_orth, MM_WINDOW, MM_MIN_PERIODS).shift(1)
    sw = r_sec_orth.clip(-cs, cs)
    var_s = sw.rolling(**fen).var()
    beta_s = (resid_m.clip(-cr, cr).rolling(**fen).cov(sw) / var_s.replace(0.0, np.nan)).clip(-3.0, 3.0)
    beta_s_s = beta_s.shift(1)
    resid_bi = resid_m - beta_s_s.fillna(0.0) * r_sec_orth
    s_resid_bi = robust_scale(resid_bi, MM_WINDOW, MM_MIN_PERIODS).shift(1).clip(lower=1e-4)

    z_vol = r / sig
    vmed = stock_df["volume"].rolling(VOL_WINDOW, min_periods=5).median().shift(1)
    vol_ratio = np.log((stock_df["volume"] + 1.0) / (vmed + 1.0)).clip(-10.0, 5.0)

    return pd.DataFrame(
        {
            "r": r,
            "r_simple": r_simple,
            "rm": rm,
            "r_sec_peer": r_sec_peer,
            "r_sec_orth": r_sec_orth,
            "z_vol": z_vol,
            "z_market_index": rm / sig_m,
            "beta_m": beta_m_s,
            "beta_s": beta_s_s,
            "alpha_m": alpha_m_s,
            "resid_m": resid_m,
            "z_mkt": resid_m / s_resid_m,
            "resid_bi": resid_bi,
            "z_bi": resid_bi / s_resid_bi,
            "hampel": hampel_scores(r),
            "retour": (-z_vol * z_vol.shift(1)).clip(lower=0.0),
            "volume_ratio": vol_ratio,
            "zero_volume": (stock_df["volume"] == 0.0),
            "unchanged_close": (stock_df["close"].diff() == 0.0),
            "stale_rule": stale_price_rule(stock_df),
        },
        index=stock_df.index,
    )


def _safe_float(val: object, default: float = 0.0) -> float:
    f = float(val) if val is not None else default
    return f if np.isfinite(f) else default


def _opt_float(val: object) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, 4) if np.isfinite(f) else None


def compute_anomaly_metrics(
    ticker: str,
    as_of_date: str | date,
    prices: dict[str, pd.DataFrame],
    portfolio_weight: float = 0.0,
) -> AnomalyMetrics:
    """Compute quantitative metrics and anomaly flags for one ticker on one date."""
    target = pd.Timestamp(as_of_date)
    feats = compute_feature_frame(ticker, prices)
    if target not in feats.index:
        # Handle missing trading day explicitly as anomaly trigger
        return AnomalyMetrics(
            ticker=ticker,
            as_of_date=target.date(),
            sector=SECTOR_BY_TICKER.get(ticker, "Unknown"),
            portfolio_weight=round(portfolio_weight, 4),
            simple_return=0.0,
            log_return=0.0,
            market_return=0.0,
            sector_return=0.0,
            contribution_bps=0.0,
            z_vol=0.0,
            z_market_index=0.0,
            z_market_residual=0.0,
            z_bifactor_residual=0.0,
            hampel_score=0.0,
            bounce_back=0.0,
            volume_ratio=0.0,
            triggered_by=["missing_trading_day"],
            is_anomaly=True,
        )

    row = feats.loc[target]
    r_simple = _safe_float(row["r_simple"])
    z_vol = _safe_float(row["z_vol"])
    z_mkt = _safe_float(row["z_mkt"])
    z_bi = _safe_float(row["z_bi"])
    hampel = _safe_float(row["hampel"])
    stale = bool(row["stale_rule"])

    triggers: list[str] = []
    if stale:
        triggers.append("stale_price_rule")
    if abs(r_simple) > FIXED_RETURN_THRESHOLD:
        triggers.append("fixed_5pct")
    if abs(z_vol) > Z_VOL_THRESHOLD:
        triggers.append("z_vol")
    if hampel > HAMPEL_THRESHOLD:
        triggers.append("hampel")
    if abs(z_mkt) > MM_THRESHOLD:
        triggers.append("market_residual")
    if abs(z_bi) > MM_THRESHOLD:
        triggers.append("bifactor_residual")

    return AnomalyMetrics(
        ticker=ticker,
        as_of_date=target.date(),
        sector=SECTOR_BY_TICKER.get(ticker, "Unknown"),
        portfolio_weight=round(portfolio_weight, 4),
        simple_return=round(r_simple, 6),
        log_return=round(_safe_float(row["r"]), 6),
        market_return=round(_safe_float(row["rm"]), 6),
        sector_return=round(_safe_float(row["r_sec_peer"]), 6),
        contribution_bps=round(portfolio_weight * r_simple * 10_000.0, 2),
        z_vol=round(z_vol, 3),
        z_market_index=round(_safe_float(row["z_market_index"]), 3),
        z_market_residual=round(z_mkt, 3),
        z_bifactor_residual=round(z_bi, 3),
        beta_market=_opt_float(row["beta_m"]),
        beta_sector=_opt_float(row["beta_s"]),
        alpha=_opt_float(row["alpha_m"]),
        hampel_score=round(hampel, 3),
        bounce_back=round(_safe_float(row["retour"]), 3),
        volume_ratio=round(_safe_float(row["volume_ratio"]), 3),
        zero_volume=bool(row["zero_volume"]),
        unchanged_close=bool(row["unchanged_close"]),
        stale_price_rule=stale,
        triggered_by=triggers,
        is_anomaly=bool(triggers),
    )


def decompose_factor_move(
    ticker: str,
    as_of_date: str | date,
    prices: dict[str, pd.DataFrame],
    portfolio_weight: float = 0.0,
) -> FactorDecomposition:
    """Decompose total move into market, sector (orthogonal), and idiosyncratic residual."""
    target = pd.Timestamp(as_of_date)
    feats = compute_feature_frame(ticker, prices)
    if target not in feats.index:
        return FactorDecomposition(
            ticker=ticker,
            as_of_date=target.date(),
            total_return=0.0,
            market_component=0.0,
            sector_component=0.0,
            idiosyncratic_residual=0.0,
            market_return=0.0,
            sector_peer_return=0.0,
            dominant_driver="unknown",
            contribution_bps=0.0,
        )

    row = feats.loc[target]
    r = _safe_float(row["r"])
    rm = _safe_float(row["rm"])
    r_sec_peer = _safe_float(row["r_sec_peer"])
    r_sec_orth = _safe_float(row["r_sec_orth"])
    beta_m = _safe_float(row["beta_m"], 1.0)
    beta_s = _safe_float(row["beta_s"], 0.0)
    alpha = _safe_float(row["alpha_m"], 0.0)

    mkt_comp = alpha + beta_m * rm
    sec_comp = beta_s * r_sec_orth
    idio = r - mkt_comp - sec_comp

    peer_returns: dict[str, float] = {}
    for p in peers_for(ticker):
        if p in prices:
            p_clean, _, _ = clean_calendar(prices[p])
            p_ret = p_clean["adj"].pct_change()
            if target in p_ret.index and np.isfinite(p_ret.loc[target]):
                peer_returns[p] = round(float(p_ret.loc[target]), 6)

    parts = {
        "market": abs(mkt_comp),
        "sector": abs(sec_comp),
        "idiosyncratic": abs(idio),
    }
    total_abs = sum(parts.values())
    if total_abs < 1e-6:
        dominant = "mixed"
    else:
        top_key, top_val = max(parts.items(), key=lambda kv: kv[1])
        dominant = top_key if (top_val / total_abs) >= 0.55 else "mixed"

    r_simple = _safe_float(row["r_simple"])
    return FactorDecomposition(
        ticker=ticker,
        as_of_date=target.date(),
        total_return=round(r, 6),
        market_component=round(mkt_comp, 6),
        sector_component=round(sec_comp, 6),
        idiosyncratic_residual=round(idio, 6),
        market_return=round(rm, 6),
        sector_peer_return=round(r_sec_peer, 6),
        peer_returns=peer_returns,
        dominant_driver=dominant,
        contribution_bps=round(portfolio_weight * r_simple * 10_000.0, 2),
    )


def detect_anomalies(
    as_of_date: str | date,
    prices: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> list[AnomalyMetrics]:
    """Run quantitative anomaly detection across the entire portfolio (0 LLM)."""
    results: list[AnomalyMetrics] = []
    for ticker, w in weights.items():
        if ticker in prices:
            results.append(compute_anomaly_metrics(ticker, as_of_date, prices, portfolio_weight=w))
    return results
