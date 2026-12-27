"""Run from the repo root after mmia init-data. No notebook or model needed."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from mmia.data.snapshot import load_prices
from mmia.data.universe import TICKERS
from mmia.detection.quantitative import compute_feature_frame


def compare(prices):
    frames = []
    for ticker in TICKERS:
        f = compute_feature_frame(ticker, prices)
        r = f.r
        past = r.shift().rolling(20, min_periods=10)
        # Reproduce the retrospective P18 score for comparison only.
        w = sliding_window_view(np.pad(r.to_numpy(), 5, constant_values=np.nan), 11)
        m = np.nanmedian(w, axis=1)
        scale = 1.4826 * np.nanmedian(abs(w - m[:, None]), axis=1)
        centered = abs(r - m) / np.maximum(scale, 0.3 * np.nanmedian(scale))
        flags = pd.DataFrame(
            {
                "fixed": f.r_simple.abs() > 0.05,
                "p18_z": ((r - past.mean()) / past.std().clip(lower=0.0001)).abs() > 3,
                "project_z": f.z_vol.abs() > 3,
                "p18_hampel": centered > 3.5,
                "past_hampel": f.hampel > 3.5,
                "market": f.z_mkt.abs() > 4,
                "market_sector": f.z_bi.abs() > 4,
                "stale": f.stale_rule,
            }
        )
        shared = flags[["fixed", "project_z", "market", "stale"]].any(axis=1)
        flags["without_sector"] = shared | flags.past_hampel
        flags["previous_project"] = shared | flags.p18_hampel | flags.market_sector
        flags["current_project"] = flags.without_sector | flags.market_sector
        frames.append(flags.loc["2022":"2024"])
    return pd.concat(frames, keys=TICKERS, names=["ticker", "date"])


if __name__ == "__main__":
    table = compare(load_prices(Path("data/snapshots/v1")))
    table.to_csv("docs/detection-flags.csv", encoding="utf-8")
    print(len(table), table.sum())
    print(pd.crosstab(table.previous_project, table.current_project))
    print(table.xs(pd.Timestamp("2023-10-27"), level="date").query("current_project").T)
