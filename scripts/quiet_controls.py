"""Additional detector-only stress test. Never pooled into the 36 annotated cases."""

from pathlib import Path

import numpy as np
import pandas as pd

from mmia.data.snapshot import load_prices
from mmia.data.universe import MARKET_INDEX, TICKERS
from mmia.detection.quantitative import compute_anomaly_metrics


def main():
    prices = load_prices(Path("data/snapshots/v1"))
    common = prices[MARKET_INDEX].loc["2023":"2024"].index
    for frame in prices.values():
        common = common.intersection(frame.index)
    dates = pd.Series(common, index=common).groupby(common.to_period("M")).first().iloc[:20]
    rng = np.random.default_rng(42)
    rows = []
    for date in dates:
        snapshot = {t: f.loc[:date].copy() for t, f in prices.items()}
        market = rng.uniform(-0.005, 0.005)
        for t, frame in snapshot.items():
            r = market + (rng.uniform(-0.01, 0.01) if t != MARKET_INDEX else 0)
            frame.loc[date, ["close", "adj"]] = frame.iloc[-2][["close", "adj"]] * (1 + r)
            frame.loc[date, "volume"] = frame.volume.iloc[-21:-1].median()
        for t in TICKERS:
            m = compute_anomaly_metrics(t, date, snapshot)
            rows.append(
                {
                    "date": date.date(),
                    "ticker": t,
                    "daily_return": m.simple_return,
                    "fixed": abs(m.simple_return) > 0.05,
                    "alert": m.is_anomaly,
                }
            )
    pd.DataFrame(rows).to_csv("data/eval/quiet_controls.csv", index=False)


if __name__ == "__main__":
    main()
