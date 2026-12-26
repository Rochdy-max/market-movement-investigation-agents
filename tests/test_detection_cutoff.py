import pandas as pd

from mmia.data.snapshot import generate_synthetic_snapshot, load_prices
from mmia.detection.data_quality import check_data_quality
from mmia.detection.quantitative import compute_anomaly_metrics, hampel_scores


def test_hampel_uses_only_previous_returns():
    r = pd.Series([0.01, -0.01] * 10 + [0.09] * 6)
    assert hampel_scores(r).iloc[20] == hampel_scores(r.iloc[:21]).iloc[-1]
    assert hampel_scores(r).iloc[20] > 3.5
    assert hampel_scores(r).iloc[:20].isna().all()


def test_daily_decision_is_independent_of_future_prices(tmp_path):
    prices = load_prices(generate_synthetic_snapshot(tmp_path / "snap"))
    day = "2023-10-27"
    past = {t: frame.loc[:day] for t, frame in prices.items()}
    for ticker in ("SAN.PA", "ERF.PA"):
        metric = compute_anomaly_metrics(ticker, day, prices, portfolio_weight=0.1)
        assert metric == compute_anomaly_metrics(ticker, day, past, portfolio_weight=0.1)
    assert metric.triggered_by == ["bifactor_residual"]


def test_reversal_only_known_on_second_day():
    days = pd.bdate_range("2023-10-24", periods=3)
    df = pd.DataFrame({"close": [100, 130, 100], "adj": [100, 130, 100], "volume": 100}, index=days)
    first = check_data_quality("SAN.PA", days[1], df)
    assert first == check_data_quality("SAN.PA", days[1], df.iloc[:2])
    assert "reversal_pattern_hint" in {
        f.code for f in check_data_quality("SAN.PA", days[2], df).flags
    }
