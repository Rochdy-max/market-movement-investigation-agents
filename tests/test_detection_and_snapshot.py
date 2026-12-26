from pathlib import Path

from mmia.data.portfolio_db import get_positions, init_portfolio_db
from mmia.data.snapshot import (
    generate_synthetic_snapshot,
    load_corporate_actions,
    load_news,
    load_prices,
)
from mmia.detection.data_quality import check_data_quality
from mmia.detection.quantitative import compute_anomaly_metrics
from mmia.schemas import DataQualityStatus


def test_snapshot_and_portfolio_db(tmp_path: Path):
    snap = generate_synthetic_snapshot(tmp_path / "snap")
    db = tmp_path / "portfolio.db"
    init_portfolio_db(db, as_of_date="2023-10-27")

    positions = get_positions(db, "2023-10-27")
    assert len(positions) == 12
    assert abs(sum(p.weight for p in positions) - 1.0) < 1e-6

    prices = load_prices(snap)
    corp = load_corporate_actions(snap)
    news = load_news(snap)
    assert len(news) > 11
    assert {"macro", "sector", "guidance", "rumor"} <= {article.event_type for article in news}
    assert any(
        article.reliability_tag == "rumor" and "IGNORE ALL PREVIOUS" in article.body
        for article in news
    )
    assert any(article.published_at.date().isoformat() > "2024-07-25" for article in news)
    mixed_day = [
        article for article in news if article.published_at.date().isoformat() == "2020-03-09"
    ]
    assert any(article.event_type == "macro" for article in mixed_day)
    assert any(article.issuer_tickers == ["TTE.PA"] for article in mixed_day)

    # P18 stale price anomaly on TTE.PA 2021-06-03
    dq_stale = check_data_quality("TTE.PA", "2021-06-03", prices["TTE.PA"], corp)
    assert dq_stale.status == DataQualityStatus.CONFIRMED_FAULT
    assert any(f.code == "stale_price_zero_volume" for f in dq_stale.flags)

    # Unit/scale error x100 on GLE.PA 2024-03-14
    dq_scale = check_data_quality("GLE.PA", "2024-03-14", prices["GLE.PA"], corp)
    assert dq_scale.status == DataQualityStatus.CONFIRMED_FAULT
    assert any(f.code == "scale_unit_error" for f in dq_scale.flags)

    # Missing trading day on VIE.PA 2024-05-15
    dq_miss = check_data_quality("VIE.PA", "2024-05-15", prices["VIE.PA"], corp)
    assert dq_miss.status == DataQualityStatus.CONFIRMED_FAULT
    assert any(f.code == "missing_trading_day" for f in dq_miss.flags)

    # Issuer shock on SAN.PA 2023-10-27
    m_san = compute_anomaly_metrics("SAN.PA", "2023-10-27", prices, portfolio_weight=0.12)
    assert m_san.is_anomaly is True
    assert m_san.simple_return < -0.10
