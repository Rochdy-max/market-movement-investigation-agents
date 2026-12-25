from pathlib import Path

from mmia.data.portfolio_db import get_positions, init_portfolio_db
from mmia.data.snapshot import generate_synthetic_snapshot, load_corporate_actions, load_prices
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
