import json

import pandas as pd
import pytest

from mmia.dashboard import performance, portfolio, route


def test_portfolio_uses_only_visible_weighted_returns():
    data = pd.DataFrame(
        {"A": [100, 110, 120], "B": [100, 80, 40], "^FCHI": [100, 101, 110]},
        index=pd.date_range("2023-10-25", periods=3),
    )
    daily, table = portfolio(data, {"A": 0.6, "B": 0.4}, data.index[1])
    assert len(daily) == 2
    assert daily.iloc[-1]["Portfolio"] == pytest.approx(-0.02)
    assert table["Impact (bp)"].sum() == pytest.approx(-200)
    fig, count = performance(daily, 20)
    assert count == 2 and fig.data[0].y[-1] == pytest.approx(98)
    data.loc[data.index[1], "B"] = None
    daily, _ = portfolio(data, {"A": 0.6, "B": 0.4}, data.index[-1])
    assert pd.isna(daily.iloc[-1]["Portfolio"])
    assert performance(daily, 20)[1] == 1


def test_route_preserves_retries():
    events = [
        {
            "ticker": ticker,
            "event": "transition",
            "from": node,
            "to": "verify_grounding",
            "condition": "draft_ready",
        }
        for ticker, node in [("A", "synthesize"), ("B", "sector"), ("A", "synthesize")]
    ]
    assert [s["Step"] for s in route(events, "A")] == [1, 2]


def test_streamlit_demo(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from mmia import config
    from mmia.data.portfolio_db import init_portfolio_db, list_reviews

    cfg = config.Settings(
        _env_file=None,
        portfolio_db_path=tmp_path / "portfolio.db",
        reports_dir=tmp_path / "reports",
        traces_dir=tmp_path / "traces",
    )
    init_portfolio_db(cfg.portfolio_db_path, as_of_date="2023-10-27")
    monkeypatch.setattr(config, "get_settings", lambda: cfg)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 4
    assert app.metric[3].value == "2 / 12"
    app.selectbox[0].select("Healthcare").run()
    assert len(app.dataframe[0].value) == 3
    app.selectbox[1].select("ERF.PA").run()
    next(r for r in app.radio if r.label == "Follow a security").set_value("ERF.PA").run()
    assert any("Rejected market" in w.value for w in app.warning)
    app.text_area[0].input("Test review")
    next(b for b in app.button if b.label == "Save review").click().run()
    assert not app.exception
    assert (
        list_reviews(
            cfg.portfolio_db_path, json.loads(app.session_state["saved"].read_text())["run_id"]
        )[0]["comment"]
        == "Test review"
    )
