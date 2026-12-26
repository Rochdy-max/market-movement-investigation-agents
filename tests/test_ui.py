import json
from datetime import date
from pathlib import Path

import pytest

from mmia.data.portfolio_db import (
    init_portfolio_db,
    list_reports,
    list_reviews,
    save_report,
    submit_human_review,
)
from mmia.data.snapshot import generate_synthetic_snapshot
from mmia.schemas import DailyReport, HumanReviewStatus, InvestigationNote, RootCause
from mmia.ui.data import available_market_dates, list_trace_files, load_trace_events


def _sample_report() -> DailyReport:
    return DailyReport(
        run_id="run-ui-test",
        as_of_date=date(2023, 10, 27),
        provider="replay",
        model="deterministic-replay-v1",
        generated_at="2023-10-27T18:00:00+00:00",
        portfolio_size=12,
        anomalies_detected=1,
        investigations=[
            InvestigationNote(
                ticker="SAN.PA",
                as_of_date=date(2023, 10, 27),
                root_cause=RootCause.ISSUER_EVENT,
                confidence=0.86,
                summary="Issuer news explains the move.",
                cited_doc_ids=["NEWS-2023-10-27-SAN-01"],
            )
        ],
        trace_path="artifacts/traces/trace_2023-10-27_run-ui-tes.jsonl",
    )


def test_portfolio_review_is_persisted_in_report_and_history(tmp_path: Path):
    db_path = tmp_path / "portfolio.db"
    init_portfolio_db(db_path)
    report = _sample_report()
    save_report(db_path, report)

    updated = submit_human_review(
        db_path,
        report.run_id,
        "SAN.PA",
        HumanReviewStatus.EDITED,
        comment="Clarified attribution.",
        summary="Analyst-edited summary.",
    )

    loaded = list_reports(db_path, as_of_date="2023-10-27")
    assert updated.investigations[0].review_status == HumanReviewStatus.EDITED
    assert loaded[0].investigations[0].summary == "Analyst-edited summary."
    assert loaded[0].investigations[0].human_comment == "Clarified attribution."
    assert list_reviews(db_path, report.run_id)[0]["status"] == "edited"


@pytest.mark.parametrize(
    ("status", "summary", "message"),
    [
        (HumanReviewStatus.PENDING, None, "cannot remain pending"),
        (HumanReviewStatus.EDITED, None, "requires a non-empty summary"),
    ],
)
def test_review_rejects_incomplete_decisions(
    tmp_path: Path,
    status: HumanReviewStatus,
    summary: str | None,
    message: str,
):
    db_path = tmp_path / "portfolio.db"
    init_portfolio_db(db_path)
    report = _sample_report()
    save_report(db_path, report)

    with pytest.raises(ValueError, match=message):
        submit_human_review(db_path, report.run_id, "SAN.PA", status, summary=summary)

    assert list_reports(db_path)[0].investigations[0].review_status == HumanReviewStatus.PENDING


def test_trace_helpers_read_jsonl_and_reject_malformed_or_untrusted_paths(tmp_path: Path):
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace_path = traces_dir / "trace_test.jsonl"
    trace_path.write_text(
        json.dumps({"event": "transition", "from": "start", "to": "end"}) + "\n",
        encoding="utf-8",
    )

    assert list_trace_files(traces_dir) == [trace_path]
    assert load_trace_events(trace_path)[0]["event"] == "transition"
    with pytest.raises(ValueError, match="Not an MMIA trace"):
        load_trace_events(traces_dir / "../secrets.json")

    trace_path.write_text("{invalid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_trace_events(trace_path)


def test_available_market_dates_come_from_snapshot(tmp_path: Path):
    snapshot_dir = generate_synthetic_snapshot(tmp_path / "snapshot")

    dates = available_market_dates(snapshot_dir)

    assert "2023-10-27" in dates
