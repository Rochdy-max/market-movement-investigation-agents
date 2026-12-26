from pathlib import Path

import pytest

from mmia.eval.cases import load_cases, validate_split
from mmia.eval.metrics import binary_metrics, classification_metrics
from mmia.schemas import AnomalyMetrics, FactorDecomposition, NewsEvidence, RootCause
from mmia.skills.core import deterministic_synthesis

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(("split", "expected_count"), [("dev", 12), ("test", 24)])
def test_annotated_eval_splits_match_plan(split: str, expected_count: int):
    cases = load_cases(ROOT / "data" / "eval" / f"{split}.jsonl")

    validate_split(cases, split)

    assert len(cases) == expected_count


def test_dev_and_test_case_ids_do_not_overlap():
    dev = load_cases(ROOT / "data" / "eval" / "dev.jsonl")
    test = load_cases(ROOT / "data" / "eval" / "test.jsonl")

    assert {case.case_id for case in dev}.isdisjoint(case.case_id for case in test)


def test_evaluation_metrics_report_binary_and_root_cause_scores():
    cases = load_cases(ROOT / "data" / "eval" / "dev.jsonl")[:2]
    predictions = [{"predicted_label": case.expected_label, "error": None} for case in cases]

    classification = classification_metrics(cases, predictions)
    binary = binary_metrics([True, False], [True, True])

    assert classification["accuracy"] == 1.0
    assert classification["macro_f1"] == 1.0
    assert binary["false_positive"] == 1
    assert binary["recall"] == 1.0


def test_loader_rejects_duplicate_ids_and_unzoned_cutoffs(tmp_path: Path):
    duplicate = tmp_path / "duplicate.jsonl"
    record = (
        '{"case_id":"same","category":"market","ticker":"CAP.PA",'
        '"as_of_date":"2020-03-12","expected_label":"market_effect",'
        '"expected_anomaly":true}'
    )
    duplicate.write_text(f"{record}\n{record}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_cases(duplicate)

    unzoned = tmp_path / "unzoned.jsonl"
    unzoned.write_text(
        '{"case_id":"bad-time","category":"market","ticker":"CAP.PA",'
        '"as_of_date":"2020-03-12","cutoff_ts":"2020-03-12T08:00:00",'
        '"expected_label":"market_effect","expected_anomaly":true}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="timezone"):
        load_cases(unzoned)


def test_sector_news_with_ticker_tags_is_not_misattributed_as_issuer_event():
    anomaly = AnomalyMetrics(
        ticker="TTE.PA",
        as_of_date="2023-05-04",
        sector="Energy",
        simple_return=-0.05,
        log_return=-0.05,
        market_return=0.01,
        sector_return=-0.04,
        contribution_bps=-60.0,
        z_vol=4.0,
        z_market_index=0.5,
        z_market_residual=3.0,
        z_bifactor_residual=3.0,
        hampel_score=4.0,
        bounce_back=0.0,
        volume_ratio=1.0,
    )
    factors = FactorDecomposition(
        ticker="TTE.PA",
        as_of_date="2023-05-04",
        total_return=-0.05,
        market_component=0.01,
        sector_component=-0.02,
        idiosyncratic_residual=-0.04,
        market_return=0.01,
        sector_peer_return=-0.04,
        dominant_driver="idiosyncratic",
        contribution_bps=-60.0,
    )
    sector_news = NewsEvidence(
        doc_id="NEWS-2023-05-04-ENE-01",
        published_at="2023-05-04T09:30:00+00:00",
        source="SyntheticWire",
        headline="European energy shares fall on weak demand",
        snippet="Sector-wide energy weakness.",
        score=0.8,
        issuer_tickers=["TTE.PA", "ENGI.PA"],
        sector="Energy",
        event_type="sector",
        reliability_tag="confirmed",
    )

    note = deterministic_synthesis(anomaly, None, factors, [sector_news])

    assert note.root_cause == RootCause.UNEXPLAINED_UNCERTAIN
