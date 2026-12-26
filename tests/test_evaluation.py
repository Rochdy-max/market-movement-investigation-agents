import json

import pandas as pd

from scripts.score_eval import ROOT, comparison, detection, evidence_audit, load_cases, load_rows


def test_partitions_and_target_counts():
    cases = load_cases()
    assert cases.groupby("split").expected_alert.sum().to_dict() == {"dev": 11, "test": 23}
    assert set(cases.query("category=='issuer'").required_doc.str.startswith("NEWS-")) == {True}
    assert not cases.date.duplicated().any()
    assert len(pd.read_csv(ROOT / "quiet_controls.csv")) == 240


def test_detectors_not_double_counted():
    data = pd.DataFrame(
        {
            "id": ["a", "b", "a", "b"],
            "expected_alert": [1, 0, 1, 0],
            "fixed": [False] * 4,
            "alert": [True, False, True, False],
        }
    )
    scored = detection(data)
    assert scored.loc["Fixed 5%", "FN"] == 1
    assert scored.loc["Project", "F1"] == 1


def test_external_audit_is_independent_of_report_status():
    events = [
        {
            "anomaly": {
                "simple_return": -0.06,
                "market_return": 0.01,
                "sector_return": 0.03,
                "contribution_bps": -12,
            }
        }
    ]
    row = {"summary": "Move -6.00%, impact -12 bp", "citations": []}
    assert not evidence_audit(row, events)["evidence_flag"]
    row.update(summary="Move +6.00%, impact -1200 bp", citations=["UNKNOWN"])
    scores = evidence_audit(row, events)
    assert scores["bad_bp_count"] == scores["bad_pct_count"] == scores["invalid_count"] == 1


def test_raw_results_match_annotations_and_trace():
    df = load_rows()
    assert len(df) == 72
    test = df[df.split == "test"]
    assert comparison(test).N.tolist() == [24, 24]
    for key in ["T20", "T21"]:
        trace = (ROOT / "raw" / f"{key}-graph.jsonl").read_text().splitlines()
        assert sum(json.loads(line).get("error_type") == "TimeoutError" for line in trace) == 3
    for key in ["D10", "T22"]:
        trace = (ROOT / "raw" / f"{key}-graph.jsonl").read_text()
        assert "T18:00:00" not in trace
    assert not df[(df.arm == "graph") & (df.category == "outage")].calls.any()
