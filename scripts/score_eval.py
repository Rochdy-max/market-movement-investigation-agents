"""Recompute paired metrics from saved outputs. No inference or external services."""

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path("data/eval")
ARMS = ["baseline", "graph"]
UNKNOWN = "unexplained_uncertain"
LABELS = [
    "market_effect",
    "sector_effect",
    "issuer_event",
    "data_quality_problem",
    "mixed",
    UNKNOWN,
    "source_failure",
    "no_alert",
]


def load_cases(root=ROOT):
    cases = pd.read_csv(root / "cases.csv", keep_default_na=False)
    assert cases.id.is_unique and len(cases) == 36
    assert cases.split.value_counts().to_dict() == {"dev": 12, "test": 24}
    assert not cases.duplicated(["ticker", "date"]).any()
    assert set(cases.expected_cause) == set(LABELS)
    return cases


def evidence_audit(result, events):
    """External checks on final summary, independent of graph's own acceptance decision."""
    documents = {}
    for event in events:
        if (
            event.get("tool") == "search_news_snapshot"
            and event["event"] == "mcp_call_finished"
            and event["status"] == "ok"
        ):
            documents.update({d["doc_id"]: d for d in event["result"]["results"]})
    used = set(result["citations"])
    used.update(re.findall(r"NEWS-[a-zA-Z0-9_-]+", result["summary"]))
    missing = used - set(documents)
    # Independent, narrow test: any signed percentage must be the day's asset,
    # index or peer return to within 0.005 percentage points (half a rounding unit).
    a = events[0]["anomaly"]
    expected = [100 * a[k] for k in ("simple_return", "market_return", "sector_return")]
    pcts = [float(x) for x in re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", result["summary"])]
    bad = [x for x in pcts if not any(abs(x - y) <= 0.005001 for y in expected)]
    bps = [
        float(x)
        for x in re.findall(
            r"([+-]?\d+(?:\.\d+)?)\s*(?:basis points?|bps?)\b", result["summary"], re.IGNORECASE
        )
    ]
    allowed = [a["contribution_bps"]] + [v * 100 for v in expected]
    bad_bps = [x for x in bps if not any(abs(x - y) <= 0.011 for y in allowed)]
    return {
        "bp_count": len(bps),
        "bad_bp_count": len(bad_bps),
        "invalid_ids": "|".join(sorted(missing)),
        "pct_count": len(pcts),
        "bad_pct_count": len(bad),
        "cited_count": len(used),
        "invalid_count": len(missing),
        "evidence_flag": bool(missing or bad or bad_bps),
    }


def load_rows(root=ROOT, raw=None):
    raw = raw or root / "raw"
    rows = []
    for case in load_cases(root).to_dict("records"):
        for arm in ARMS:
            key = raw / f"{case['id']}-{arm}"
            result = json.loads(key.with_suffix(".json").read_text())
            events = [
                json.loads(line) for line in key.with_suffix(".jsonl").read_text().splitlines()
            ]
            assert (
                events[-1]["event"] == "output"
                and result["id"] == case["id"]
                and result["arm"] == arm
            )
            assert events[0]["ticker"] == case["ticker"] and events[0]["as_of_date"] == case["date"]
            raw_calls = [e for e in events if e["event"] == "raw_generation"]
            assert len(raw_calls) == result["calls"]
            assert (
                sum(r["input_tokens"] + r["output_tokens"] for r in raw_calls) == result["tokens"]
            )
            first = "no_generation"
            if raw_calls:
                try:
                    first = json.loads(raw_calls[0]["text"])[
                        "cause" if arm == "baseline" else "root_cause"
                    ]
                except (KeyError, ValueError, TypeError):
                    first = "invalid"
            correct = result["prediction"] == case["expected_cause"]
            doc_ok = not case["required_doc"] or case["required_doc"] in result["citations"]
            refused = result["prediction"] == UNKNOWN
            rows.append(
                {
                    **case,
                    **result,
                    **evidence_audit(result, events),
                    "first_draft": first,
                    "correct": correct,
                    "doc_ok": doc_ok,
                    "abstain": refused,
                    "strict_success": correct
                    and doc_ok
                    and result["status"] not in {"unverified", "source_failure", "invalid"}
                    if case["category"] != "outage"
                    else correct,
                    "citations": "|".join(result["citations"]),
                }
            )
    df = pd.DataFrame(rows)
    assert (df.groupby("id").alert.nunique() == 1).all()
    return df


def detection(frame):
    rows = []
    unique = frame.drop_duplicates("id")
    y = unique.expected_alert
    for name, col in [("Fixed 5%", "fixed"), ("Project", "alert")]:
        pred = unique[col].astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        rows.append(
            {
                "detector": name,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "precision": p,
                "recall": r,
                "F1": f,
            }
        )
    return pd.DataFrame(rows).set_index("detector")


def comparison(frame):
    rows = []
    for name in ARMS:
        g = frame[frame.arm == name]
        alerts = g[g.alert]
        uncertain = g[g.expected_cause == UNKNOWN]
        issuer = g[g.expected_cause == "issuer_event"]
        labels = sorted(set(g.expected_cause))
        rows.append(
            {
                "arm": name,
                "N": len(g),
                "hits": int(g.correct.sum()),
                "accuracy": g.correct.mean(),
                "macro_F1": f1_score(
                    g.expected_cause, g.prediction, labels=labels, average="macro", zero_division=0
                ),
                "strict_hits": int(g.strict_success.sum()),
                "alerts": len(alerts),
                "alert_accuracy": alerts.correct.mean(),
                "cited_issuer": int(issuer.doc_ok.sum()),
                "issuer_n": len(issuer),
                "flags": int(alerts.evidence_flag.sum()),
                "invalid_ids": alerts.invalid_count.sum(),
                "ids": alerts.cited_count.sum(),
                "bad_bp": alerts.bad_bp_count.sum(),
                "bp_claims": alerts.bp_count.sum(),
                "bad_pct": alerts.bad_pct_count.sum(),
                "pct_claims": alerts.pct_count.sum(),
                "abstentions": int(alerts.abstain.sum()),
                "expected_abstentions": len(uncertain),
                "correct_abstentions": int(uncertain.abstain.sum()),
                "withheld": int((alerts.status == "unverified").sum()),
                "median_s": alerts.seconds.median(),
                "mean_s": alerts.seconds.mean(),
                "p95_s": alerts.seconds.quantile(0.95),
                "tokens": alerts.tokens.sum(),
                "inferences": alerts.calls.sum(),
                "attempts": alerts.attempts.sum(),
                "api_usd": alerts.api_usd.sum(),
            }
        )
    return pd.DataFrame(rows).set_index("arm")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    df = load_rows(raw=args.raw)
    df.to_csv(args.out / "results.csv", index=False)
    for split, g in df.groupby("split"):
        for func in [detection, comparison]:
            table = func(g)
            table.to_csv(args.out / f"{split}_{func.__name__}.csv")
            print(split, table.round(3).to_string())
