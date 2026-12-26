"""Metrics for anomaly detection and root-cause classification."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .cases import EvalCase


def binary_metrics(expected: list[bool], predicted: list[bool]) -> dict[str, Any]:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted anomaly arrays must have equal length.")
    tp = sum(actual and guess for actual, guess in zip(expected, predicted))
    fp = sum(not actual and guess for actual, guess in zip(expected, predicted))
    tn = sum(not actual and not guess for actual, guess in zip(expected, predicted))
    fn = sum(actual and not guess for actual, guess in zip(expected, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "count": len(expected),
        "accuracy": (tp + tn) / len(expected) if expected else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
    }


def classification_metrics(
    cases: list[EvalCase], predictions: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(cases) != len(predictions):
        raise ValueError("One prediction row is required for every evaluation case.")
    actual = [case.expected_label for case in cases]
    predicted = [str(row.get("predicted_label") or "__error__") for row in predictions]
    labels = sorted(set(actual) | set(predicted))
    counts = Counter(zip(actual, predicted))
    per_label: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label in labels:
        tp = counts[(label, label)]
        fp = sum(counts[(other, label)] for other in labels if other != label)
        fn = sum(counts[(label, other)] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)

    groups: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        groups[case.category].append(index)
    by_category = {
        category: {
            "count": len(indices),
            "accuracy": sum(actual[i] == predicted[i] for i in indices) / len(indices),
        }
        for category, indices in groups.items()
    }
    return {
        "count": len(cases),
        "accuracy": sum(a == p for a, p in zip(actual, predicted)) / len(cases) if cases else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "error_count": sum(row.get("error") is not None for row in predictions),
        "abstention_rate": sum(p == "unexplained_uncertain" for p in predicted) / len(predicted)
        if predicted
        else 0.0,
        "per_label": per_label,
        "by_category": by_category,
    }
