"""Quantitative anomaly detection and data-quality package."""

from .data_quality import check_data_quality
from .quantitative import (
    clean_calendar,
    compute_anomaly_metrics,
    compute_feature_frame,
    decompose_factor_move,
    detect_anomalies,
    hampel_scores,
    robust_scale,
    stale_price_rule,
)

__all__ = [
    "check_data_quality",
    "clean_calendar",
    "compute_anomaly_metrics",
    "compute_feature_frame",
    "decompose_factor_move",
    "detect_anomalies",
    "hampel_scores",
    "robust_scale",
    "stale_price_rule",
]
