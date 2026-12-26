"""Deterministic data-quality controls (extending P18 calendar & stale-price rules)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..data.euronext_calendar import trading_days
from ..schemas import CorporateAction, DataQualityFlag, DataQualityReport, DataQualityStatus
from .quantitative import clean_calendar, stale_price_rule


def check_data_quality(
    ticker: str,
    as_of_date: str | date,
    raw_df: pd.DataFrame,
    corporate_actions: list[CorporateAction] | None = None,
) -> DataQualityReport:
    """Run deterministic data-quality rules before spending LLM calls."""
    target = pd.Timestamp(as_of_date)
    flags: list[DataQualityFlag] = []

    cleaned, missing_days, unexpected_days = clean_calendar(raw_df.loc[raw_df.index <= target])
    if target not in cleaned.index and target in trading_days(target, target):
        missing_days = missing_days.union(pd.DatetimeIndex([target]))
    recent_missing = [d for d in missing_days if target - pd.Timedelta(days=10) <= d <= target]
    unexpected_strs = [d.strftime("%Y-%m-%d") for d in unexpected_days]

    if target in missing_days:
        flags.append(
            DataQualityFlag(
                code="missing_trading_day",
                severity="critical",
                message=f"Expected Euronext trading day {target.date()} is missing from price series.",
                evidence_value=target.strftime("%Y-%m-%d"),
            )
        )
    if target in unexpected_days:
        flags.append(
            DataQualityFlag(
                code="unexpected_holiday_row",
                severity="warning",
                message=f"Row present on non-trading Euronext holiday {target.date()}.",
                evidence_value=target.strftime("%Y-%m-%d"),
            )
        )

    nearby_ca: list[CorporateAction] = []
    for ca in corporate_actions or []:
        if ca.ticker == ticker:
            delta = (target.date() - ca.ex_date).days
            if 0 <= delta <= 3:
                nearby_ca.append(ca)
                flags.append(
                    DataQualityFlag(
                        code=f"corporate_action_{ca.action_type}",
                        severity="info",
                        message=f"{ca.action_type} ({ca.value}) near {target.date()} on {ca.ex_date}.",
                        evidence_value=str(ca.value),
                    )
                )

    if target in cleaned.index:
        row = cleaned.loc[target]
        if not np.isfinite(row["close"]) or row["close"] <= 0:
            flags.append(
                DataQualityFlag(
                    code="invalid_price",
                    severity="critical",
                    message=f"Non-positive or NaN close price: {row['close']}.",
                    evidence_value=str(row["close"]),
                )
            )

        stale = stale_price_rule(cleaned)
        if bool(stale.loc[target]):
            flags.append(
                DataQualityFlag(
                    code="stale_price_zero_volume",
                    severity="critical",
                    message="Close price identical to previous day with zero volume (stale feed).",
                    evidence_value=f"close={row['close']:.4f}, volume=0",
                )
            )

        # Unit / scale error check (e.g. x100 or /100 single-day jump)
        loc = cleaned.index.get_loc(target)
        if isinstance(loc, int) and loc > 0:
            prev_close = float(cleaned["close"].iloc[loc - 1])
            curr_close = float(row["close"])
            if prev_close > 0 and curr_close > 0:
                ratio = curr_close / prev_close
                if ratio >= 8.0 or ratio <= 0.125:
                    flags.append(
                        DataQualityFlag(
                            code="scale_unit_error",
                            severity="critical",
                            message=f"Extreme close price ratio vs prior session ({ratio:.2f}x): likely unit/scale error.",
                            evidence_value=f"{ratio:.4f}",
                        )
                    )
                elif (ratio >= 2.5 or ratio <= 0.4) and not nearby_ca:
                    flags.append(
                        DataQualityFlag(
                            code="large_price_jump_suspect",
                            severity="warning",
                            message=f"Large close ratio ({ratio:.2f}x) without recorded corporate action.",
                            evidence_value=f"{ratio:.4f}",
                        )
                    )

        # A reversal becomes observable on the second session.
        if isinstance(loc, int) and loc >= 2:
            r_prev = float(cleaned["adj"].iloc[loc - 1] / cleaned["adj"].iloc[loc - 2] - 1.0)
            r_curr = float(cleaned["adj"].iloc[loc] / cleaned["adj"].iloc[loc - 1] - 1.0)
            if abs(r_prev) > 0.15 and abs(r_curr) > 0.12 and r_prev * r_curr < 0:
                flags.append(
                    DataQualityFlag(
                        code="reversal_pattern_hint",
                        severity="warning",
                        message="Sharp move followed by opposite reversal (possible spike/data glitch).",
                        evidence_value=f"r_t-1={r_prev:.4f}, r_t={r_curr:.4f}",
                    )
                )

    severities = {f.severity for f in flags}
    if "critical" in severities:
        status = DataQualityStatus.CONFIRMED_FAULT
    elif "warning" in severities:
        status = DataQualityStatus.SUSPECT
    else:
        status = DataQualityStatus.CLEAN

    return DataQualityReport(
        ticker=ticker,
        as_of_date=target.date(),
        status=status,
        flags=flags,
        missing_trading_days_recent=len(recent_missing),
        unexpected_calendar_dates=unexpected_strs[:10],
        corporate_actions_nearby=nearby_ca,
    )
