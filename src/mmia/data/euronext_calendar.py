"""Euronext Paris trading calendar utilities (adapted from P18 notebook)."""

from __future__ import annotations

from dateutil.easter import easter
import pandas as pd


def euronext_holidays(years: range | list[int]) -> pd.DatetimeIndex:
    """Common Euronext closing holidays (same approximation as P18)."""
    holidays: list[pd.Timestamp] = []
    for year in years:
        easter_sunday = pd.Timestamp(easter(int(year)))
        holidays.extend(
            [
                pd.Timestamp(year, 1, 1),
                easter_sunday - pd.Timedelta(days=2),  # Good Friday
                easter_sunday + pd.Timedelta(days=1),  # Easter Monday
                pd.Timestamp(year, 5, 1),
                pd.Timestamp(year, 12, 25),
                pd.Timestamp(year, 12, 26),
            ]
        )
    return pd.DatetimeIndex(holidays)


def trading_days(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Expected Euronext business days between start and end (inclusive)."""
    days = pd.bdate_range(start, end)
    if days.empty:
        return days
    holidays = euronext_holidays(range(days[0].year, days[-1].year + 1))
    return days[~days.isin(holidays)]
