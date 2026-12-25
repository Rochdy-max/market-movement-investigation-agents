"""Fictional Euronext equity portfolio universe (extending P18 tickers with 4 sectors)."""

from __future__ import annotations

MARKET_INDEX = "^FCHI"
MARKET_INDEX_NAME = "CAC 40"

UNIVERSE: list[dict[str, object]] = [
    # Energy (includes TTE.PA from P18)
    {"ticker": "TTE.PA", "name": "TotalEnergies", "sector": "Energy", "weight": 0.12, "avg_cost": 56.5, "beta_mkt": 0.95, "beta_sec": 0.65, "p0": 40.0, "v0": 5_000_000.0},
    {"ticker": "ENGI.PA", "name": "Engie", "sector": "Energy", "weight": 0.06, "avg_cost": 14.8, "beta_mkt": 0.85, "beta_sec": 0.70, "p0": 15.0, "v0": 4_200_000.0},
    {"ticker": "VIE.PA", "name": "Veolia", "sector": "Energy", "weight": 0.05, "avg_cost": 27.9, "beta_mkt": 0.88, "beta_sec": 0.55, "p0": 21.0, "v0": 2_100_000.0},
    # Financials (includes BNP.PA from P18)
    {"ticker": "BNP.PA", "name": "BNP Paribas", "sector": "Financials", "weight": 0.12, "avg_cost": 58.0, "beta_mkt": 1.35, "beta_sec": 0.80, "p0": 50.0, "v0": 4_000_000.0},
    {"ticker": "GLE.PA", "name": "Societe Generale", "sector": "Financials", "weight": 0.06, "avg_cost": 24.5, "beta_mkt": 1.45, "beta_sec": 0.85, "p0": 38.0, "v0": 3_600_000.0},
    {"ticker": "ACA.PA", "name": "Credit Agricole", "sector": "Financials", "weight": 0.07, "avg_cost": 12.2, "beta_mkt": 1.25, "beta_sec": 0.78, "p0": 11.0, "v0": 4_800_000.0},
    # Healthcare (includes SAN.PA from P18)
    {"ticker": "SAN.PA", "name": "Sanofi", "sector": "Healthcare", "weight": 0.12, "avg_cost": 89.0, "beta_mkt": 0.60, "beta_sec": 0.60, "p0": 75.0, "v0": 2_000_000.0},
    {"ticker": "ERF.PA", "name": "Eurofins Scientific", "sector": "Healthcare", "weight": 0.06, "avg_cost": 55.0, "beta_mkt": 0.75, "beta_sec": 0.65, "p0": 35.0, "v0": 700_000.0},
    {"ticker": "BIM.PA", "name": "bioMerieux", "sector": "Healthcare", "weight": 0.06, "avg_cost": 96.0, "beta_mkt": 0.65, "beta_sec": 0.70, "p0": 45.0, "v0": 350_000.0},
    # Technology
    {"ticker": "CAP.PA", "name": "Capgemini", "sector": "Technology", "weight": 0.10, "avg_cost": 172.0, "beta_mkt": 1.15, "beta_sec": 0.75, "p0": 85.0, "v0": 650_000.0},
    {"ticker": "DSY.PA", "name": "Dassault Systemes", "sector": "Technology", "weight": 0.09, "avg_cost": 37.5, "beta_mkt": 1.05, "beta_sec": 0.80, "p0": 18.0, "v0": 1_800_000.0},
    {"ticker": "STMPA.PA", "name": "STMicroelectronics", "sector": "Technology", "weight": 0.09, "avg_cost": 36.0, "beta_mkt": 1.30, "beta_sec": 0.90, "p0": 12.0, "v0": 3_100_000.0},
]

TICKERS: list[str] = [str(row["ticker"]) for row in UNIVERSE]
SECTOR_BY_TICKER: dict[str, str] = {str(row["ticker"]): str(row["sector"]) for row in UNIVERSE}
NAME_BY_TICKER: dict[str, str] = {str(row["ticker"]): str(row["name"]) for row in UNIVERSE}
SECTORS: list[str] = sorted(set(SECTOR_BY_TICKER.values()))


def peers_for(ticker: str) -> list[str]:
    sector = SECTOR_BY_TICKER.get(ticker)
    if sector is None:
        return []
    return [t for t in TICKERS if t != ticker and SECTOR_BY_TICKER[t] == sector]
