# Data Card — Euronext Fictional Portfolio & Market Snapshot

## Universe (aligned with P18 notebook)

The portfolio keeps the 3 core Euronext tickers from the team's P18 notebook (`TTE.PA`, `BNP.PA`, `SAN.PA`) and benchmark `^FCHI` (CAC 40), extended to **12 fictional Euronext equities across 4 sectors** so sector effects can be separated from market-wide shocks and issuer-specific news:

| Sector | Tickers |
| :--- | :--- |
| Energy | `TTE.PA` (TotalEnergies), `ENGI.PA` (Engie), `VIE.PA` (Veolia) |
| Financials | `BNP.PA` (BNP Paribas), `GLE.PA` (Société Générale), `ACA.PA` (Crédit Agricole) |
| Healthcare | `SAN.PA` (Sanofi), `ERF.PA` (Eurofins Scientific), `BIM.PA` (bioMérieux) |
| Technology | `CAP.PA` (Capgemini), `DSY.PA` (Dassault Systèmes), `STMPA.PA` (STMicroelectronics) |

Benchmark: `^FCHI` (CAC 40). Sector indices are computed as equal-weighted leave-one-out peer baskets from the same sector (avoiding circularity with the investigated stock).

## Sources & offline safety

- **Local snapshot (`data/snapshots/v1/`)**: generated deterministically (`seed=42`) using the P18 GARCH synthetic model extended with sector factors, realistic shock dates (`2020-03-12`, `2020-11-09`, `2022-02-24`, `2023-03-15`, `2023-10-27`, etc.), corporate actions, and labeled synthetic timestamped news (`news_snapshot.jsonl`). Every file checksum is recorded in `manifest.json` (SHA-256).
- **Optional real data refresh**: `mmia fetch-yahoo --output data/snapshots/yahoo_v1` downloads real Euronext daily OHLCV via `yfinance` (same loader logic as P18) and writes a local CSV snapshot + SHA-256 manifest. Raw third-party data is **not** redistributed unless license permits.
- **No confidential data**: All portfolio positions, weights, and generated news articles are strictly fictional.

## Known P18 anomalies retained in the offline test fixture

For continuity with P18 verification:
- Non-trading day entry on `2019-12-25` (Euronext holiday calendar check).
- Stale price with zero volume on `TTE.PA` (`2021-06-03`, `2021-06-04`).
- Ex-dividend adjustments for `TTE.PA` and `BNP.PA`.
- Sector/market shocks and issuer-specific shocks (e.g. `SAN.PA` `2023-10-27`, `BNP.PA` `2023-03-15`).
