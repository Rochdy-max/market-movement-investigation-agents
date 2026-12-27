# Daily anomaly detection — P18 comparison

Run `python scripts/compare_detection.py` from the repository root after `mmia init-data`. The output [per-security flags](detection-flags.csv) covers 9,215 observed security sessions across 12 synthetic equities from 2022 through 2024. Earlier snapshot observations warm up the rolling features. A missing row cannot appear in this table and is tested separately by calendar checks.

| Signal | P18 design | Daily project design | Flags |
|---|---|---|---:|
| Absolute simple return | Above 5% | Same | 56 |
| Volatility | Prior 20-session mean and sample standard deviation, absolute z above 3 | Log return divided by lagged robust scale, absolute score above 3 | 181 / 342 |
| Hampel | Centered 11-session window and full-sample scale floor | Compare with 20 previous log returns, median and 1.4826 times median absolute deviation, minimum scale 0.0001, score above 3.5 | 286 / 248 |
| Market | Rolling market regression | Project market residual, absolute standardized score above 4 | 103 |
| Market and sector | Absent | Adjust market residual using the other sector members' average log return minus the index return, absolute score above 4 | 98 |

Counts overlap. Only the P18 z and centered Hampel formulas were separately reproduced. The market count uses the project's implementation. The P18 notebook also evaluates two Isolation Forest variants, an LSTM autoencoder and a two-of-four vote. These were not trained or scored here. Its LSTM averages scores over windows containing each observation, potentially including future dates. A future benchmark could use an Isolation Forest with training and threshold calibration restricted to earlier periods.

The project opens an investigation on any trigger, including a stale close with zero volume. The old project produced 520 flags. After changing Hampel, 384 remain, 136 disappear and 31 appear, giving 415. This difference includes changes to window length and scale floor. Without the sector trigger, 405 remain. No precision or recall follows from these counts. Reserve independent labeled scenarios for evaluation.

On 27 October 2023, Sanofi triggered all five price signals. Eurofins triggered only the sector-adjusted score (+4.60). A large Sanofi fall affects the two-peer basket used for Eurofins. The alert warrants investigation but cannot establish an issuer event. A small peer basket is sensitive to individual outliers.

The quality check identifies a reversal on its second session and checks missing final sessions against the calendar. Corporate actions without announcement timestamps are considered only on their effective date and the next three calendar days. See tests/test_detection_cutoff.py for cutoff checks.
