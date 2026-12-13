# PortWatch validation summary

Generated 2026-12-12T22:46:28-05:00 by `scripts/build_validation_report.py`. Do not edit by hand.

## Public data (retrospective validation)

Data: **PUBLIC**, 9 ports, 2019-01 to 2023-08. Walk-forward test span 2021-09 to 2023-08: 216 port-months, 23 elevated (base rate 0.106; 0.458 in the first training window). Forecast horizon 1 month, alert threshold 0.40.

| Detector | Detection rate (recall) | Precision | False alerts per 100 port-months | Brier score | Onsets warned >= 1 month ahead | Mean lead (months) |
|---|---|---|---|---|---|---|
| Seasonal baseline (historical average) | 0.609 | 0.120 | 47.7 | 0.2567 | 0.611 (18 onsets) | 1.83 |
| Z-score detector (statistical) | 0.522 | 0.185 | 24.5 | 0.1375 | 0.389 (18 onsets) | 1.06 |
| Logistic regression (primary ML) | 0.304 | 0.212 | 12.0 | 0.1283 | 0.333 (18 onsets) | 0.67 |
| Gradient boosting (secondary ML) | 0.217 | 0.156 | 12.5 | 0.1227 | 0.222 (18 onsets) | 0.67 |

Brier skill score of the primary model vs. the baseline: 0.500 (95 % bootstrap interval 0.306 to 0.650).

| ID | Predefined acceptance criterion | Observed | Result |
|---|---|---|---|
| AC0 | Evidence sufficiency: >= 20 elevated and >= 20 non-elevated test port-months | 23 elevated / 193 non-elevated | PASS |
| AC1 | Calibration: Brier(primary ML) < Brier(seasonal baseline) | 0.1283 vs 0.2567 | PASS |
| AC2 | Detection rate: recall(primary ML) >= 0.60 and >= baseline recall | 0.304 vs baseline 0.609 | **FAIL** |
| AC3 | Precision: precision(primary ML) >= 0.50 and >= baseline precision | 0.212 vs baseline 0.120 | **FAIL** |
| AC4 | False alerts: primary ML <= 15 per 100 evaluated port-months | 12.0 | PASS |
| AC5 | Lead time: >= 50 % of episode onsets alerted at least 1 month ahead | 0.333 of 18 onsets | **FAIL** |
| AC6 | Secondary: Brier(z-score detector) < Brier(seasonal baseline) | 0.1375 vs 0.2567 | PASS |

**Overall verdict (public data): FAIL**

## Synthetic data (pipeline demonstration only - not a validation of real-world performance)

Data: **SYNTHETIC**, 10 ports, 2015-01 to 2024-12. Walk-forward test span 2023-01 to 2024-12: 240 port-months, 20 elevated (base rate 0.083; 0.196 in the first training window). Forecast horizon 1 month, alert threshold 0.40.

| Detector | Detection rate (recall) | Precision | False alerts per 100 port-months | Brier score | Onsets warned >= 1 month ahead | Mean lead (months) |
|---|---|---|---|---|---|---|
| Seasonal baseline (historical average) | 0.350 | 0.200 | 11.7 | 0.0872 | 0.429 (14 onsets) | 1.29 |
| Z-score detector (statistical) | 0.200 | 0.182 | 7.5 | 0.0837 | 0.000 (14 onsets) | 0.00 |
| Logistic regression (primary ML) | 0.450 | 0.450 | 4.6 | 0.0651 | 0.286 (14 onsets) | 0.64 |
| Gradient boosting (secondary ML) | 0.400 | 0.333 | 6.7 | 0.0670 | 0.214 (14 onsets) | 0.43 |

Brier skill score of the primary model vs. the baseline: 0.253 (95 % bootstrap interval 0.075 to 0.485).

| ID | Predefined acceptance criterion | Observed | Result |
|---|---|---|---|
| AC0 | Evidence sufficiency: >= 20 elevated and >= 20 non-elevated test port-months | 20 elevated / 220 non-elevated | PASS |
| AC1 | Calibration: Brier(primary ML) < Brier(seasonal baseline) | 0.0651 vs 0.0872 | PASS |
| AC2 | Detection rate: recall(primary ML) >= 0.60 and >= baseline recall | 0.450 vs baseline 0.350 | **FAIL** |
| AC3 | Precision: precision(primary ML) >= 0.50 and >= baseline precision | 0.450 vs baseline 0.200 | **FAIL** |
| AC4 | False alerts: primary ML <= 15 per 100 evaluated port-months | 4.6 | PASS |
| AC5 | Lead time: >= 50 % of episode onsets alerted at least 1 month ahead | 0.286 of 14 onsets | **FAIL** |
| AC6 | Secondary: Brier(z-score detector) < Brier(seasonal baseline) | 0.0837 vs 0.0872 | PASS |

**Overall verdict (synthetic data): FAIL**
