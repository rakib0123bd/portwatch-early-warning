# PortWatch retrospective validation protocol

Version 1.0 - written 2026-12-12, **before any test-period metric was computed**.

This document fixes the data, label, split, models, alert rule, metrics and
acceptance criteria of the retrospective validation. The implementation is
`src/portwatch/validation.py`; the constants are in `src/portwatch/config.py`.
Results are reported in `reports/validation_report.pdf` and
`reports/validation_metrics.json`, pass or fail.

## 0. What was known when this protocol was written

For transparency, the following had been looked at before the protocol was frozen:

- The raw BTS tables, for ingestion quality checks only (date coverage, the
  December 2019 row that the source dates `12/2/2019`, agreement of the two TEU
  tables in their overlap).
- Label base rates for `tau` in {0.05, 0.08, 0.10, 0.12, 0.15}, computed on
  data up to **August 2021 only** (the month before the first test block). The
  a-priori round value `tau = 0.10` was kept; its training-period base rate was 0.46.
- General public knowledge that U.S. container ports saw a volume surge in
  2020-2022 followed by a decline. This means the training window is dominated
  by a surge regime and the test window contains a regime change. This is a
  known threat to the models, not something the protocol tries to avoid.

No model had been fitted and no detection, precision, calibration or lead-time
figure had been computed on any test block. This statement cannot be verified
independently from the repository alone (there was no version-control history or
external registration at the time of writing); it is recorded here in good faith.

## 1. Data

| Run | Data | Role |
|-----|------|------|
| Public | BTS monthly TEU for 9 U.S. container ports, Jan 2019 - Aug 2023 (`data/public/`), plus the national monthly average container-vessel dwell time as a feature | Retrospective validation |
| Synthetic | `portwatch.synthetic.generate_synthetic(seed=42)`, 10 ports x 120 months | Pipeline demonstration only - never evidence of real-world skill |

The same protocol is applied to both runs. Synthetic results are reported
separately and labelled as such.

## 2. Label ("elevated congestion pressure")

For port *p* and month *t*:

    pressure_idx[p, t] = TEU[p, t] / mean(TEU[p, t-12 .. t-1])
    elevated[p, t]     = 1  if pressure_idx[p, t] >= 1.10, else 0

The trailing mean requires all 12 prior months to be present. The label is a
**throughput-pressure proxy**: a month in which a port handled at least 10 %
more containers than its own recent monthly average. It is not a direct
measurement of congestion, vessel queues or freight delay (see `limitations.md`).

## 3. Forecast task and features

At the end of month `a` ("as-of"), predict `elevated[p, a + h]` for horizon
`h` = 1 month (primary) and `h` = 2, 3 months (lead-time analysis). All features
use observations dated `<= a` only (list in `methodology.md`). A unit test
(`tests/test_features.py`) enforces this by altering future data and checking
that features do not change.

## 4. Chronological split (walk-forward)

- Test span: the **last 24 target months** of the labelled sample, split into
  4 consecutive blocks of 6 months.
- For each block starting at month `s`, every detector is refitted on rows whose
  target month is `<= s - h`, i.e. only on labels that were already observable
  when the first forecast of the block was issued. Parameters are then frozen
  for the block.
- Test forecasts from the 4 blocks are pooled for the headline metrics;
  per-block metrics are also reported.
- No hyper-parameter, threshold or feature choice is tuned on any test block.
  All hyper-parameters are fixed in code (`model.py`).

For the public data this gives a test span of Sep 2021 - Aug 2023 and, at
`h = 1`, a first training window of Apr 2020 - Aug 2021.

## 5. Detectors compared

| Name | Role | Description |
|------|------|-------------|
| `baseline_seasonal` | **Baseline** | Historical frequency of elevated months by port and calendar month (shrunk towards the all-port monthly rate) |
| `stat_zscore` | Statistical | Rolling z-score of the latest month vs. its trailing 12 months, mapped to a probability by a 1-variable logistic curve fitted on training rows |
| `ml_logistic` | **Primary ML** | L2 logistic regression on 12 standardised features |
| `ml_gbm` | Secondary ML | Gradient boosting (100 trees, depth 2, learning rate 0.05) |

**Alert rule (all detectors):** alert when the forecast probability (risk score)
is `>= 0.40`, i.e. risk level "high" or "critical". The value 0.40 corresponds
to treating a missed elevated month as 1.5 times as costly as a false alert and
was fixed a priori.

## 6. Metrics

Computed on pooled out-of-sample forecasts, unit = one port-month:

- **Detection rate (recall)** = TP / (TP + FN)
- **Precision** = TP / (TP + FP)
- **False alerts per 100 evaluated periods** = 100 x FP / N
- **Brier score** = mean (p - y)^2, and a **reliability table** over the bins
  [0, .2), [.2, .4), [.4, .6), [.6, .8), [.8, 1]
- **Brier skill score** of the primary model vs. the baseline, with a 95 %
  interval from a bootstrap over test months (2000 resamples, seed 42) -
  reported for context; criteria are judged on point estimates.
- **Warning lead time**: an *onset* is an elevated port-month whose previous
  month was not elevated. Its lead time is the number of consecutive horizons
  h = 1, 2, 3 at which the horizon-h forecast alerted for the onset month
  (0 = not warned one month ahead). Reported: share of onsets warned at least
  1 month ahead, mean and median lead, distribution.

## 7. Acceptance criteria (predefined)

Evaluated at `h = 1` on the pooled test forecasts, primary ML model = `ml_logistic`.

| ID | Criterion |
|----|-----------|
| AC0 | Evidence sufficiency: at least 20 elevated and 20 non-elevated test port-months. If AC0 fails the overall verdict is INCONCLUSIVE. |
| AC1 | Brier score of the primary ML model is lower than that of the seasonal baseline. |
| AC2 | Recall of the primary ML model is >= 0.60 and >= the baseline's recall. |
| AC3 | Precision of the primary ML model is >= 0.50 and >= the baseline's precision. |
| AC4 | The primary ML model raises <= 15 false alerts per 100 evaluated port-months. |
| AC5 | At least 50 % of episode onsets are alerted at least 1 month ahead. |
| AC6 | (Secondary, does not affect the verdict) Brier score of the z-score detector is lower than the baseline's. |

Overall verdict: **PASS** only if AC0-AC5 all pass; **FAIL** if AC0 passes and
any of AC1-AC5 fails; **INCONCLUSIVE** if AC0 fails. If a model raises no alert,
its precision is undefined and AC3 fails. If the baseline raises no alert or
detects nothing, the "`>=` baseline" parts of AC2/AC3 are treated as met.

## 8. Sensitivity check

Because the 2019 values of one port series (Seattle-Tacoma) are level-adjusted
during ingestion, the headline metrics are also recomputed with that port
excluded. This check is informational and does not affect the verdict.

## 9. Deviations

Any deviation from this protocol must be listed in the validation report.
None were planned at the time of writing.
