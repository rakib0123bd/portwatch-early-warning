# Methodology

This document describes what PortWatch computes. The validation design is in
[`validation_protocol.md`](validation_protocol.md); caveats are in
[`limitations.md`](limitations.md). All constants are in `src/portwatch/config.py`.

## 1. Data model

Every source is converted to one canonical monthly table (one row per port and
month; see `data/data_dictionary.md`). Ports are identified by UN/LOCODE. Each
port is placed on a gap-free monthly grid; a missing month is kept as missing and
is never interpolated.

### Public data (BTS)

| Table | Dataset id | Content used |
|---|---|---|
| 20-Foot Equivalent Units (TEU) Handled by Select U.S. Container Ports | `iahn-a7j4` | Monthly TEU, 9 ports, Jan 2020 - Aug 2023 (primary source) |
| Monthly TEU Data | `rd72-aq8r` | Monthly TEU, same ports, 2019 only |
| Monthly Average Container Vessel Dwell Times at the Top 25 U.S. Container Ports | `nfsh-p62e` | One national average per month, Jan 2019 - Jun 2023 |

Ingestion decisions (`portwatch.ingest.load_bts_snapshot`):

- The two TEU tables overlap for Jan 2020 - Oct 2022. For eight ports they agree
  (median relative difference 0 %); the newer table is used from 2020 onwards and
  the older table supplies 2019.
- For Seattle-Tacoma (Northwest Seaport Alliance) the two tables differ in every
  overlapping month (median difference about 20 %), which indicates different
  definitions. To avoid an
  artificial level break in January 2020, the twelve 2019 values are multiplied by
  the median overlap ratio (about 0.80) and flagged `teu_adjusted = True`. These
  months are only ever used as history (they precede every training label). The
  validation is repeated without this port as a sensitivity check.
- The December 2019 row of `rd72-aq8r` is dated `12/2/2019` in the source. Like all
  rows it is assigned to its calendar month.
- The dwell-time series is national. The same value is attached to every port. It
  ends in June 2023; the last known value is carried forward for at most 3 months
  (forward fill uses past information only).

### Synthetic data

`portwatch.synthetic.generate_synthetic(seed=42)` produces 10 ports x 120 months
with a trend, a shared seasonal profile, a network-wide demand state with
occasional multi-month surges, and port-specific noise. It exists for offline
tests and demonstration. It was not fitted to real data and results on it are not
evidence about real ports.

## 2. Label: elevated throughput pressure

For port `p` and month `t`:

```
pressure_idx[p, t] = TEU[p, t] / mean(TEU[p, t-12 .. t-1])
elevated[p, t]     = 1 if pressure_idx[p, t] >= 1.10 else 0
```

The reference window must contain all 12 prior months. The label of month `t`
uses data up to `t` only. It is a proxy: it identifies months in which a port
handled materially more volume than its own recent normal. It is not a
measurement of congestion or delay.

## 3. Forecast task and features

At the end of month `a` (the "as-of" month) PortWatch predicts
`elevated[p, a + h]` for horizon `h` in {1, 2, 3} months. All features use data
dated `<= a`:

| Feature | Definition |
|---|---|
| `pressure_idx` | TEU[a] / mean(TEU[a-12..a-1]) |
| `pressure_idx_lag1`, `pressure_idx_lag2` | the same index one and two months earlier |
| `mom_growth` | TEU[a] / TEU[a-1] - 1 |
| `yoy_growth` | TEU[a] / TEU[a-12] - 1 |
| `zscore` | (TEU[a] - mean) / std of the trailing 12 months |
| `elevated_now` | label of month `a` |
| `network_pressure` | mean `pressure_idx` over all ports in month `a` |
| `natl_dwell_hours` | national average container-vessel dwell in month `a` |
| `natl_dwell_chg3` | change of that dwell time over 3 months |
| `target_month_sin`, `target_month_cos` | calendar month of the target (seasonality) |

Rows without the three pressure-index features are dropped; other missing
values are imputed with the training median inside the model pipeline.

## 4. Detectors

| Detector | Definition |
|---|---|
| **Seasonal baseline** (`baseline_seasonal`) | Historical frequency of elevated months for the port and calendar month, shrunk towards the all-port frequency for that month with 2 pseudo-observations. Uses nothing but the calendar. |
| **Z-score detector** (`stat_zscore`) | The `zscore` feature mapped to a probability with a one-variable logistic curve fitted on training rows. |
| **Logistic regression** (`ml_logistic`, primary) | Median imputation, standardisation, L2-regularised logistic regression (scikit-learn defaults, C = 1) on the 12 features. |
| **Gradient boosting** (`ml_gbm`, secondary) | Median imputation, 100 trees of depth 2, learning rate 0.05, fixed seed. |

No hyper-parameter is tuned. If a training set contains a single class, a
detector falls back to a constant Laplace-smoothed rate.

## 5. Risk score, level, alert, drivers

- `risk_score` = primary-model probability for the next unobserved month.
- `risk_level`: low [0, 0.20), moderate [0.20, 0.40), high [0.40, 0.70), critical [0.70, 1].
- `alert` = `risk_score >= 0.40`.
- `drivers`: for the logistic model, each feature's contribution to the log-odds
  is coefficient x standardised value. The (up to) three largest positive
  contributions are rendered as short sentences. They describe why the model's
  score is above that of an average training month. They are not causal claims,
  and a driver can look counter-intuitive when its coefficient is negative (for
  example a low year-over-year change raising the score).

## 6. Validation metrics

Defined in the protocol: detection rate (recall), precision, false alerts per 100
evaluated port-months, Brier score with reliability table, Brier skill score vs.
the baseline with a bootstrap interval, and warning lead time over episode onsets.
