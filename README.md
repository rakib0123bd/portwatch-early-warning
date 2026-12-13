# PortWatch - Predictive Port Congestion and Freight Delay Early-Warning System

PortWatch is an open-source, transparent early-warning prototype that flags
elevated container-port throughput pressure one to three months ahead, using
publicly available U.S. transportation data. It ships with a strictly
chronological retrospective validation that compares every detector against a
historical-average baseline.

> **Status: research prototype (v0.1.0), not an operational service.**
> On real public data (BTS, 9 ports, Jan 2019 - Aug 2023) the retrospective
> validation **did not meet its predefined acceptance criteria** (overall verdict
> FAIL: 3 of 6 primary criteria failed). The numbers are below and in
> [`reports/validation_report.pdf`](reports/validation_report.pdf). The label is a
> throughput proxy, not a direct measure of congestion or delay.

PortWatch is one of five sibling repositories of an *Open-Source Logistics
Intelligence and Supply Chain Resilience Framework for U.S. Manufacturers*
(`freightcost-guard`, `erp-tms-bridge`, `inventory-shield`, `supplychain360-open`,
and this one). It is not affiliated with the IMF's similarly named PortWatch platform.

## Problem statement

When a major container port becomes congested, inbound components and outbound
finished goods are delayed, and the manufacturers who depend on that gateway learn
about it late - usually when their own shipments slip. Large shippers can buy
commercial visibility platforms and carry buffer stock. Small and mid-size U.S.
manufacturers often cannot: they tend to have thinner inventories, fewer
alternative suppliers and routings, and no analytics staff watching port
statistics.

The U.S. Department of Transportation publishes port-performance statistics that
are free to use, but they are raw tables, not warnings. PortWatch asks a narrow,
testable question: **using only public data available at the end of a month, can a
simple and inspectable model give a useful advance signal that a port will be
under elevated throughput pressure in the following months - and does it do
better than just assuming the usual seasonal pattern?**

The relevance argument above is the project's motivation, not a measured outcome.
PortWatch has no users yet and no evidence of operational impact.

## What it does

```
BTS public tables / synthetic generator
        |  ingest.py            canonical monthly table (port x month)
        v
  features.py                   label + 12 leakage-free features (past months only)
        |
        +--> baseline.py        historical-average seasonal baseline
        +--> detectors.py       rolling z-score statistical detector
        +--> model.py           logistic regression (primary), gradient boosting
        v
  scoring.py / alerts.py        risk score in [0,1], level, alert, drivers
        |
        +--> validation.py      walk-forward retrospective validation
        +--> export.py          port_risk.json for downstream systems
        +--> app/streamlit_app.py   dashboard
```

- **Label.** A port-month is *elevated* when its TEU throughput is at least 10 %
  above the port's own trailing 12-month average.
- **Risk score.** Probability (0-1) from the primary model that the next month is
  elevated. Levels: low < 0.20, moderate < 0.40, high < 0.70, critical >= 0.70.
  An alert is raised at high or critical.
- **Drivers.** Up to three plain-language features with the largest positive
  contribution to the logistic model's score (model explanations, not causes).

## Results (generated from the committed run)

The block below is written by `scripts/build_validation_report.py`; a test fails
if it drifts from `reports/validation_metrics.json`.

<!-- results:start -->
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
<!-- results:end -->

How to read this honestly:

- The primary model is **better calibrated** than the seasonal baseline (lower
  Brier score, AC1) and raises **far fewer false alerts** (AC4), but it **misses
  most elevated months** (AC2), most of its alerts are false (AC3), and it warns
  ahead of only a minority of episode onsets (AC5).
- The seasonal baseline detects more elevated months only because it alerts on
  roughly half of all port-months.
- The training months are dominated by the 2020-2021 import surge and the test
  months by the 2022-2023 decline. A model trained in one regime and tested in
  another is a hard, realistic test; these results do not support operational use.
- The same protocol on **synthetic** data (pipeline demonstration only) is reported
  in `reports/validation_summary.md`; it is not evidence about real ports.

## Data sources - what is real

| Source | Used for | Status |
|---|---|---|
| BTS "20-Foot Equivalent Units (TEU) Handled by Select U.S. Container Ports", data.bts.gov dataset `iahn-a7j4` | Monthly TEU by port, Jan 2020 - Aug 2023 | **Integrated** (snapshot in `data/public/raw/`) |
| BTS "Monthly TEU Data", dataset `rd72-aq8r` | Monthly TEU by port for 2019 | **Integrated** |
| BTS "Monthly Average Container Vessel Dwell Times at the Top 25 U.S. Container Ports", dataset `nfsh-p62e` | National average dwell time (one model feature) | **Integrated** |
| Synthetic generator (`portwatch.synthetic`, seed 42) | Offline tests, demo, pipeline check | **Integrated**, clearly labelled synthetic |
| FHWA/BTS Freight Analysis Framework (FAF) | Linking ports to manufacturing regions | Planned - **not integrated** |
| NOAA weather and storm data | Weather disruption features | Planned - **not integrated** |

Retrieval details, licence statements and checksums: [`data/public/PROVENANCE.md`](data/public/PROVENANCE.md).
Ports covered by the public snapshot: USLAX, USLGB, USNYC, USSAV, USHOU, USOAK,
USCHS, USORF and USSEA (BTS reports Seattle and Tacoma jointly as the Northwest
Seaport Alliance; there is no separate USTIW series in the public data).

## Install

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/rakib0123bd/portwatch-early-warning.git
cd portwatch-early-warning
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Quickstart

The commands assume the package is installed (`pip install -e .`). Without
installing, run them from the repository root with `PYTHONPATH=src`.

```bash
python -m portwatch ingest                      # raw BTS snapshot -> data/public/bts_port_teu_monthly.csv
python -m portwatch validate --data public      # walk-forward validation, prints metrics and criteria
python -m portwatch alerts   --data public      # early-warning bulletin for the next month
python -m portwatch train    --data public      # fit and save the primary model, print coefficients
python -m portwatch.export --out port_risk.json # integration file for downstream systems
python scripts/build_validation_report.py       # regenerate reports/ (PDF, JSON, summary)
streamlit run app/streamlit_app.py              # dashboard

python -m portwatch generate --seed 42          # rewrite the synthetic sample
python -m portwatch validate --data synthetic   # same protocol on synthetic data (demo only)
python scripts/fetch_bts_data.py                # optional: re-download the public snapshot (network)
```

`--data` accepts `public`, `synthetic`, `auto` (public if the snapshot is present,
otherwise synthetic) or the path to a CSV in the canonical format described in
[`data/data_dictionary.md`](data/data_dictionary.md).

## Integration export

`python -m portwatch.export --out port_risk.json` writes a
`portwatch.port_risk/v1` document (schema in
[`docs/implementation_guide.md`](docs/implementation_guide.md), example in
[`examples/port_risk.json`](examples/port_risk.json)). The `data_label` field is
`"public"` or `"synthetic"` so that consumers can never mistake demo data for real
data. Because the public snapshot ends in August 2023, the exported period is
`2023-09`: a retrospective score, not a current one.

## Repository layout

```
src/portwatch/    ingest, synthetic, features, baseline, detectors, model, scoring,
                  alerts, validation, export, cli, config
app/              Streamlit dashboard
data/public/      BTS snapshot (raw + canonical CSV) and provenance
data/sample/      small synthetic sample (clearly labelled)
docs/             methodology, validation protocol, limitations, implementation guide
reports/          generated validation report (PDF), metrics (JSON), summary (Markdown)
scripts/          fetch_bts_data.py, build_validation_report.py
tests/            pytest suite (offline)
examples/         example port_risk.json exports
notebooks/        walkthrough notebook (committed without outputs)
```

## Screenshot

![PortWatch dashboard on the public BTS snapshot](docs/screenshots/2026-12-12_dashboard_overview.png)

*Dashboard on the public BTS snapshot, viewed retrospectively (scores are for September 2023). The banner on the page
states the failed validation verdict.*

## Not yet available

These do not exist yet and nothing in this repository should be read as implying otherwise:

- Archived release / DOI (e.g. Zenodo): none.
- Releases: v0.1.0 is tagged and published as a GitHub release (December 2026). It is not archived and has no DOI yet. No package on PyPI.
- Independent technical reviews: none (see [`docs/reviews/README.md`](docs/reviews/README.md)).
- User feedback, adoption or download figures: none.
- Demo video: none. One dashboard screenshot is in [`docs/screenshots/`](docs/screenshots/).
- Docker image: a `Dockerfile` is provided but has not been built or tested.
- CI: GitHub Actions runs the test suite on Ubuntu with Python 3.11 and 3.12. The first run, on 2026-12-13 (UTC), **failed**
  one of 74 tests on both versions: `examples/port_risk.json` was missing from the repository because a
  `.gitignore` rule excluded it. The rule was corrected in the following commit; see the Actions tab for the
  current result.

## Roadmap

1. Replace the throughput proxy with direct congestion measures at port level
   (vessel dwell and time at anchor by port) where public data allows.
2. Extend the public history beyond August 2023 and add more ports.
3. Integrate FAF regional flows and NOAA weather as optional features (neither is
   integrated today).
4. Model real publication lags so that lead times reflect when data is actually available.
5. Re-run the pre-registered protocol on the extended data; seek independent review.
6. Archive a release with a DOI once the above are in place.

## Documentation

- [`docs/methodology.md`](docs/methodology.md) - label, features, models, scoring
- [`docs/validation_protocol.md`](docs/validation_protocol.md) - protocol and acceptance criteria, written before test results
- [`docs/limitations.md`](docs/limitations.md) - what the results do and do not show
- [`docs/implementation_guide.md`](docs/implementation_guide.md) - running it, bringing your own data, export schema

## Citation and licence

See [`CITATION.cff`](CITATION.cff). MIT licence ([`LICENSE`](LICENSE)). The BTS
source tables are U.S. Government works in the public domain.
