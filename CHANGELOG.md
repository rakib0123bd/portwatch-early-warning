# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
semantic versioning.

## [Unreleased]

Nothing yet.

## [0.1.0] - 2026-12-12

First tagged release.

### Fixed before tagging
- `examples/port_risk.json` (the public-data example export) was excluded from the repository
  by a `.gitignore` rule meant for a local output file, which made one test fail in the first
  CI run. The rule now applies to the repository root only and the file is committed.

### Added before tagging
- Dashboard screenshot in `docs/screenshots/`.

### Initial prototype

### Added
- Ingestion of three public BTS tables (monthly TEU by port, national container-vessel
  dwell time) into a canonical monthly format; snapshot and provenance under `data/public/`.
- Deterministic seeded synthetic data generator and bundled synthetic sample.
- Label (elevated throughput pressure) and 12 leakage-free features.
- Seasonal historical-average baseline, rolling z-score detector, logistic regression
  (primary) and gradient boosting models.
- Port risk score, risk levels, alerts with plain-language drivers.
- Walk-forward retrospective validation: detection rate, precision, false alerts per
  100 periods, Brier score, reliability table, lead time, bootstrap interval,
  predefined acceptance criteria.
- Generated validation report (PDF), metrics (JSON) and summary (Markdown).
- `portwatch.port_risk/v1` JSON export, CLI, Streamlit dashboard, pytest suite.

### Known results
- Public-data validation verdict: FAIL (criteria AC2, AC3 and AC5 not met). See
  `reports/validation_summary.md`.
