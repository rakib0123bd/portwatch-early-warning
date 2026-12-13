# Contributing

Thank you for considering a contribution. PortWatch is an early research
prototype; correctness and honesty of reported results matter more than features.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Ground rules

1. **No leakage.** Features may only use data dated at or before the as-of month.
   `tests/test_features.py` and `tests/test_validation.py` must keep passing; add a
   test for every new feature.
2. **No tuning on test periods.** Changes to the label, features, models, alert
   threshold or acceptance criteria require an update to
   `docs/validation_protocol.md` (new version number, dated, with the reason)
   *before* the validation is re-run. Record deviations in the report.
3. **Generated numbers only.** Figures in `README.md`, `docs/` and `reports/` must
   come from `scripts/build_validation_report.py`. Do not edit the README results
   block or anything under `reports/` by hand. Report failed criteria as they are.
4. **Label the data.** Anything that is not real public data must carry a `source`
   value starting with `synthetic`. Never describe synthetic results as validation.
5. **Document data.** New public sources need an entry in
   `data/public/PROVENANCE.md` (URL, dataset id, retrieval date, licence) and in
   `data/data_dictionary.md`.
6. **No invented evidence.** Do not add reviews, user feedback, adoption figures,
   DOIs or screenshots that do not exist.

## Pull requests

- Keep changes focused; include tests; run `pytest` locally.
- Use type hints and keep functions small and readable.
- Describe what changed, why, and whether validation results changed.

## Reporting issues

Open an issue at
`https://github.com/rakib0123bd/portwatch-early-warning/issues` with the
command you ran, the data used (`public`, `synthetic` or your own) and the full
error output.
