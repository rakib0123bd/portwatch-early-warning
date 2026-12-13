# Implementation guide

## 1. Install

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                                             # offline, about one minute
```

Python 3.11 or 3.12. The core package needs numpy, pandas, scikit-learn and
joblib; the dashboard needs streamlit and plotly; the report script needs
reportlab and matplotlib; the fetch script needs requests.

A `Dockerfile` is included (`docker build -t portwatch . && docker run -p 8501:8501 portwatch`).
It has **not been built or tested**.

## 2. Run the pipeline

| Step | Command | Output |
|---|---|---|
| (optional) refresh public snapshot | `python scripts/fetch_bts_data.py` | `data/public/raw/*.csv`, `manifest.json` |
| ingest | `python -m portwatch ingest` | `data/public/bts_port_teu_monthly.csv` |
| validate | `python -m portwatch validate --data public --out metrics.json` | metrics and acceptance criteria |
| train | `python -m portwatch train --data public` | `models/portwatch_logistic.joblib`, coefficients |
| alerts | `python -m portwatch alerts --data public` | text bulletin for the next month |
| export | `python -m portwatch.export --out port_risk.json` | integration JSON |
| report | `python scripts/build_validation_report.py` | `reports/validation_report.pdf`, `validation_metrics.json`, `validation_summary.md`, README results block |
| dashboard | `streamlit run app/streamlit_app.py` | local web app |

Refreshing the snapshot changes the data. After a refresh, re-run ingest and the
report script and review the results again; the committed report describes the
committed snapshot only.

## 3. Bring your own data

Provide a CSV with the columns in `data/data_dictionary.md` (at minimum
`port_code`, `port_name`, `period`, `teu`, and a `source` string) and pass its
path to `--data`. Requirements:

- monthly rows, one per port and month, no duplicates;
- at least 12 months of history before the first label, and enough labelled
  months for the walk-forward split (4 x 6 test months plus 12 training months);
- a `source` value starting with `synthetic` for anything that is not real data.
  The export's `data_label` is `"synthetic"` if any row is synthetic.

Weekly or daily data and direct congestion measures (queue length, dwell by
port) are not supported in v0.1.0.

## 4. Integration contract: `portwatch.port_risk/v1`

```bash
python -m portwatch.export --out port_risk.json [--data auto|public|synthetic|path.csv]
```

```json
{
  "schema": "portwatch.port_risk/v1",
  "generated_at": "2026-12-13T03:23:45+00:00",
  "data_label": "public",
  "ports": [
    {
      "port_code": "USLAX",
      "port_name": "Los Angeles",
      "period": "2023-09",
      "risk_score": 0.3258,
      "risk_level": "moderate",
      "alert": false,
      "drivers": ["National container-vessel dwell 27 h", "..."]
    }
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Always `portwatch.port_risk/v1`. |
| `generated_at` | string | ISO 8601 timestamp (UTC) of the export run. |
| `data_label` | `"public"` or `"synthetic"` | Whether the scores come from real public data or the synthetic generator. Consumers should display this. |
| `ports[].port_code` | string | UN/LOCODE (5 characters), e.g. `USLAX`, `USLGB`, `USNYC`, `USSAV`, `USHOU`, `USSEA`, `USTIW`, `USOAK`, `USCHS`, `USORF`. |
| `ports[].port_name` | string | Display name. |
| `ports[].period` | string `YYYY-MM` | The forecast (target) month: the month after the last month of data. |
| `ports[].risk_score` | number in [0, 1] | Model probability that `period` is an elevated month. |
| `ports[].risk_level` | `low`, `moderate`, `high`, `critical` | Bands at 0.20, 0.40 and 0.70. |
| `ports[].alert` | boolean | `true` when `risk_score >= 0.40`. |
| `ports[].drivers` | array of strings | Up to three short explanations; never empty. |

Notes for consumers:

- No other keys are emitted. `portwatch.export.validate_payload(payload)` checks
  a document against this contract and raises `ValueError` on any violation.
- With the bundled public snapshot, `period` is `2023-09` and the document covers
  9 ports; `USSEA` is the combined Seattle-Tacoma series and `USTIW` is absent.
  With `--data synthetic` it covers 10 ports including `USTIW`.
- `--data auto` (the default) uses the public snapshot when
  `data/public/bts_port_teu_monthly.csv` is present and falls back to synthetic
  data otherwise. Always check `data_label`.
- Treat the scores as experimental; see `limitations.md`.

Committed examples: `examples/port_risk.json` (public) and
`examples/port_risk_synthetic.json` (synthetic).

## 5. Python API

```python
from portwatch.ingest import load_dataset
from portwatch.scoring import score_next_period
from portwatch.validation import run_validation

df, label = load_dataset("public")
scores = score_next_period(df)          # one row per port
result = run_validation(df, label)      # dict, JSON-serialisable
```

## 6. Environment variable

`PORTWATCH_HOME` overrides the directory in which `data/public/` is looked up
(default: the repository root).
