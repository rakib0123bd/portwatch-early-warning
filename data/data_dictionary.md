# Data dictionary

## Canonical table (all pipeline inputs)

Files: `data/public/bts_port_teu_monthly.csv` (public),
`data/sample/synthetic_port_throughput.csv` (synthetic). One row per port and month.

| Column | Type | Description |
|---|---|---|
| `port_code` | string | UN/LOCODE of the port (e.g. `USLAX`). In the public data `USSEA` is the combined Seattle-Tacoma (Northwest Seaport Alliance) series. |
| `port_name` | string | Display name. |
| `period` | date `YYYY-MM-01` | Calendar month (first day). |
| `teu` | number | Twenty-foot equivalent units handled in the month (loaded and empty, as reported by the source). Missing months are empty, never interpolated. |
| `natl_dwell_hours` | number | National monthly average container-vessel dwell time in hours for the top 25 U.S. container ports. The same value on every port row of a month. Empty where the source has no value. |
| `teu_adjusted` | boolean | `True` where `teu` was rescaled during ingestion to remove a level difference between source tables (public data: Seattle-Tacoma, 2019 only). |
| `source` | string | Origin of the row. Starts with `public:` for BTS data and `synthetic:` for generated data. Drives the `data_label` shown in every output. |

## Derived columns (computed in `portwatch.features`)

| Column | Description |
|---|---|
| `trail_mean` | Mean TEU of the 12 months before the row's month. |
| `pressure_idx` | `teu / trail_mean`. |
| `zscore` | `(teu - trail_mean) / std` of the same 12 months. |
| `elevated` | Label: 1 if `pressure_idx >= 1.10`, else 0; empty in the first 12 months. |
| `as_of`, `target_period`, `y` | Feature date, forecast month and its label in the modelling frame. |

Feature definitions: `docs/methodology.md`, section 3.

## Raw public files (`data/public/raw/`)

Unmodified CSV responses from data.bts.gov; see `data/public/PROVENANCE.md`.

| File | Columns |
|---|---|
| `bts_teu_select_ports_iahn-a7j4.csv` | `unnamed_column` (month), one TEU column per port, `total` |
| `bts_monthly_teu_rd72-aq8r.csv` | `port` (month as `m/d/yyyy`), one TEU column per port |
| `bts_container_vessel_dwell_nfsh-p62e.csv` | `month`, `year`, `hours`, `quarter`, `q_year`, `month_year` |

## Export document

`port_risk.json`: see `docs/implementation_guide.md`, section 4.
