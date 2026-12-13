# Provenance of the public data snapshot

All files under `data/public/raw/` are unmodified CSV responses from the open-data
portal of the U.S. Department of Transportation, Bureau of Transportation
Statistics (BTS), `https://data.bts.gov` (a Socrata portal). They were downloaded
by `scripts/fetch_bts_data.py`, which sends a generic User-Agent and no personal
information.

- **Retrieved:** 2026-12-12 (local time, UTC-5); `manifest.json` records the UTC
  timestamp `2026-12-13T03:09:23+00:00`.
- **Publisher / attribution:** U.S. DOT, Bureau of Transportation Statistics.
- **Licence:** the portal lists these tables as "Public Domain" /
  "Public Domain U.S. Government" (works of the U.S. Government,
  https://www.usa.gov/government-works).
- **No endorsement:** use of the data does not imply endorsement of PortWatch by
  BTS or U.S. DOT.

| Dataset id | Title on the portal | Landing page | Download URL | Local file | Data rows | SHA-256 |
|---|---|---|---|---|---|---|
| `iahn-a7j4` | 20-Foot Equivalent Units (TEU) Handled by Select U.S. Container Ports January 2020 to August 2023 | https://data.bts.gov/d/iahn-a7j4 | `https://data.bts.gov/resource/iahn-a7j4.csv?$limit=50000&$order=unnamed_column` | `raw/bts_teu_select_ports_iahn-a7j4.csv` | 44 | `bcf724b871e0396943673d5f7a0635205f585c821576d1c14b15ad8c92bad9fb` |
| `rd72-aq8r` | Monthly TEU Data | https://data.bts.gov/d/rd72-aq8r | `https://data.bts.gov/resource/rd72-aq8r.csv?$limit=50000&$order=:id` | `raw/bts_monthly_teu_rd72-aq8r.csv` | 46 | `54ef792dfde27f8e89d19b6d36e234b69e90d6d653fd8cd872bec8d3f530084a` |
| `nfsh-p62e` | Monthly Average Container Vessel Dwell Times at the Top 25 U.S. Container Ports January 2019 to June 2023 | https://data.bts.gov/d/nfsh-p62e | `https://data.bts.gov/resource/nfsh-p62e.csv?$limit=50000&$order=month_year` | `raw/bts_container_vessel_dwell_nfsh-p62e.csv` | 54 | `85cfae7dae883b518cbc5dce209da93185b514f77e937c2d11a8abb46d6d9f33` |

The datasets were located with the portal's catalog search API
(`https://data.bts.gov/api/catalog/v1?q=port%20TEU` and
`...?q=container%20vessel%20dwell`). They belong to the BTS Port Performance
Freight Statistics Program pages on the portal.

## Derived file

`bts_port_teu_monthly.csv` is produced from the raw files by
`python -m portwatch ingest` (`portwatch.ingest.load_bts_snapshot`). Processing
steps, all documented in `docs/methodology.md`:

1. TEU for 2019 from `rd72-aq8r`; TEU for Jan 2020 - Aug 2023 from `iahn-a7j4`.
2. The 2019 Seattle-Tacoma values are multiplied by the median ratio of the two
   tables in their overlap and flagged `teu_adjusted = True` (the tables use
   different definitions for that series).
3. The row dated `12/2/2019` in `rd72-aq8r` is treated as December 2019.
4. The national dwell-time value of each month is attached to every port row.

## What this data is not

- It is not a measurement of port congestion or shipment delay at port level; the
  TEU series measure throughput and the dwell series is a national average.
- It is not current: coverage ends in August 2023 (dwell: June 2023).
- It is a point-in-time copy; BTS may revise the tables. Re-running the fetch
  script may produce different files and therefore different results.

## Other sources

The Freight Analysis Framework (FAF) and NOAA weather data are **not** included
in this snapshot and are not used anywhere in PortWatch v0.1.0.
