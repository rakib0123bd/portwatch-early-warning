# Limitations

Read this before using any PortWatch output.

## What the validation showed

On the public BTS data the walk-forward validation returned an overall **FAIL**
against the criteria fixed in `validation_protocol.md`. The primary model was
better calibrated than the seasonal baseline and raised fewer false alerts, but
its detection rate, precision and onset warning rate were below the required
levels. Current figures are in `reports/validation_summary.md`. PortWatch
therefore has **no demonstrated operational predictive value** at this stage.

## The label is a proxy

- "Elevated" means monthly TEU throughput at least 10 % above the port's trailing
  12-month average. Throughput measures containers handled, not waiting time.
- A congested port can show flat or falling throughput (it is capacity
  constrained), and a port can handle a high volume smoothly. The label can
  therefore both miss real congestion and flag months without congestion.
- PortWatch does not measure or predict shipment-level freight delay. The word
  "delay" in the project name describes the motivation, not a validated output.
- The 10 % threshold and the 12-month window are conventions chosen a priori, not
  values derived from observed congestion.

## Data

- **Coverage:** 9 port series, 56 months (Jan 2019 - Aug 2023). After the history
  needed for features, 41 months are usable and 24 are test months.
- **Not current:** the snapshot ends in August 2023. Scores and exports based on
  it are retrospective. They say nothing about present conditions.
- **Aggregation:** Seattle and Tacoma are a single combined series; there is no
  terminal-level, vessel-level or commodity-level detail.
- **National dwell feature:** the only congestion-related input is one national
  monthly average for the top 25 container ports, not a port-level measurement.
- **Level adjustment:** the 2019 Seattle-Tacoma values are rescaled during
  ingestion because the two source tables use different definitions (flagged
  `teu_adjusted`).
- **Publication lag ignored:** forecasts assume that a month's data is available
  at month end. Official statistics are published later, so real lead times would
  be shorter than those reported.
- **Source revisions:** BTS may revise or withdraw tables; the snapshot is a copy
  retrieved on one date (see `data/public/PROVENANCE.md`).

## Statistics

- The pooled test set contains few elevated port-months, so every rate has a wide
  uncertainty. Only the Brier skill score has a reported interval; other metrics
  are point estimates.
- Port-months in the same month are strongly correlated (a national surge lifts
  all ports), so the effective sample size is smaller than the row count.
- Training windows cover the 2020-2021 surge; test windows cover the 2022-2023
  decline. Performance under other regimes is unknown.
- In the test span high forecast probabilities were over-confident for every
  detector (see the reliability tables in the report).
- One label definition, one alert threshold and one protocol were evaluated.
  Nothing was tuned on test data, but nothing was explored either.

## Process

- The protocol was written before test-period results were computed, but it was
  not registered with a third party and there was no version-control history at
  the time, so this cannot be verified independently.
- No independent technical review or replication has taken place.
- The `Dockerfile` has not been built. During development, tests were run on
  Windows with Python 3.12 only. The GitHub Actions workflow (Ubuntu, Python
  3.11 and 3.12) first ran on 2026-12-13 (UTC) and failed one test because an example
  file was excluded by `.gitignore`; that was corrected in the next commit.

## Synthetic data

The synthetic generator was not calibrated to real ports. Results on synthetic
data demonstrate that the pipeline runs; they must never be presented as
validation of real-world predictive performance.

## Not for operational decisions

Do not use PortWatch as the sole basis for routing, purchasing, inventory or
staffing decisions.
