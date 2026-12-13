"""Deterministic synthetic port-throughput generator.

The generator exists so that the whole pipeline (features, models, validation,
dashboard, tests) can run offline and reproducibly.  Its output is NOT real
data and results obtained on it say nothing about real-world predictive skill.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from portwatch.config import SEED, SYNTHETIC_PORTS

SYNTHETIC_SOURCE = "synthetic:portwatch.synthetic"


def generate_synthetic(
    n_months: int = 120, start: str = "2015-01", seed: int = SEED
) -> pd.DataFrame:
    """Return a canonical long-format frame of synthetic monthly TEU by port.

    Components (all multiplicative on a log scale):
    * 2 %/year trend and a shared seasonal profile peaking in late summer;
    * a network-wide demand state: AR(1) noise plus occasional multi-month
      "surge" regimes during which demand ramps up and then decays;
    * port-specific AR(1) noise.

    A national dwell-time series (hours) rises with the network demand state.
    """
    rng = np.random.default_rng(seed)
    periods = pd.date_range(pd.Timestamp(start), periods=n_months, freq="MS")
    t = np.arange(n_months)
    month = periods.month.to_numpy()
    season = 0.07 * np.sin(2 * np.pi * (month - 6) / 12.0)  # peak ~September
    trend = np.log(1.02) * t / 12.0

    # network-wide demand state with surge regimes
    network = np.zeros(n_months)
    surge_left, level = 0, 0.0
    for i in range(1, n_months):
        if surge_left == 0 and rng.random() < 0.035:
            surge_left = int(rng.integers(5, 12))
        if surge_left > 0:
            level += 0.035
            surge_left -= 1
        else:
            level *= 0.80
        network[i] = level + 0.6 * (network[i - 1] - level) + rng.normal(0, 0.02)

    dwell = 28.0 + 22.0 * np.clip(network, 0, None) + rng.normal(0, 0.8, n_months)

    frames = []
    for code, (name, base) in SYNTHETIC_PORTS.items():
        noise = np.zeros(n_months)
        for i in range(1, n_months):
            noise[i] = 0.5 * noise[i - 1] + rng.normal(0, 0.035)
        sensitivity = rng.uniform(0.7, 1.3)
        amp = rng.uniform(0.7, 1.3)
        teu = base * np.exp(trend + amp * season + sensitivity * network + noise)
        frames.append(
            pd.DataFrame(
                {
                    "port_code": code,
                    "port_name": name,
                    "period": periods,
                    "teu": np.round(teu).astype(float),
                    "natl_dwell_hours": np.round(dwell, 1),
                    "teu_adjusted": False,
                    "source": SYNTHETIC_SOURCE,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
