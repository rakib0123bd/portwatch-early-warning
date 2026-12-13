"""Label definition and leakage-free feature construction.

Timeline for one model row with forecast horizon ``h`` months:

    as_of (last month whose data is used)  --->  target_period = as_of + h

Every feature is computed from observations dated ``<= as_of``.  The label
``y`` is the elevated-pressure flag of ``target_period``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from portwatch.config import ELEVATED_TAU
from portwatch.detectors import trailing_stats

CORE_FEATURES = ["pressure_idx", "pressure_idx_lag1", "pressure_idx_lag2"]
FEATURES = CORE_FEATURES + [
    "mom_growth", "yoy_growth", "zscore", "elevated_now", "network_pressure",
    "natl_dwell_hours", "natl_dwell_chg3", "target_month_sin", "target_month_cos",
]


def add_pressure_and_label(df: pd.DataFrame, tau: float = ELEVATED_TAU) -> pd.DataFrame:
    """Add ``trail_mean``, ``pressure_idx``, ``zscore`` and the ``elevated`` label.

    ``pressure_idx[t] = teu[t] / mean(teu[t-12 .. t-1])`` and
    ``elevated[t] = 1`` when ``pressure_idx[t] >= 1 + tau``.  The reference
    window ends at ``t-1``, so the label of month ``t`` never depends on data
    after ``t``.  ``df`` must be on a gap-free monthly grid per port.
    """
    out = df.sort_values(["port_code", "period"]).reset_index(drop=True)
    stats = [trailing_stats(s) for _, s in out.groupby("port_code", sort=False)["teu"]]
    out["trail_mean"] = pd.concat([m for m, _ in stats])
    trail_std = pd.concat([s for _, s in stats])
    out["pressure_idx"] = out["teu"] / out["trail_mean"]
    out["zscore"] = (out["teu"] - out["trail_mean"]) / trail_std.where(trail_std > 0)
    out["elevated"] = np.where(
        out["pressure_idx"].notna(), (out["pressure_idx"] >= 1.0 + tau).astype(float), np.nan
    )
    return out


def build_feature_frame(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Return one row per (port, as_of) with features, ``target_period`` and ``y``.

    Rows whose target lies beyond the available data have ``y = NaN``; these are
    the rows scored for live alerts.  Rows lacking a core feature are dropped.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1 (features may only use past periods)")
    lab = add_pressure_and_label(df)
    by_port = lab.groupby("port_code", sort=False)

    f = lab[["port_code", "port_name", "period", "teu", "pressure_idx", "zscore"]].copy()
    f["pressure_idx_lag1"] = by_port["pressure_idx"].shift(1)
    f["pressure_idx_lag2"] = by_port["pressure_idx"].shift(2)
    f["mom_growth"] = lab["teu"] / by_port["teu"].shift(1) - 1.0
    f["yoy_growth"] = lab["teu"] / by_port["teu"].shift(12) - 1.0
    f["elevated_now"] = lab["elevated"]
    f["network_pressure"] = lab.groupby("period")["pressure_idx"].transform("mean")
    dwell = by_port["natl_dwell_hours"].ffill(limit=3)  # carry last known value forward only
    f["natl_dwell_hours"] = dwell
    f["natl_dwell_chg3"] = dwell - dwell.groupby(lab["port_code"], sort=False).shift(3)

    f = f.rename(columns={"period": "as_of"})
    f["target_period"] = f["as_of"] + pd.DateOffset(months=horizon)
    angle = 2 * np.pi * f["target_period"].dt.month / 12.0
    f["target_month_sin"] = np.sin(angle)
    f["target_month_cos"] = np.cos(angle)

    target = lab[["port_code", "period", "elevated"]].rename(
        columns={"period": "target_period", "elevated": "y"}
    )
    f = f.merge(target, on=["port_code", "target_period"], how="left")
    f = f.dropna(subset=CORE_FEATURES).reset_index(drop=True)
    f["horizon"] = horizon
    return f


def modeling_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows with an observed label (usable for training / evaluation)."""
    return features[features["y"].notna()].reset_index(drop=True)
