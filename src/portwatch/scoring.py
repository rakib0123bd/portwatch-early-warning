"""Port-level risk score in [0, 1], risk level and plain-language drivers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portwatch import config
from portwatch.features import build_feature_frame, modeling_rows
from portwatch.model import MLDetector

MAX_DRIVERS = 3


def risk_level(score: float) -> str:
    """Map a risk score in [0, 1] to low / moderate / high / critical."""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"risk score must be in [0, 1], got {score}")
    for lower, name in config.RISK_LEVELS:
        if score >= lower:
            return name
    return "low"


def _driver_text(feature: str, row: pd.Series) -> str:
    """Short human-readable description of one feature value."""
    pct = lambda v: f"{100 * v:+.0f}%"  # noqa: E731
    texts = {
        "pressure_idx": f"Latest month throughput {pct(row['pressure_idx'] - 1)} vs trailing 12-month average",
        "pressure_idx_lag1": f"Prior month throughput {pct(row['pressure_idx_lag1'] - 1)} vs its trailing average",
        "pressure_idx_lag2": f"Throughput two months ago {pct(row['pressure_idx_lag2'] - 1)} vs its trailing average",
        "mom_growth": f"Month-over-month throughput change {pct(row['mom_growth'])}",
        "yoy_growth": f"Year-over-year throughput change {pct(row['yoy_growth'])}",
        "zscore": f"Latest month z-score {row['zscore']:+.1f} vs trailing 12 months",
        "elevated_now": "Latest observed month already elevated" if row["elevated_now"] == 1
        else "Latest observed month not elevated",
        "network_pressure": f"Network-wide throughput {pct(row['network_pressure'] - 1)} vs trailing average",
        "natl_dwell_hours": f"National container-vessel dwell {row['natl_dwell_hours']:.0f} h",
        "natl_dwell_chg3": f"National dwell changed {row['natl_dwell_chg3']:+.0f} h over 3 months",
        "target_month_sin": f"Seasonal pattern for {row['target_period']:%B}",
        "target_month_cos": f"Seasonal pattern for {row['target_period']:%B}",
    }
    return texts[feature]


def top_drivers(contrib: pd.Series, row: pd.Series, max_drivers: int = MAX_DRIVERS) -> list[str]:
    """Texts for the features pushing the score up the most (largest positive log-odds)."""
    drivers: list[str] = []
    for feature, value in contrib.sort_values(ascending=False).items():
        if value <= 0 or len(drivers) >= max_drivers:
            break
        if pd.isna(row[feature]):
            continue
        text = _driver_text(feature, row)
        if text not in drivers:
            drivers.append(text)
    return drivers or ["No feature is pushing risk above the historical average"]


def fit_primary_model(df: pd.DataFrame, horizon: int = 1) -> tuple[MLDetector, pd.DataFrame]:
    """Fit the primary (logistic) model on every labelled row; return it with the feature frame."""
    feats = build_feature_frame(df, horizon=horizon)
    return MLDetector("logistic").fit(modeling_rows(feats)), feats


def score_next_period(
    df: pd.DataFrame, horizon: int = 1, model: MLDetector | None = None
) -> pd.DataFrame:
    """Risk score per port for the first not-yet-observed target period.

    Columns: port_code, port_name, period (target month, Timestamp), as_of,
    risk_score, risk_level, alert, drivers.
    """
    fitted, feats = fit_primary_model(df, horizon)
    model = model or fitted
    live = feats[feats["as_of"] == feats["as_of"].max()].reset_index(drop=True)
    score = np.clip(model.predict_proba(live), 0.0, 1.0)
    contrib = model.contributions(live)
    return pd.DataFrame(
        {
            "port_code": live["port_code"],
            "port_name": live["port_name"],
            "period": live["target_period"],
            "as_of": live["as_of"],
            "risk_score": np.round(score, 4),
            "risk_level": [risk_level(s) for s in score],
            "alert": score >= config.ALERT_THRESHOLD,
            "drivers": [top_drivers(contrib.loc[i], live.loc[i]) for i in live.index],
        }
    ).sort_values("risk_score", ascending=False, ignore_index=True)
