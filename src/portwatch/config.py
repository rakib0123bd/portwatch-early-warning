"""Fixed parameters of the PortWatch pipeline.

Everything that influences labels, alerts or the validation protocol lives here
so that it is visible in one place and cannot drift between modules.  The
values are part of the pre-registered protocol in ``docs/validation_protocol.md``
and must not be tuned on test periods.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- label definition -------------------------------------------------------
TRAIL_WINDOW = 12          # months in the trailing reference window
TRAIL_MIN_PERIODS = 12     # the reference window must be a complete year
ELEVATED_TAU = 0.10        # "elevated" = TEU >= (1 + tau) x trailing-12-month mean

# --- risk score -> level / alert -------------------------------------------
RISK_LEVELS: tuple[tuple[float, str], ...] = (
    (0.70, "critical"),
    (0.40, "high"),
    (0.20, "moderate"),
    (0.00, "low"),
)
ALERT_THRESHOLD = 0.40     # alert when risk level is "high" or "critical"

# --- validation protocol ----------------------------------------------------
N_FOLDS = 4                # walk-forward test blocks
FOLD_MONTHS = 6            # months per test block
HORIZONS = (1, 2, 3)       # forecast horizons in months (1 = primary)
MIN_TRAIN_MONTHS = 12      # refuse to validate with less history than this
BOOTSTRAP_REPS = 2000
SEED = 42

PRIMARY_MODEL = "ml_logistic"
BASELINE_MODEL = "baseline_seasonal"

# --- ports (UN/LOCODE) ------------------------------------------------------
SYNTHETIC_PORTS: dict[str, tuple[str, float]] = {
    # code: (name, typical monthly TEU used by the synthetic generator)
    "USLAX": ("Los Angeles", 800_000),
    "USLGB": ("Long Beach", 700_000),
    "USNYC": ("New York/New Jersey", 650_000),
    "USSAV": ("Savannah", 400_000),
    "USHOU": ("Houston", 270_000),
    "USSEA": ("Seattle", 150_000),
    "USTIW": ("Tacoma", 140_000),
    "USOAK": ("Oakland", 200_000),
    "USCHS": ("Charleston", 210_000),
    "USORF": ("Norfolk (Port of Virginia)", 250_000),
}


def repo_root() -> Path:
    """Repository root (or ``PORTWATCH_HOME`` if set) used to locate bundled data."""
    env = os.environ.get("PORTWATCH_HOME")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def public_raw_dir() -> Path:
    return repo_root() / "data" / "public" / "raw"


def public_csv() -> Path:
    return repo_root() / "data" / "public" / "bts_port_teu_monthly.csv"
