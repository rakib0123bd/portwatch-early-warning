"""Ingestion and preprocessing of port freight data.

Canonical long format used everywhere downstream (one row per port-month):

    port_code, port_name, period, teu, natl_dwell_hours, teu_adjusted, source

See ``data/data_dictionary.md``.  Public data comes from three tables of the
U.S. DOT Bureau of Transportation Statistics (BTS) open-data portal; a snapshot
of the raw CSV responses is stored under ``data/public/raw/``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from portwatch import config
from portwatch.synthetic import generate_synthetic

CANONICAL_COLUMNS = [
    "port_code", "port_name", "period", "teu", "natl_dwell_hours", "teu_adjusted", "source",
]

TEU_2019_FILE = "bts_monthly_teu_rd72-aq8r.csv"       # Jan 2019 - Oct 2022
TEU_2020_FILE = "bts_teu_select_ports_iahn-a7j4.csv"  # Jan 2020 - Aug 2023
DWELL_FILE = "bts_container_vessel_dwell_nfsh-p62e.csv"
PUBLIC_SOURCE = "public:data.bts.gov/iahn-a7j4+rd72-aq8r+nfsh-p62e"

# UN/LOCODE -> (name, column in rd72-aq8r, column in iahn-a7j4).
# BTS reports Seattle and Tacoma jointly (Northwest Seaport Alliance); the
# combined series is carried under USSEA and there is no separate USTIW row.
BTS_PORTS: dict[str, tuple[str, str, str]] = {
    "USLAX": ("Los Angeles", "los_angeles_ca", "los_angeles"),
    "USLGB": ("Long Beach", "long_beach_ca", "long_beach"),
    "USNYC": ("New York/New Jersey", "port_of_ny_nj", "ny_nj"),
    "USSAV": ("Savannah", "savannah_ga", "savannah"),
    "USHOU": ("Houston", "houston_tx", "houston"),
    "USSEA": ("Seattle-Tacoma (NWSA)", "nwsa_seattle_tacoma_wa", "sea_tac"),
    "USOAK": ("Oakland", "oakland_ca", "oakland"),
    "USCHS": ("Charleston", "charleston_sc", "charleston"),
    "USORF": ("Norfolk (Port of Virginia)", "port_of_virginia_va", "port_of_va"),
}
SPLICE_TOLERANCE = 0.05  # max median relative gap before a level adjustment is applied


def to_monthly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a canonical frame and put every port on a gap-free monthly grid.

    Missing months are inserted with ``teu = NaN`` (never interpolated) so that
    lag features always refer to true calendar offsets.
    """
    missing = [c for c in ("port_code", "port_name", "period", "teu") if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out = df.copy()
    out["period"] = pd.to_datetime(out["period"]).dt.to_period("M").dt.to_timestamp()
    out["teu"] = pd.to_numeric(out["teu"], errors="coerce")
    if "natl_dwell_hours" not in out:
        out["natl_dwell_hours"] = float("nan")
    out["natl_dwell_hours"] = pd.to_numeric(out["natl_dwell_hours"], errors="coerce")
    if "teu_adjusted" not in out:
        out["teu_adjusted"] = False
    if "source" not in out:
        out["source"] = "unknown"
    if out.duplicated(["port_code", "period"]).any():
        raise ValueError("duplicate (port_code, period) rows")
    if (out["teu"].dropna() < 0).any():
        raise ValueError("negative TEU values")

    grid = pd.date_range(out["period"].min(), out["period"].max(), freq="MS")
    frames = []
    for code, g in out.groupby("port_code", sort=True):
        g = g.set_index("period").reindex(grid)
        g.index.name = "period"
        g["port_code"] = code
        g["port_name"] = g["port_name"].dropna().iloc[0]
        g["source"] = g["source"].dropna().iloc[0]
        g["teu_adjusted"] = g["teu_adjusted"].astype("boolean").fillna(False).astype(bool)
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)[CANONICAL_COLUMNS]


def load_bts_snapshot(raw_dir: Path | str | None = None) -> pd.DataFrame:
    """Build the canonical frame from the raw BTS snapshot (Jan 2019 - Aug 2023).

    * ``iahn-a7j4`` (Jan 2020 - Aug 2023) is the primary TEU source.
    * ``rd72-aq8r`` supplies 2019 only.  Its December 2019 row is dated
      ``12/2/2019`` in the source; like every row it is assigned to its calendar
      month.  Where the two tables disagree systematically in their overlap
      (median relative gap > 5 %; in the snapshot only the NWSA series does),
      the 2019 values are rescaled by the median overlap ratio and flagged
      ``teu_adjusted = True``.
    * ``nfsh-p62e`` is a NATIONAL monthly average container-vessel dwell time
      (top-25 ports combined); the same value is attached to every port.
    """
    raw = Path(raw_dir) if raw_dir is not None else config.public_raw_dir()
    old = pd.read_csv(raw / TEU_2019_FILE)
    old["period"] = pd.to_datetime(old["port"], format="%m/%d/%Y").dt.to_period("M").dt.to_timestamp()
    old = old.set_index("period")
    new = pd.read_csv(raw / TEU_2020_FILE)
    new["period"] = pd.to_datetime(new["unnamed_column"]).dt.to_period("M").dt.to_timestamp()
    new = new.set_index("period")
    dwell = pd.read_csv(raw / DWELL_FILE)
    dwell["period"] = pd.to_datetime(dwell["month_year"]).dt.to_period("M").dt.to_timestamp()
    dwell = dwell.set_index("period")["hours"].astype(float)

    overlap = old.index.intersection(new.index)
    frames = []
    for code, (name, old_col, new_col) in BTS_PORTS.items():
        ratio = (new.loc[overlap, new_col] / old.loc[overlap, old_col]).median()
        adjust = abs(ratio - 1.0) > SPLICE_TOLERANCE
        early = old.loc[old.index < new.index.min(), old_col].astype(float)
        if adjust:
            early = (early * ratio).round()
        teu = pd.concat([early, new[new_col].astype(float)])
        frames.append(
            pd.DataFrame(
                {
                    "port_code": code,
                    "port_name": name,
                    "period": teu.index,
                    "teu": teu.to_numpy(),
                    "natl_dwell_hours": dwell.reindex(teu.index).to_numpy(),
                    "teu_adjusted": adjust & (teu.index < new.index.min()),
                    "source": PUBLIC_SOURCE,
                }
            )
        )
    return to_monthly_grid(pd.concat(frames, ignore_index=True))


def load_canonical_csv(path: Path | str) -> pd.DataFrame:
    """Load a canonical CSV (as written by :func:`save_canonical_csv`)."""
    return to_monthly_grid(pd.read_csv(path, parse_dates=["period"]))


def save_canonical_csv(df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["period"] = pd.to_datetime(out["period"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, lineterminator="\n")


def data_label(df: pd.DataFrame) -> str:
    """``"synthetic"`` if any row is synthetic, else ``"public"``."""
    is_synth = df["source"].astype(str).str.startswith("synthetic").any()
    return "synthetic" if is_synth else "public"


def load_dataset(data: str = "auto") -> tuple[pd.DataFrame, str]:
    """Resolve ``data`` to ``(canonical frame, data label)``.

    ``data`` may be ``"public"`` (bundled BTS snapshot), ``"synthetic"``
    (generated in memory with the default seed), ``"auto"`` (public if the
    snapshot is present, otherwise synthetic) or a path to a canonical CSV.
    """
    if data == "auto":
        data = "public" if config.public_csv().exists() else "synthetic"
    if data == "synthetic":
        df = to_monthly_grid(generate_synthetic())
    elif data == "public":
        path = config.public_csv()
        df = load_canonical_csv(path) if path.exists() else load_bts_snapshot()
    else:
        df = load_canonical_csv(data)
    return df, data_label(df)
