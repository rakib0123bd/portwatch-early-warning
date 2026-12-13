from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portwatch import config
from portwatch.ingest import (
    CANONICAL_COLUMNS, data_label, load_bts_snapshot, load_canonical_csv, load_dataset,
    save_canonical_csv, to_monthly_grid,
)
from portwatch.synthetic import generate_synthetic


def test_synthetic_generator_is_deterministic():
    a, b = generate_synthetic(seed=7), generate_synthetic(seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a["teu"].equals(generate_synthetic(seed=8)["teu"])


def test_synthetic_shape_and_label():
    df = generate_synthetic(n_months=36)
    assert list(df.columns) == CANONICAL_COLUMNS
    assert df["port_code"].nunique() == 10 and len(df) == 360
    assert (df["teu"] > 0).all()
    assert data_label(df) == "synthetic"


def test_bundled_sample_matches_generator():
    sample = load_canonical_csv(config.repo_root() / "data" / "sample" / "synthetic_port_throughput.csv")
    expected = to_monthly_grid(generate_synthetic())
    pd.testing.assert_frame_equal(sample, expected, check_dtype=False)
    assert data_label(sample) == "synthetic"


def test_monthly_grid_inserts_gaps_without_interpolating():
    df = pd.DataFrame(
        {"port_code": "USLAX", "port_name": "Los Angeles",
         "period": ["2021-01-01", "2021-02-15", "2021-04-01"], "teu": [10.0, 20.0, 40.0]}
    )
    out = to_monthly_grid(df)
    assert out["period"].dt.strftime("%Y-%m").tolist() == ["2021-01", "2021-02", "2021-03", "2021-04"]
    assert np.isnan(out.loc[2, "teu"]) and out.loc[1, "teu"] == 20.0
    assert not out["teu_adjusted"].any()


def test_monthly_grid_rejects_duplicates_and_negatives():
    base = {"port_code": "USLAX", "port_name": "LA"}
    with pytest.raises(ValueError, match="duplicate"):
        to_monthly_grid(pd.DataFrame({**base, "period": ["2021-01-01", "2021-01-20"], "teu": [1, 2]}))
    with pytest.raises(ValueError, match="negative"):
        to_monthly_grid(pd.DataFrame({**base, "period": ["2021-01-01"], "teu": [-5]}))
    with pytest.raises(ValueError, match="missing required"):
        to_monthly_grid(pd.DataFrame({"port_code": ["USLAX"], "teu": [1]}))


def test_csv_round_trip(tmp_path, synthetic_df):
    path = tmp_path / "x.csv"
    save_canonical_csv(synthetic_df, path)
    pd.testing.assert_frame_equal(load_canonical_csv(path), synthetic_df, check_dtype=False)


def _write_raw(raw, sea_tac_scale: float) -> None:
    """Tiny files in the three BTS source formats (values are made up for the test)."""
    old_cols = ["charleston_sc", "houston_tx", "long_beach_ca", "los_angeles_ca",
                "nwsa_seattle_tacoma_wa", "oakland_ca", "port_of_ny_nj", "port_of_virginia_va",
                "savannah_ga"]
    new_cols = ["charleston", "houston", "long_beach", "los_angeles", "ny_nj", "oakland",
                "port_of_va", "savannah", "sea_tac"]
    old_dates = ["11/1/2019", "12/2/2019", "1/1/2020", "2/1/2020"]  # note the 12/2 quirk
    old = pd.DataFrame({c: [100.0, 110.0, 120.0, 130.0] for c in old_cols})
    old.insert(0, "port", old_dates)
    new = pd.DataFrame({c: [120.0, 130.0, 140.0] for c in new_cols})
    new["sea_tac"] = [120.0 * sea_tac_scale, 130.0 * sea_tac_scale, 77.0]
    new.insert(0, "unnamed_column", ["2020-01-01T00:00:00.000", "2020-02-01T00:00:00.000",
                                     "2020-03-01T00:00:00.000"])
    new["total"] = 0
    dwell = pd.DataFrame({"month_year": ["2019-11-01T00:00:00.000", "2019-12-01T00:00:00.000",
                                         "2020-01-01T00:00:00.000"], "hours": [27, 28, 29]})
    old.to_csv(raw / "bts_monthly_teu_rd72-aq8r.csv", index=False)
    new.to_csv(raw / "bts_teu_select_ports_iahn-a7j4.csv", index=False)
    dwell.to_csv(raw / "bts_container_vessel_dwell_nfsh-p62e.csv", index=False)


def test_bts_loader_splices_and_flags_level_adjustment(tmp_path):
    _write_raw(tmp_path, sea_tac_scale=0.8)
    df = load_bts_snapshot(tmp_path)
    assert df["port_code"].nunique() == 9 and "USTIW" not in set(df["port_code"])
    assert df["period"].dt.strftime("%Y-%m").unique().tolist() == [
        "2019-11", "2019-12", "2020-01", "2020-02", "2020-03"]
    lax = df[df["port_code"] == "USLAX"].set_index("period")
    assert lax["teu"].tolist() == [100.0, 110.0, 120.0, 130.0, 140.0]   # old 2019 + new 2020
    assert not lax["teu_adjusted"].any()
    assert lax.loc["2019-12-01", "natl_dwell_hours"] == 28              # 12/2/2019 -> December
    assert np.isnan(lax.loc["2020-03-01", "natl_dwell_hours"])
    sea = df[df["port_code"] == "USSEA"].set_index("period")
    assert sea["teu"].tolist() == [80.0, 88.0, 96.0, 104.0, 77.0]       # 2019 scaled by 0.8
    assert sea["teu_adjusted"].tolist() == [True, True, False, False, False]
    assert data_label(df) == "public"


def test_public_snapshot_contents(public_df):
    assert public_df["port_code"].nunique() == 9
    assert public_df["period"].min() == pd.Timestamp("2019-01-01")
    assert public_df["period"].max() == pd.Timestamp("2023-08-01")
    assert public_df["teu"].notna().all() and len(public_df) == 9 * 56
    la = public_df[(public_df["port_code"] == "USLAX") & (public_df["period"] == "2019-01-01")]
    assert la["teu"].item() == 852450.0                                 # value in the BTS table
    assert set(public_df.loc[public_df["teu_adjusted"], "port_code"]) == {"USSEA"}
    assert data_label(public_df) == "public"


def test_load_dataset_synthetic():
    df, label = load_dataset("synthetic")
    assert label == "synthetic" and len(df) == 1200
