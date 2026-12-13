from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_series
from portwatch.features import FEATURES, add_pressure_and_label, build_feature_frame, modeling_rows


def test_label_hand_checked():
    # 12 flat months, then +11 % (elevated), then +5 % vs the new trailing mean (not elevated)
    lab = add_pressure_and_label(make_series([100.0] * 12 + [111.0, 105.0]))
    assert lab["elevated"].isna().iloc[:12].all()          # no full reference year yet
    assert lab["pressure_idx"].iloc[12] == pytest.approx(1.11)
    assert lab["elevated"].iloc[12] == 1.0
    assert lab["pressure_idx"].iloc[13] == pytest.approx(105.0 / ((11 * 100 + 111) / 12))
    assert lab["elevated"].iloc[13] == 0.0


def test_label_threshold_is_inclusive_at_ten_percent():
    lab = add_pressure_and_label(make_series([200.0] * 12 + [220.0]))
    assert lab["elevated"].iloc[12] == 1.0


def test_target_is_label_at_as_of_plus_horizon(synthetic_df):
    lab = add_pressure_and_label(synthetic_df).set_index(["port_code", "period"])["elevated"]
    for h in (1, 3):
        feats = modeling_rows(build_feature_frame(synthetic_df, horizon=h))
        assert ((feats["target_period"].dt.to_period("M") - feats["as_of"].dt.to_period("M"))
                .map(lambda d: d.n) == h).all()
        expected = lab.reindex(list(zip(feats["port_code"], feats["target_period"]))).to_numpy()
        np.testing.assert_array_equal(feats["y"].to_numpy(), expected)


def test_no_leakage_future_changes_do_not_alter_features(synthetic_df):
    """Features (and labels) dated <= cutoff must be identical if the future is rewritten."""
    cutoff = pd.Timestamp("2021-06-01")
    tampered = synthetic_df.copy()
    future = tampered["period"] > cutoff
    tampered.loc[future, "teu"] *= 10.0
    tampered.loc[future, "natl_dwell_hours"] += 500.0

    base = build_feature_frame(synthetic_df)
    alt = build_feature_frame(tampered)
    cols = ["port_code", "as_of"] + FEATURES
    pd.testing.assert_frame_equal(
        base.loc[base["as_of"] <= cutoff, cols].reset_index(drop=True),
        alt.loc[alt["as_of"] <= cutoff, cols].reset_index(drop=True),
    )
    # ...and the features after the cutoff DO change, so the test can detect leakage
    assert not np.allclose(base.loc[base["as_of"] > cutoff, "pressure_idx"],
                           alt.loc[alt["as_of"] > cutoff, "pressure_idx"])
    lab_a, lab_b = add_pressure_and_label(synthetic_df), add_pressure_and_label(tampered)
    keep = lab_a["period"] <= cutoff
    pd.testing.assert_series_equal(lab_a.loc[keep, "elevated"], lab_b.loc[keep, "elevated"])


def test_no_leakage_truncation_equivalence(synthetic_df):
    """Features computed on data truncated at the cutoff equal those from the full history."""
    cutoff = pd.Timestamp("2020-12-01")
    full = build_feature_frame(synthetic_df, horizon=2)
    trunc = build_feature_frame(synthetic_df[synthetic_df["period"] <= cutoff], horizon=2)
    cols = ["port_code", "as_of"] + FEATURES
    pd.testing.assert_frame_equal(
        full.loc[full["as_of"] <= cutoff, cols].reset_index(drop=True),
        trunc[cols].reset_index(drop=True),
    )
    assert trunc.loc[trunc["as_of"] == cutoff, "y"].isna().all()   # target not yet observed


def test_feature_values_hand_checked():
    values = [100.0] * 12 + [110.0, 121.0, 121.0]
    f = build_feature_frame(make_series(values)).set_index("as_of")
    row = f.loc["2021-03-01"]                      # as_of = 15th month
    trail = (10 * 100 + 110 + 121) / 12
    assert row["pressure_idx"] == pytest.approx(121 / trail)
    assert row["pressure_idx_lag1"] == pytest.approx(121 / ((11 * 100 + 110) / 12))
    assert row["pressure_idx_lag2"] == pytest.approx(1.10)
    assert row["mom_growth"] == pytest.approx(0.0)
    assert row["yoy_growth"] == pytest.approx(0.21)
    assert row["elevated_now"] == 1.0
    assert row["target_period"] == pd.Timestamp("2021-04-01") and np.isnan(row["y"])


def test_horizon_must_be_positive(synthetic_df):
    with pytest.raises(ValueError):
        build_feature_frame(synthetic_df, horizon=0)
