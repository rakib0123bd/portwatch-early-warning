from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_series
from portwatch.baseline import SeasonalBaseline, seasonal_expected_teu
from portwatch.detectors import ZScoreDetector, rolling_zscore
from portwatch.features import FEATURES, build_feature_frame, modeling_rows
from portwatch.model import MLDetector, load_model, make_detectors, save_model
from portwatch.scoring import risk_level, score_next_period


def test_rolling_zscore_hand_checked():
    s = pd.Series(list(range(1, 13)) + [20.0])
    z = rolling_zscore(s)
    assert z.iloc[:12].isna().all()
    # prior window 1..12: mean 6.5, sample std sqrt(13)
    assert z.iloc[12] == pytest.approx((20 - 6.5) / np.sqrt(13))


def test_seasonal_baseline_hand_checked():
    train = pd.DataFrame({
        "port_code": ["USLAX"] * 3,
        "target_period": pd.to_datetime(["2020-01-01", "2021-01-01", "2021-02-01"]),
        "y": [1.0, 1.0, 0.0],
    })
    model = SeasonalBaseline(shrinkage=2.0).fit(train)
    query = pd.DataFrame({
        "port_code": ["USLAX", "USLAX", "USLAX", "USNYC"],
        "target_period": pd.to_datetime(["2022-01-01", "2022-02-01", "2022-03-01", "2022-01-01"]),
    })
    p = model.predict_proba(query)
    p_global = 2 / 3
    p_jan = (2 + p_global) / 3
    p_feb = (0 + p_global) / 2
    assert p[0] == pytest.approx((2 + 2 * p_jan) / 4)      # 0.9444
    assert p[1] == pytest.approx((0 + 2 * p_feb) / 3)      # 0.2222
    assert p[2] == pytest.approx(p_global)                 # unseen month -> global rate
    assert p[3] == pytest.approx(p_jan)                    # unseen port -> all-port monthly rate


def test_seasonal_expected_teu_uses_prior_years_only():
    df = make_series([10.0] * 12 + [20.0] * 12 + [99.0] * 12)
    exp = seasonal_expected_teu(df)
    assert exp.iloc[:12].isna().all()
    assert (exp.iloc[12:24] == 10.0).all()
    assert (exp.iloc[24:] == 15.0).all()


def test_all_detectors_output_probabilities(synthetic_df):
    rows = modeling_rows(build_feature_frame(synthetic_df))
    train, test = rows[rows["target_period"] < "2022-01-01"], rows[rows["target_period"] >= "2022-01-01"]
    for name, det in make_detectors().items():
        p = det.fit(train).predict_proba(test)
        assert p.shape == (len(test),), name
        assert np.all((p >= 0) & (p <= 1)), name


def test_ml_detector_is_deterministic_and_round_trips(tmp_path, synthetic_df):
    rows = modeling_rows(build_feature_frame(synthetic_df))
    for kind in ("logistic", "gbm"):
        a = MLDetector(kind).fit(rows).predict_proba(rows)
        model = MLDetector(kind).fit(rows)
        np.testing.assert_array_equal(a, model.predict_proba(rows))
        save_model(model, tmp_path / f"{kind}.joblib")
        np.testing.assert_array_equal(a, load_model(tmp_path / f"{kind}.joblib").predict_proba(rows))


def test_logistic_contributions_reproduce_the_score(synthetic_df):
    rows = modeling_rows(build_feature_frame(synthetic_df))
    model = MLDetector("logistic").fit(rows)
    contrib = model.contributions(rows)
    assert list(contrib.columns) == FEATURES
    logit = contrib.sum(axis=1).to_numpy() + model.model_[-1].intercept_[0]
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), model.predict_proba(rows), rtol=1e-9)


def test_single_class_training_falls_back_to_constant(synthetic_df):
    rows = modeling_rows(build_feature_frame(synthetic_df))
    negatives = rows[rows["y"] == 0].head(18)
    for det in (MLDetector("logistic"), MLDetector("gbm"), ZScoreDetector()):
        p = det.fit(negatives).predict_proba(rows.head(5))
        np.testing.assert_allclose(p, 1 / 20)              # Laplace: (0 + 1) / (18 + 2)


def test_zscore_detector_is_monotone_in_z(synthetic_df):
    rows = modeling_rows(build_feature_frame(synthetic_df))
    det = ZScoreDetector().fit(rows)
    p = det.predict_proba(pd.DataFrame({"zscore": [-2.0, 0.0, 2.0, 4.0]}))
    assert np.all(np.diff(p) > 0)


@pytest.mark.parametrize(
    "score,level",
    [(0.0, "low"), (0.199, "low"), (0.2, "moderate"), (0.399, "moderate"), (0.4, "high"),
     (0.699, "high"), (0.7, "critical"), (1.0, "critical")],
)
def test_risk_level_boundaries(score, level):
    assert risk_level(score) == level


def test_risk_level_rejects_out_of_range():
    with pytest.raises(ValueError):
        risk_level(1.2)


def test_score_next_period(synthetic_df):
    scores = score_next_period(synthetic_df)
    assert len(scores) == synthetic_df["port_code"].nunique()
    assert (scores["period"] == synthetic_df["period"].max() + pd.DateOffset(months=1)).all()
    assert scores["risk_score"].between(0, 1).all()
    assert (scores["alert"] == (scores["risk_score"] >= 0.40)).all()
    assert scores["risk_score"].is_monotonic_decreasing
    assert all(isinstance(d, list) and d and all(isinstance(t, str) for t in d) for d in scores["drivers"])
