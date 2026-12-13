from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from portwatch import config
from portwatch.features import build_feature_frame, modeling_rows
from portwatch.validation import (
    acceptance_criteria, bootstrap_brier_skill, brier_score, detection_metrics, evaluate,
    lead_times, make_folds, reliability_table, run_validation, walk_forward_predictions,
)


# ------------------------------------------------------------------ hand-checked metrics
def test_detection_metrics_hand_checked():
    y = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0]
    a = [1, 0, 1, 0, 1, 0, 0, 0, 0, 1]
    m = detection_metrics(y, a)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(0.5)
    assert m["false_alerts_per_100"] == pytest.approx(20.0)     # 2 false alerts in 10 periods


def test_detection_metrics_undefined_cases():
    m = detection_metrics([1, 0, 0, 0], [0, 0, 0, 0])
    assert m["precision"] is None and m["recall"] == 0.0 and m["false_alerts_per_100"] == 0.0
    assert detection_metrics([0, 0], [1, 0])["recall"] is None


def test_brier_score_hand_checked():
    assert brier_score([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4]) == pytest.approx(0.085)
    assert brier_score([1, 0], [1.0, 0.0]) == 0.0
    assert brier_score([1, 0], [0.0, 1.0]) == 1.0


def test_reliability_table_hand_checked():
    rows = reliability_table([0, 1, 1, 1, 1], [0.1, 0.1, 0.5, 0.9, 1.0])
    assert [r["n"] for r in rows] == [2, 0, 1, 0, 2]
    assert rows[0]["mean_predicted"] == pytest.approx(0.1) and rows[0]["observed_rate"] == 0.5
    assert rows[1]["mean_predicted"] is None
    assert rows[4]["mean_predicted"] == pytest.approx(0.95) and rows[4]["observed_rate"] == 1.0
    assert rows[1]["bin"] == "[0.2, 0.4)" and rows[4]["bin"] == "[0.8, 1.0]"
    assert reliability_table([1], [0.2])[1]["n"] == 1           # bin edges are left-closed


def test_evaluate_uses_the_fixed_alert_threshold():
    m = evaluate(np.array([1, 0, 1]), np.array([0.40, 0.39, 0.10]))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 1, 1)
    assert config.ALERT_THRESHOLD == 0.40


# ------------------------------------------------------------------ chronological split
def test_make_folds_structure():
    periods = pd.Series(pd.date_range("2018-01-01", periods=60, freq="MS"))
    folds = make_folds(periods, n_folds=4, fold_months=6, horizon=1)
    assert [f.test_start for f in folds] == list(pd.to_datetime(
        ["2021-01-01", "2021-07-01", "2022-01-01", "2022-07-01"]))
    assert folds[-1].test_end == pd.Timestamp("2022-12-01")
    for f in folds:
        assert f.train_end == f.test_start - pd.DateOffset(months=1)
        assert f.train_mask(periods).sum() + 0 == (periods < f.test_start).sum()
        assert not (f.train_mask(periods) & f.test_mask(periods)).any()
    # horizon 3: labels of the two months before the block are not yet known -> embargoed
    f3 = make_folds(periods, horizon=3)[0]
    assert f3.train_end == pd.Timestamp("2020-10-01")


def test_make_folds_requires_enough_history():
    with pytest.raises(ValueError, match="not enough history"):
        make_folds(pd.Series(pd.date_range("2020-01-01", periods=30, freq="MS")))


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_walk_forward_never_trains_on_the_future(synthetic_df, horizon):
    """Every training label is dated no later than the as-of date of every test forecast."""
    rows = modeling_rows(build_feature_frame(synthetic_df, horizon=horizon))
    folds = make_folds(rows["target_period"], horizon=horizon)
    seen_test = []
    for f in folds:
        train = rows[f.train_mask(rows["target_period"])]
        test = rows[f.test_mask(rows["target_period"])]
        assert len(train) and len(test)
        assert train["target_period"].max() <= test["as_of"].min()
        assert train["as_of"].max() < test["target_period"].min()
        seen_test.append(set(test["target_period"]))
    assert not set.intersection(*seen_test) and len(set.union(*seen_test)) == 24


def test_walk_forward_predictions_shape(synthetic_df):
    feats = build_feature_frame(synthetic_df)
    folds = make_folds(modeling_rows(feats)["target_period"])
    pred = walk_forward_predictions(feats, folds)
    assert len(pred) == 24 * synthetic_df["port_code"].nunique()
    assert not pred.duplicated(["port_code", "target_period"]).any()
    assert pred.groupby("fold")["n_train"].first().is_monotonic_increasing
    for name in ("baseline_seasonal", "stat_zscore", "ml_logistic", "ml_gbm"):
        assert pred[name].between(0, 1).all()


# ------------------------------------------------------------------ lead time
def test_lead_times_hand_checked():
    months = pd.date_range("2022-01-01", periods=6, freq="MS")
    #            Jan Feb Mar Apr May Jun      onsets: A in Mar, A in Jun, B in Feb
    labels = pd.DataFrame({
        "port_code": ["A"] * 6 + ["B"] * 6,
        "period": list(months) * 2,
        "elevated": [0, 0, 1, 1, 0, 1] + [0, 1, 0, 0, 0, 0],
    })

    def preds(alerts_a, alerts_b):
        return pd.DataFrame({"port_code": ["A"] * 6 + ["B"] * 6, "target_period": list(months) * 2,
                             "m": alerts_a + alerts_b})

    by_h = {
        1: preds([0, 0, .9, 0, 0, .9], [0, 0, 0, 0, 0, 0]),   # A-Mar, A-Jun warned; B-Feb missed
        2: preds([0, 0, .9, 0, 0, 0], [0, .9, 0, 0, 0, 0]),   # A-Mar only (B does not count: h=1 missed)
        3: preds([0, 0, 0, 0, 0, .9], [0, 0, 0, 0, 0, 0]),    # A-Jun at h=3 does not count: h=2 missed
    }
    out = lead_times(labels, by_h, "m")
    assert out["n_onsets"] == 3
    assert out["lead_distribution"] == {"0": 1, "1": 1, "2": 1, "3": 0}
    assert out["onset_warning_rate"] == pytest.approx(2 / 3)
    assert out["mean_lead_months"] == pytest.approx(1.0)
    assert out["median_lead_months"] == 1.0


def test_lead_times_ignores_ongoing_episodes_and_out_of_span_onsets():
    months = pd.date_range("2022-01-01", periods=4, freq="MS")
    labels = pd.DataFrame({"port_code": "A", "period": months, "elevated": [0, 1, 1, 1]})
    # test span covers only Mar-Apr: the episode started in Feb, so there is no onset to score
    pred = pd.DataFrame({"port_code": "A", "target_period": months[2:], "m": [0.9, 0.9]})
    out = lead_times(labels, {1: pred}, "m")
    assert out["n_onsets"] == 0 and out["onset_warning_rate"] is None


# ------------------------------------------------------------------ acceptance criteria
def _h1(ml, base, stat=None, n_test=200, n_pos=30):
    full = lambda d: {"recall": 0.7, "precision": 0.6, "false_alerts_per_100": 5.0, "brier": 0.10, **d}  # noqa: E731
    return {"n_test": n_test, "n_positive": n_pos,
            "models": {"ml_logistic": full(ml), "baseline_seasonal": full(base),
                       "stat_zscore": full(stat or {})}}


def _lead(rate):
    return {"ml_logistic": {"onset_warning_rate": rate, "n_onsets": 10}}


def test_acceptance_pass_fail_inconclusive():
    base = {"recall": 0.5, "precision": 0.3, "brier": 0.20}
    results, overall = acceptance_criteria(_h1({}, base), _lead(0.6))
    assert overall == "PASS" and all(r["passed"] for r in results)
    assert [r["id"] for r in results] == ["AC0", "AC1", "AC2", "AC3", "AC4", "AC5", "AC6"]

    results, overall = acceptance_criteria(_h1({"recall": 0.55}, base), _lead(0.6))
    assert overall == "FAIL" and [r["id"] for r in results if not r["passed"]] == ["AC2"]

    # recall above 0.60 but below the baseline still fails AC2
    _, overall = acceptance_criteria(_h1({"recall": 0.65}, {**base, "recall": 0.9}), _lead(0.6))
    assert overall == "FAIL"

    # no alerts -> precision undefined -> AC3 fails
    results, _ = acceptance_criteria(_h1({"precision": None}, base), _lead(0.6))
    assert not next(r for r in results if r["id"] == "AC3")["passed"]

    # too few positives -> inconclusive regardless of the rest
    _, overall = acceptance_criteria(_h1({}, base, n_pos=5), _lead(0.6))
    assert overall == "INCONCLUSIVE"

    # the secondary criterion AC6 does not change the verdict
    results, overall = acceptance_criteria(_h1({}, base, stat={"brier": 0.5}), _lead(0.6))
    assert overall == "PASS" and not results[-1]["passed"]


def test_bootstrap_skill_is_zero_for_identical_forecasts():
    pred = pd.DataFrame({
        "target_period": pd.date_range("2022-01-01", periods=10, freq="MS").repeat(2),
        "y": [0, 1] * 10, "a": [0.3] * 20, "b": [0.3] * 20, "perfect": [0.0, 1.0] * 10,
    })
    same = bootstrap_brier_skill(pred, "a", "b", reps=200)
    assert same["brier_skill_score"] == same["ci95_low"] == same["ci95_high"] == 0.0
    assert bootstrap_brier_skill(pred, "perfect", "b", reps=200)["brier_skill_score"] == 1.0


# ------------------------------------------------------------------ end to end
def test_run_validation_end_to_end_is_deterministic(synthetic_df):
    a = run_validation(synthetic_df, "synthetic")
    b = run_validation(synthetic_df, "synthetic")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)   # also: JSON-serialisable
    assert a["data_label"] == "synthetic" and a["overall"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert set(a["horizons"]) == {"1", "2", "3"}
    h1 = a["horizons"]["1"]
    assert h1["n_test"] == 240 and len(h1["folds"]) == 4 and len(h1["monthly"]) == 24
    assert set(h1["models"]) == {"baseline_seasonal", "stat_zscore", "ml_logistic", "ml_gbm"}
    for m in h1["models"].values():
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == h1["n_test"]
        assert m["tp"] + m["fn"] == h1["n_positive"]
        assert 0.0 <= m["brier"] <= 1.0
        assert sum(r["n"] for r in m["reliability"]) == h1["n_test"]
    for fold in h1["folds"]:
        assert fold["train_end"] < fold["test_start"] <= fold["test_end"]


def test_public_validation_matches_committed_metrics(public_df):
    """The committed metrics file must be reproducible from the committed snapshot."""
    path = config.repo_root() / "reports" / "validation_metrics.json"
    if not path.exists():
        pytest.skip("validation metrics not generated yet")
    committed = json.loads(path.read_text(encoding="utf-8"))["runs"]["public"]
    fresh = run_validation(public_df, "public")
    assert fresh["overall"] == committed["overall"]
    assert [(c["id"], c["passed"]) for c in fresh["acceptance"]] == [
        (c["id"], c["passed"]) for c in committed["acceptance"]]
    assert fresh["horizons"]["1"]["n_positive"] == committed["horizons"]["1"]["n_positive"]
    # small tolerances allow for numerical differences between library versions / platforms
    for name, m in fresh["horizons"]["1"]["models"].items():
        ref = committed["horizons"]["1"]["models"][name]
        for key in ("tp", "fp", "fn", "tn"):
            assert abs(m[key] - ref[key]) <= 2, (name, key)
        assert m["brier"] == pytest.approx(ref["brier"], abs=2e-3)
