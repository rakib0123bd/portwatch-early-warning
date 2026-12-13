"""Retrospective validation with strictly chronological (walk-forward) splits.

The protocol and acceptance criteria implemented here are specified in
``docs/validation_protocol.md``; change that document first if this changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portwatch import config
from portwatch.features import add_pressure_and_label, build_feature_frame, modeling_rows
from portwatch.model import make_detectors

RELIABILITY_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


# --------------------------------------------------------------------------- metrics
def detection_metrics(y_true: np.ndarray, alert: np.ndarray) -> dict:
    """Confusion counts, recall (detection rate), precision, false alerts per 100 periods."""
    y = np.asarray(y_true).astype(bool)
    a = np.asarray(alert).astype(bool)
    tp, fp = int((y & a).sum()), int((~y & a).sum())
    fn, tn = int((y & ~a).sum()), int((~y & ~a).sum())
    n = len(y)
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "false_alerts_per_100": 100.0 * fp / n if n else None,
    }


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Mean squared difference between forecast probability and outcome."""
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((np.asarray(prob, dtype=float) - y) ** 2))


def reliability_table(y_true: np.ndarray, prob: np.ndarray, edges=RELIABILITY_EDGES) -> list[dict]:
    """Per probability bin: count, mean forecast probability, observed frequency."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        rows.append(
            {
                "bin": f"[{edges[b]:.1f}, {edges[b + 1]:.1f}{']' if b == len(edges) - 2 else ')'}",
                "n": int(m.sum()),
                "mean_predicted": float(p[m].mean()) if m.any() else None,
                "observed_rate": float(y[m].mean()) if m.any() else None,
            }
        )
    return rows


def evaluate(y_true: np.ndarray, prob: np.ndarray, threshold: float = config.ALERT_THRESHOLD) -> dict:
    """All per-model metrics for one set of out-of-sample forecasts."""
    out = detection_metrics(y_true, np.asarray(prob) >= threshold)
    out["brier"] = brier_score(y_true, prob)
    out["reliability"] = reliability_table(y_true, prob)
    return out


# --------------------------------------------------------------------------- splits
@dataclass(frozen=True)
class Fold:
    """One walk-forward block.  Train on targets <= train_end, test on [test_start, test_end]."""

    index: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def train_mask(self, target: pd.Series) -> pd.Series:
        return target <= self.train_end

    def test_mask(self, target: pd.Series) -> pd.Series:
        return (target >= self.test_start) & (target <= self.test_end)


def make_folds(
    target_periods: pd.Series,
    n_folds: int = config.N_FOLDS,
    fold_months: int = config.FOLD_MONTHS,
    horizon: int = 1,
) -> list[Fold]:
    """Split the last ``n_folds * fold_months`` target months into consecutive test blocks.

    A forecast for the first test month is issued ``horizon`` months earlier, so
    only labels dated ``<= test_start - horizon`` are known at that time.  That
    date is ``train_end``; the model is refitted once per block.
    """
    periods = sorted(pd.to_datetime(pd.Series(target_periods).unique()))
    n_test = n_folds * fold_months
    if len(periods) - n_test - (horizon - 1) < config.MIN_TRAIN_MONTHS:
        raise ValueError(
            f"not enough history: {len(periods)} labelled months, need at least "
            f"{n_test + config.MIN_TRAIN_MONTHS + horizon - 1}"
        )
    test = periods[-n_test:]
    folds = []
    for k in range(n_folds):
        block = test[k * fold_months:(k + 1) * fold_months]
        train_end = block[0] - pd.DateOffset(months=horizon)
        folds.append(Fold(k + 1, train_end, block[0], block[-1]))
    return folds


def walk_forward_predictions(features: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Out-of-sample probabilities of every detector for every test row."""
    rows = modeling_rows(features)
    parts = []
    for fold in folds:
        train = rows[fold.train_mask(rows["target_period"])]
        test = rows[fold.test_mask(rows["target_period"])]
        pred = test[["port_code", "port_name", "as_of", "target_period", "y"]].copy()
        pred["fold"] = fold.index
        pred["n_train"] = len(train)
        for name, det in make_detectors().items():
            pred[name] = det.fit(train).predict_proba(test)
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- lead time
def lead_times(
    labels: pd.DataFrame, preds_by_horizon: dict[int, pd.DataFrame], model: str,
    threshold: float = config.ALERT_THRESHOLD,
) -> dict:
    """Warning lead time for onsets of elevated episodes inside the test span.

    An onset is a (port, month) that is elevated while the previous month was
    not.  Its lead time is the number of consecutive horizons h = 1, 2, ... at
    which the horizon-h forecast (issued h months before the onset month)
    raised an alert; 0 means no warning one month ahead.
    """
    lab = labels.sort_values(["port_code", "period"])
    prev = lab.groupby("port_code")["elevated"].shift(1)
    onsets = lab[(lab["elevated"] == 1) & (prev == 0)][["port_code", "period"]]
    alerts = {
        h: p.set_index(["port_code", "target_period"])[model] >= threshold
        for h, p in preds_by_horizon.items()
    }
    test_keys = alerts[min(alerts)].index
    leads = []
    for port, period in onsets.itertuples(index=False):
        if (port, period) not in test_keys:
            continue
        lead = 0
        for h in sorted(alerts):
            if bool(alerts[h].get((port, period), False)):
                lead = h
            else:
                break
        leads.append(lead)
    n = len(leads)
    return {
        "n_onsets": n,
        "onset_warning_rate": float(np.mean([l >= 1 for l in leads])) if n else None,
        "mean_lead_months": float(np.mean(leads)) if n else None,
        "median_lead_months": float(np.median(leads)) if n else None,
        "lead_distribution": {str(h): int(sum(l == h for l in leads)) for h in range(0, max(alerts) + 1)},
    }


# --------------------------------------------------------------------------- bootstrap
def bootstrap_brier_skill(
    pred: pd.DataFrame, model: str, baseline: str, reps: int = config.BOOTSTRAP_REPS,
    seed: int = config.SEED,
) -> dict:
    """Brier skill score (1 - BS_model / BS_baseline) with a month-cluster bootstrap 95 % interval."""
    sq_m = (pred[model] - pred["y"]) ** 2
    sq_b = (pred[baseline] - pred["y"]) ** 2
    by_month = pd.DataFrame({"m": sq_m, "b": sq_b}).groupby(pred["target_period"]).sum().to_numpy()
    point = 1.0 - by_month[:, 0].sum() / by_month[:, 1].sum()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(by_month), size=(reps, len(by_month)))
    sums = by_month[draws].sum(axis=1)
    bss = 1.0 - sums[:, 0] / sums[:, 1]
    lo, hi = np.percentile(bss, [2.5, 97.5])
    return {"brier_skill_score": float(point), "ci95_low": float(lo), "ci95_high": float(hi),
            "method": f"bootstrap over test months, {reps} resamples, seed {seed}"}


# --------------------------------------------------------------------------- acceptance
def acceptance_criteria(h1: dict, lead: dict) -> tuple[list[dict], str]:
    """Evaluate the pre-registered criteria (docs/validation_protocol.md, section 6)."""
    ml = h1["models"][config.PRIMARY_MODEL]
    base = h1["models"][config.BASELINE_MODEL]
    stat = h1["models"]["stat_zscore"]

    def ge(a, b):
        return a is not None and b is not None and a >= b

    n_pos, n_neg = h1["n_positive"], h1["n_test"] - h1["n_positive"]
    owr = lead[config.PRIMARY_MODEL]["onset_warning_rate"]
    crit = [
        ("AC0", "Evidence sufficiency: >= 20 elevated and >= 20 non-elevated test port-months",
         f"{n_pos} elevated / {n_neg} non-elevated", n_pos >= 20 and n_neg >= 20),
        ("AC1", "Calibration: Brier(primary ML) < Brier(seasonal baseline)",
         f"{ml['brier']:.4f} vs {base['brier']:.4f}", ml["brier"] < base["brier"]),
        ("AC2", "Detection rate: recall(primary ML) >= 0.60 and >= baseline recall",
         f"{_fmt(ml['recall'])} vs baseline {_fmt(base['recall'])}",
         ge(ml["recall"], 0.60) and (base["recall"] is None or ge(ml["recall"], base["recall"]))),
        ("AC3", "Precision: precision(primary ML) >= 0.50 and >= baseline precision",
         f"{_fmt(ml['precision'])} vs baseline {_fmt(base['precision'])}",
         ge(ml["precision"], 0.50)
         and (base["precision"] is None or ge(ml["precision"], base["precision"]))),
        ("AC4", "False alerts: primary ML <= 15 per 100 evaluated port-months",
         _fmt(ml["false_alerts_per_100"], 1), ml["false_alerts_per_100"] <= 15.0),
        ("AC5", "Lead time: >= 50 % of episode onsets alerted at least 1 month ahead",
         f"{_fmt(owr)} of {lead[config.PRIMARY_MODEL]['n_onsets']} onsets", ge(owr, 0.50)),
        ("AC6", "Secondary: Brier(z-score detector) < Brier(seasonal baseline)",
         f"{stat['brier']:.4f} vs {base['brier']:.4f}", stat["brier"] < base["brier"]),
    ]
    results = [{"id": i, "criterion": c, "observed": o, "passed": bool(p)} for i, c, o, p in crit]
    primary = {r["id"]: r["passed"] for r in results if r["id"] != "AC6"}
    if not primary["AC0"]:
        overall = "INCONCLUSIVE"
    else:
        overall = "PASS" if all(primary.values()) else "FAIL"
    return results, overall


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


# --------------------------------------------------------------------------- driver
def run_validation(df: pd.DataFrame, data_label: str) -> dict:
    """Run the full protocol on a canonical frame and return a JSON-serialisable dict."""
    labels = add_pressure_and_label(df)
    preds: dict[int, pd.DataFrame] = {}
    horizons: dict[str, dict] = {}
    for h in config.HORIZONS:
        feats = build_feature_frame(df, horizon=h)
        rows = modeling_rows(feats)
        folds = make_folds(rows["target_period"], horizon=h)
        pred = walk_forward_predictions(feats, folds)
        preds[h] = pred
        y = pred["y"].to_numpy()
        models = {}
        for name in make_detectors():
            m = evaluate(y, pred[name].to_numpy())
            m["per_fold"] = [
                {"fold": int(k), "n": int(len(g)), "n_positive": int(g["y"].sum()),
                 **{key: val for key, val in evaluate(g["y"].to_numpy(), g[name].to_numpy()).items()
                    if key in ("recall", "precision", "false_alerts_per_100", "brier")}}
                for k, g in pred.groupby("fold")
            ]
            models[name] = m
        horizons[str(h)] = {
            "folds": [
                {"fold": f.index, "train_start": _ym(rows["target_period"].min()),
                 "train_end": _ym(f.train_end), "test_start": _ym(f.test_start),
                 "test_end": _ym(f.test_end),
                 "n_train_rows": int(f.train_mask(rows["target_period"]).sum()),
                 "n_test_rows": int(f.test_mask(rows["target_period"]).sum())}
                for f in folds
            ],
            "n_test": int(len(pred)),
            "n_positive": int(y.sum()),
            "base_rate": float(y.mean()),
            "train_base_rate_first_fold": float(
                rows.loc[folds[0].train_mask(rows["target_period"]), "y"].mean()),
            "models": models,
            "monthly": [
                {"period": _ym(period), "observed_rate": float(g["y"].mean()),
                 **{name: float(g[name].mean()) for name in models}}
                for period, g in pred.groupby("target_period")
            ],
        }

    lead = {name: lead_times(labels, preds, name) for name in make_detectors()}
    acceptance, overall = acceptance_criteria(horizons["1"], lead)
    observed = df.dropna(subset=["teu"])
    return {
        "data_label": data_label,
        "sources": sorted(df["source"].astype(str).unique()),
        "n_ports": int(df["port_code"].nunique()),
        "ports": sorted(df["port_code"].unique()),
        "data_start": _ym(observed["period"].min()),
        "data_end": _ym(observed["period"].max()),
        "n_adjusted_port_months": int(df["teu_adjusted"].sum()),
        "label_definition": (
            f"elevated[t] = TEU[t] >= {1 + config.ELEVATED_TAU:.2f} x mean(TEU[t-12..t-1]) "
            "for the same port (throughput-pressure proxy)"),
        "protocol": {
            "split": f"walk-forward, {config.N_FOLDS} test blocks x {config.FOLD_MONTHS} months, "
                     "model refit at the start of each block on all earlier labelled months",
            "alert_threshold": config.ALERT_THRESHOLD,
            "primary_model": config.PRIMARY_MODEL,
            "baseline_model": config.BASELINE_MODEL,
            "horizons_months": list(config.HORIZONS),
        },
        "horizons": horizons,
        "lead_time": lead,
        "bootstrap": bootstrap_brier_skill(preds[1], config.PRIMARY_MODEL, config.BASELINE_MODEL),
        "acceptance": acceptance,
        "overall": overall,
    }


def _ym(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m")


def headline(result: dict) -> dict:
    """Compact horizon-1 summary (baseline vs primary model) of a validation result."""
    h1 = result["horizons"]["1"]
    keys = ("recall", "precision", "false_alerts_per_100", "brier")
    return {
        "n_test": h1["n_test"],
        "n_positive": h1["n_positive"],
        **{name: {k: h1["models"][name][k] for k in keys}
           for name in (config.BASELINE_MODEL, config.PRIMARY_MODEL)},
        "acceptance": {c["id"]: c["passed"] for c in result["acceptance"]},
        "overall": result["overall"],
    }


def sensitivity_excluding_adjusted(df: pd.DataFrame, data_label: str) -> dict | None:
    """Headline metrics with level-adjusted port series removed (protocol section 8)."""
    adjusted = sorted(df.loc[df["teu_adjusted"], "port_code"].unique())
    if not adjusted:
        return None
    result = run_validation(df[~df["port_code"].isin(adjusted)], data_label)
    return {"excluded_ports": adjusted, **headline(result)}


MODEL_TITLES = {
    "baseline_seasonal": "Seasonal baseline (historical average)",
    "stat_zscore": "Z-score detector (statistical)",
    "ml_logistic": "Logistic regression (primary ML)",
    "ml_gbm": "Gradient boosting (secondary ML)",
}


def results_markdown(result: dict) -> str:
    """Markdown summary of one validation run (used for the README and reports/)."""
    h1 = result["horizons"]["1"]
    lines = [
        f"Data: **{result['data_label'].upper()}**, {result['n_ports']} ports, "
        f"{result['data_start']} to {result['data_end']}. Walk-forward test span "
        f"{h1['folds'][0]['test_start']} to {h1['folds'][-1]['test_end']}: {h1['n_test']} "
        f"port-months, {h1['n_positive']} elevated (base rate {h1['base_rate']:.3f}; "
        f"{h1['train_base_rate_first_fold']:.3f} in the first training window). "
        "Forecast horizon 1 month, alert threshold 0.40.",
        "",
        "| Detector | Detection rate (recall) | Precision | False alerts per 100 port-months "
        "| Brier score | Onsets warned >= 1 month ahead | Mean lead (months) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, title in MODEL_TITLES.items():
        m, lt = h1["models"][name], result["lead_time"][name]
        lines.append(
            f"| {title} | {_fmt(m['recall'])} | {_fmt(m['precision'])} | "
            f"{_fmt(m['false_alerts_per_100'], 1)} | {_fmt(m['brier'], 4)} | "
            f"{_fmt(lt['onset_warning_rate'])} ({lt['n_onsets']} onsets) | "
            f"{_fmt(lt['mean_lead_months'], 2)} |")
    b = result["bootstrap"]
    lines += [
        "",
        f"Brier skill score of the primary model vs. the baseline: {b['brier_skill_score']:.3f} "
        f"(95 % bootstrap interval {b['ci95_low']:.3f} to {b['ci95_high']:.3f}).",
        "",
        "| ID | Predefined acceptance criterion | Observed | Result |",
        "|---|---|---|---|",
    ]
    lines += [f"| {c['id']} | {c['criterion']} | {c['observed']} | "
              f"{'PASS' if c['passed'] else '**FAIL**'} |" for c in result["acceptance"]]
    lines += ["", f"**Overall verdict ({result['data_label']} data): {result['overall']}**"]
    return "\n".join(lines)
