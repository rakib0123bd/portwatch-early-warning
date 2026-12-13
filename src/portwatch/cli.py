"""Command-line interface: ``python -m portwatch <command>``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from portwatch import __version__, config, export
from portwatch.alerts import format_alerts
from portwatch.features import FEATURES
from portwatch.ingest import load_bts_snapshot, load_dataset, save_canonical_csv
from portwatch.model import save_model
from portwatch.scoring import fit_primary_model, score_next_period
from portwatch.synthetic import generate_synthetic
from portwatch.validation import run_validation

DATA_HELP = "'public', 'synthetic', 'auto' or path to a canonical CSV (default: auto)"


def cmd_generate(args: argparse.Namespace) -> int:
    df = generate_synthetic(n_months=args.months, start=args.start, seed=args.seed)
    save_canonical_csv(df, args.out)
    print(f"wrote {len(df)} SYNTHETIC rows ({df['port_code'].nunique()} ports) to {args.out}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    df = load_bts_snapshot(args.raw_dir)
    save_canonical_csv(df, args.out)
    obs = df.dropna(subset=["teu"])
    print(f"wrote {len(df)} rows ({df['port_code'].nunique()} ports, "
          f"{obs['period'].min():%Y-%m}..{obs['period'].max():%Y-%m}, "
          f"{int(df['teu'].isna().sum())} missing, {int(df['teu_adjusted'].sum())} adjusted) to {args.out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    df, label = load_dataset(args.data)
    model, feats = fit_primary_model(df, horizon=args.horizon)
    save_model(model, args.model_out)
    print(f"trained {model.name} on {int(feats['y'].notna().sum())} labelled port-months "
          f"({label} data, horizon {args.horizon}) -> {args.model_out}")
    if not model.single_class_:
        coefs = pd.Series(model.model_[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
        print("standardised coefficients:")
        print(coefs.round(3).to_string())
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    df, label = load_dataset(args.data)
    result = run_validation(df, label)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    h1 = result["horizons"]["1"]
    print(f"data: {label.upper()}  test rows: {h1['n_test']}  elevated: {h1['n_positive']}")
    print(f"{'model':20s} {'recall':>7s} {'prec':>7s} {'FA/100':>7s} {'brier':>7s}")
    for name, m in h1["models"].items():
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"{name:20s} {fmt(m['recall']):>7s} {fmt(m['precision']):>7s} "
              f"{m['false_alerts_per_100']:7.1f} {m['brier']:7.4f}")
    for c in result["acceptance"]:
        print(f"{c['id']} {'PASS' if c['passed'] else 'FAIL'}  {c['criterion']}  [{c['observed']}]")
    print(f"overall: {result['overall']}")
    if label == "synthetic":
        print("NOTE: synthetic data - this demonstrates the pipeline, it is not a validation "
              "of real-world predictive performance.")
    return 0


def cmd_alerts(args: argparse.Namespace) -> int:
    df, label = load_dataset(args.data)
    print(format_alerts(score_next_period(df), label))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    return export.main(["--out", args.out, "--data", args.data])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="portwatch", description=__doc__)
    parser.add_argument("--version", action="version", version=f"portwatch {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="write a deterministic synthetic data set")
    p.add_argument("--out", default="data/sample/synthetic_port_throughput.csv")
    p.add_argument("--months", type=int, default=120)
    p.add_argument("--start", default="2015-01")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("ingest", help="build the canonical CSV from the raw BTS snapshot")
    p.add_argument("--raw-dir", default=str(config.public_raw_dir()))
    p.add_argument("--out", default=str(config.public_csv()))
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("train", help="fit the primary model on all labelled data")
    p.add_argument("--data", default="auto", help=DATA_HELP)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--model-out", default="models/portwatch_logistic.joblib")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("validate", help="run the walk-forward retrospective validation")
    p.add_argument("--data", default="auto", help=DATA_HELP)
    p.add_argument("--out", default=None, help="optional JSON output path")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("alerts", help="print the early-warning bulletin for the next period")
    p.add_argument("--data", default="auto", help=DATA_HELP)
    p.set_defaults(func=cmd_alerts)

    p = sub.add_parser("export", help="write the port_risk JSON for downstream systems")
    p.add_argument("--data", default="auto", help=DATA_HELP)
    p.add_argument("--out", default="port_risk.json")
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
