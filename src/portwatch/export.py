"""Integration export: ``python -m portwatch.export --out port_risk.json``.

Writes the ``portwatch.port_risk/v1`` document consumed by the sibling
control-tower project.  The schema is documented in ``docs/implementation_guide.md``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import pandas as pd

from portwatch.ingest import load_dataset
from portwatch.scoring import score_next_period

SCHEMA = "portwatch.port_risk/v1"
RISK_LEVELS = ("low", "moderate", "high", "critical")
_PORT_KEYS = {"port_code", "port_name", "period", "risk_score", "risk_level", "alert", "drivers"}


def build_payload(df: pd.DataFrame, data_label: str, generated_at: str | None = None) -> dict:
    """Score the next period for every port and return the export document."""
    scores = score_next_period(df)
    ports = [
        {
            "port_code": r.port_code,
            "port_name": r.port_name,
            "period": pd.Timestamp(r.period).strftime("%Y-%m"),
            "risk_score": float(r.risk_score),
            "risk_level": r.risk_level,
            "alert": bool(r.alert),
            "drivers": list(r.drivers),
        }
        for r in scores.sort_values("port_code").itertuples(index=False)
    ]
    payload = {
        "schema": SCHEMA,
        "generated_at": generated_at
        or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_label": data_label,
        "ports": ports,
    }
    validate_payload(payload)
    return payload


def validate_payload(payload: dict) -> None:
    """Raise ``ValueError`` if ``payload`` does not follow ``portwatch.port_risk/v1``."""
    def check(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"invalid port_risk payload: {msg}")

    check(set(payload) == {"schema", "generated_at", "data_label", "ports"}, "top-level keys")
    check(payload["schema"] == SCHEMA, "schema id")
    dt.datetime.fromisoformat(payload["generated_at"])
    check(payload["data_label"] in ("synthetic", "public"), "data_label")
    check(isinstance(payload["ports"], list) and payload["ports"], "ports must be a non-empty list")
    for p in payload["ports"]:
        check(set(p) == _PORT_KEYS, f"port keys {sorted(p)}")
        check(bool(re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}", p["port_code"])), "port_code not UN/LOCODE")
        check(isinstance(p["port_name"], str) and p["port_name"], "port_name")
        check(bool(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", p["period"])), "period not YYYY-MM")
        check(isinstance(p["risk_score"], float) and 0.0 <= p["risk_score"] <= 1.0, "risk_score")
        check(p["risk_level"] in RISK_LEVELS, "risk_level")
        check(isinstance(p["alert"], bool), "alert")
        check(isinstance(p["drivers"], list) and all(isinstance(d, str) for d in p["drivers"]),
              "drivers")


def write_export(out: Path | str, data: str = "auto") -> dict:
    df, label = load_dataset(data)
    payload = build_payload(df, label)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export port risk scores as JSON")
    parser.add_argument("--out", default="port_risk.json", help="output path")
    parser.add_argument("--data", default="auto",
                        help="'public', 'synthetic', 'auto' (public if bundled, else synthetic) "
                             "or a canonical CSV path")
    args = parser.parse_args(argv)
    payload = write_export(args.out, args.data)
    print(f"wrote {args.out}: {len(payload['ports'])} ports, data_label={payload['data_label']}, "
          f"period={payload['ports'][0]['period']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
