from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from portwatch import cli, config, export
from portwatch.alerts import build_alerts, format_alerts
from portwatch.scoring import score_next_period

UNLOCODES = {"USLAX", "USLGB", "USNYC", "USSAV", "USHOU", "USSEA", "USTIW", "USOAK", "USCHS", "USORF"}


def test_export_payload_shape(synthetic_df):
    payload = export.build_payload(synthetic_df, "synthetic")
    assert list(payload) == ["schema", "generated_at", "data_label", "ports"]
    assert payload["schema"] == "portwatch.port_risk/v1"
    assert payload["data_label"] == "synthetic"
    pd.Timestamp(payload["generated_at"])                       # ISO 8601
    assert {p["port_code"] for p in payload["ports"]} == UNLOCODES
    for p in payload["ports"]:
        assert list(p) == ["port_code", "port_name", "period", "risk_score", "risk_level",
                           "alert", "drivers"]
        assert p["period"] == "2025-01"                         # month after the synthetic data ends
        assert isinstance(p["risk_score"], float) and 0.0 <= p["risk_score"] <= 1.0
        assert p["risk_level"] in ("low", "moderate", "high", "critical")
        assert p["alert"] is (p["risk_score"] >= config.ALERT_THRESHOLD)
        assert p["drivers"] and all(isinstance(d, str) for d in p["drivers"])
    export.validate_payload(json.loads(json.dumps(payload)))    # survives a JSON round trip


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(schema="other/v2"),
        lambda p: p.update(data_label="real"),
        lambda p: p.update(extra=1),
        lambda p: p["ports"][0].update(risk_score=1.5),
        lambda p: p["ports"][0].update(risk_level="severe"),
        lambda p: p["ports"][0].update(period="2025-13"),
        lambda p: p["ports"][0].update(port_code="LosAngeles"),
        lambda p: p["ports"][0].update(alert="yes"),
        lambda p: p["ports"][0].pop("drivers"),
        lambda p: p.update(ports=[]),
    ],
)
def test_validate_payload_rejects_bad_documents(synthetic_df, mutate):
    payload = copy.deepcopy(_payload(synthetic_df))
    mutate(payload)
    with pytest.raises(ValueError):
        export.validate_payload(payload)


_CACHE: dict = {}


def _payload(df):
    if "p" not in _CACHE:
        _CACHE["p"] = export.build_payload(df, "synthetic", generated_at="2026-12-12T00:00:00+00:00")
    return _CACHE["p"]


def test_committed_examples_follow_the_schema():
    examples = config.repo_root() / "examples"
    for name, label in (("port_risk.json", None), ("port_risk_synthetic.json", "synthetic")):
        payload = json.loads((examples / name).read_text(encoding="utf-8"))
        export.validate_payload(payload)
        if label:
            assert payload["data_label"] == label


def test_export_module_entry_point(tmp_path):
    """`python -m portwatch.export --out port_risk.json` (the integration contract)."""
    out = tmp_path / "port_risk.json"
    env = {**os.environ, "PYTHONPATH": str(config.repo_root() / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "portwatch.export", "--out", str(out), "--data", "synthetic"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    export.validate_payload(payload)
    assert payload["data_label"] == "synthetic" and len(payload["ports"]) == 10


def test_alerts_only_for_flagged_ports(synthetic_df):
    scores = score_next_period(synthetic_df)
    scores.loc[0, ["risk_score", "risk_level", "alert"]] = [0.81, "critical", True]
    scores.loc[1:, "alert"] = False
    alerts = build_alerts(scores)
    assert len(alerts) == 1
    a = alerts[0]
    assert a.port_code == scores.loc[0, "port_code"] and a.period == "2025-01"
    assert "[CRITICAL]" in a.message and a.port_code in a.message and "0.81" in a.message
    assert a.to_dict()["drivers"] == list(a.drivers)
    text = format_alerts(scores, "synthetic")
    assert "SYNTHETIC" in text and "1 alert(s) across 10 ports" in text
    assert "No port is at high" in format_alerts(scores.assign(alert=False), "public")


def test_cli_generate_validate_train_alerts_export(tmp_path, capsys):
    data = tmp_path / "synth.csv"
    assert cli.main(["generate", "--out", str(data), "--months", "72", "--seed", "3"]) == 0
    assert "SYNTHETIC" in capsys.readouterr().out

    metrics = tmp_path / "metrics.json"
    assert cli.main(["validate", "--data", str(data), "--out", str(metrics)]) == 0
    out = capsys.readouterr().out
    assert "data: SYNTHETIC" in out and "overall:" in out and "not a validation" in out
    assert json.loads(metrics.read_text(encoding="utf-8"))["data_label"] == "synthetic"

    model = tmp_path / "model.joblib"
    assert cli.main(["train", "--data", str(data), "--model-out", str(model)]) == 0
    assert model.exists() and "trained ml_logistic" in capsys.readouterr().out

    assert cli.main(["alerts", "--data", str(data)]) == 0
    assert "PortWatch early-warning bulletin" in capsys.readouterr().out

    risk = tmp_path / "risk.json"
    assert cli.main(["export", "--data", str(data), "--out", str(risk)]) == 0
    export.validate_payload(json.loads(risk.read_text(encoding="utf-8")))


def test_cli_ingest_public_snapshot(tmp_path, capsys, public_df):
    out = tmp_path / "public.csv"
    assert cli.main(["ingest", "--out", str(out)]) == 0
    assert "9 ports" in capsys.readouterr().out
    pd.testing.assert_frame_equal(
        pd.read_csv(out), pd.read_csv(config.public_csv()), check_dtype=False)
