"""Guards that keep documentation and committed artefacts in step with the code."""
from __future__ import annotations

import json
import re

import pytest

from portwatch import config
from portwatch.validation import results_markdown

ROOT = config.repo_root()


def _metrics() -> dict:
    path = ROOT / "reports" / "validation_metrics.json"
    if not path.exists():
        pytest.skip("validation metrics not generated yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_readme_results_block_matches_committed_metrics():
    metrics = _metrics()
    run = metrics["runs"].get("public", metrics["runs"]["synthetic"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- results:start -->")[1].split("<!-- results:end -->")[0].strip()
    assert block == results_markdown(run)


def test_readme_status_line_matches_verdict():
    metrics = _metrics()
    if "public" not in metrics["runs"]:
        pytest.skip("no public run")
    run = metrics["runs"]["public"]
    failed = [c for c in run["acceptance"] if not c["passed"] and c["id"] != "AC6"]
    text = re.sub(r"[\s>]+", " ", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert f"overall verdict {run['overall']}: {len(failed)} of 6 primary criteria failed" in text


def test_metrics_file_declares_data_types():
    metrics = _metrics()
    assert metrics["runs"]["synthetic"]["data_label"] == "synthetic"
    assert "not a validation" in metrics["note"]
    if "public" in metrics["runs"]:
        assert metrics["runs"]["public"]["data_label"] == "public"
    assert (ROOT / "reports" / "validation_report.pdf").read_bytes().startswith(b"%PDF")


def test_notebook_is_valid_and_its_code_runs():
    nb = json.loads((ROOT / "notebooks" / "01_portwatch_walkthrough.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(not c["outputs"] for c in nb["cells"] if c["cell_type"] == "code")
    namespace: dict = {}
    for cell in code:
        exec(compile(cell, "<notebook cell>", "exec"), namespace)   # noqa: S102
    assert namespace["label"] == "synthetic" and len(namespace["scores"]) == 10


def test_placeholders_and_no_invented_artifacts():
    assert "Copyright (c) 2026 Molla Al Rakib Hasan" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "rakib0123bd" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "doi:" not in (ROOT / "CITATION.cff").read_text(encoding="utf-8").lower()
    reviews = [p.name for p in (ROOT / "docs" / "reviews").iterdir()]
    assert reviews == ["README.md"]
