"""Smoke test of the Streamlit dashboard (headless, no browser, no network)."""
from __future__ import annotations

import pytest

from portwatch import config

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(config.repo_root() / "app" / "streamlit_app.py")


def _run(option: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180).run()
    if option is not None:
        at.selectbox(key="data_source").select(option).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_dashboard_synthetic_view_shows_synthetic_banner():
    at = _run("Synthetic demo data")
    assert len(at.error) == 1 and at.error[0].value.startswith("SYNTHETIC DATA")
    assert "not a validation of real-world predictive performance" in at.error[0].value
    assert len(at.metric) == 4 and at.metric[1].value == "10"
    assert len(at.dataframe) == 3


def test_dashboard_default_view_declares_its_data_type():
    at = _run()
    banners = [e.value for e in at.error] + [w.value for w in at.warning]
    assert len(banners) == 1
    if config.public_csv().exists():
        assert banners[0].startswith("PUBLIC DATA, RETROSPECTIVE")
        assert at.metric[1].value == "9"
    else:
        assert banners[0].startswith("SYNTHETIC DATA")
    assert "Retrospective validation verdict" in banners[0]
