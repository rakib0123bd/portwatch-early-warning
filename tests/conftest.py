"""Shared fixtures.  No test touches the network."""
from __future__ import annotations

import pandas as pd
import pytest

from portwatch import config
from portwatch.ingest import load_dataset, to_monthly_grid
from portwatch.synthetic import generate_synthetic


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return to_monthly_grid(generate_synthetic())


@pytest.fixture(scope="session")
def public_df() -> pd.DataFrame:
    if not config.public_csv().exists():
        pytest.skip("public BTS snapshot not present")
    return load_dataset("public")[0]


def make_series(values: list[float], port: str = "USLAX", start: str = "2020-01") -> pd.DataFrame:
    """Canonical single-port frame from a list of monthly TEU values."""
    return to_monthly_grid(
        pd.DataFrame(
            {
                "port_code": port,
                "port_name": "Test Port",
                "period": pd.date_range(start, periods=len(values), freq="MS"),
                "teu": values,
                "source": "synthetic:test",
            }
        )
    )
