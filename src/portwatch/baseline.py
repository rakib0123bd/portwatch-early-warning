"""Historical-average (seasonal) baseline.

The baseline answers "how often was this port elevated in this calendar month
in the past?" and uses nothing else.  Every other detector must be compared
against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalBaseline:
    """Climatological event frequency by port and calendar month.

    With ``pos``/``n`` the count of elevated / all training months:

        p_global          = pos / n                              (all rows)
        p_month[m]        = (pos_m + p_global) / (n_m + 1)        (all ports)
        p[port, m]        = (pos_pm + k * p_month[m]) / (n_pm + k)

    The shrinkage weight ``k`` (default 2 pseudo-observations) keeps the
    estimate sensible when a port has only one or two years of history.
    """

    name = "baseline_seasonal"

    def __init__(self, shrinkage: float = 2.0) -> None:
        self.shrinkage = shrinkage

    def fit(self, train: pd.DataFrame) -> "SeasonalBaseline":
        d = pd.DataFrame(
            {
                "port_code": train["port_code"].to_numpy(),
                "month": pd.to_datetime(train["target_period"]).dt.month.to_numpy(),
                "y": train["y"].to_numpy().astype(float),
            }
        )
        self.p_global_ = float(d["y"].mean())
        by_month = d.groupby("month")["y"].agg(["sum", "count"])
        self.p_month_ = ((by_month["sum"] + self.p_global_) / (by_month["count"] + 1.0)).to_dict()
        by_pm = d.groupby(["port_code", "month"])["y"].agg(["sum", "count"])
        self.counts_ = {idx: (row["sum"], row["count"]) for idx, row in by_pm.iterrows()}
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        months = pd.to_datetime(df["target_period"]).dt.month.to_numpy()
        out = np.empty(len(df))
        for i, (port, month) in enumerate(zip(df["port_code"].to_numpy(), months)):
            p_month = self.p_month_.get(int(month), self.p_global_)
            pos, n = self.counts_.get((port, int(month)), (0.0, 0.0))
            out[i] = (pos + self.shrinkage * p_month) / (n + self.shrinkage)
        return out


def seasonal_expected_teu(df: pd.DataFrame) -> pd.Series:
    """Historical-average TEU for the same port and calendar month, prior years only.

    Returned Series is aligned with ``df``; the first year of each port is NaN.
    """
    month = pd.to_datetime(df["period"]).dt.month
    return df.groupby([df["port_code"], month])["teu"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
