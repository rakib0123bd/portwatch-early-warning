"""Statistical anomaly detection: rolling z-score of monthly throughput."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from portwatch.config import TRAIL_MIN_PERIODS, TRAIL_WINDOW


def trailing_stats(
    series: pd.Series, window: int = TRAIL_WINDOW, min_periods: int = TRAIL_MIN_PERIODS
) -> tuple[pd.Series, pd.Series]:
    """Mean and sample std of the ``window`` values strictly BEFORE each point."""
    prior = series.shift(1).rolling(window, min_periods=min_periods)
    return prior.mean(), prior.std()


def rolling_zscore(
    series: pd.Series, window: int = TRAIL_WINDOW, min_periods: int = TRAIL_MIN_PERIODS
) -> pd.Series:
    """z-score of each value against the trailing window that excludes it."""
    mean, std = trailing_stats(series, window, min_periods)
    return (series - mean) / std.where(std > 0)


class ConstantProbability:
    """Fallback used when a training set contains a single class."""

    def __init__(self, y: np.ndarray) -> None:
        self.p = float((np.sum(y) + 1.0) / (len(y) + 2.0))  # Laplace-smoothed rate

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(len(X), self.p)
        return np.column_stack([1.0 - p, p])


class ZScoreDetector:
    """Statistical detector: latest rolling z-score mapped to a probability.

    The z-score of the most recent observed month (feature ``zscore``) is
    converted into the probability of an elevated month at the forecast
    horizon with a one-variable logistic curve fitted on training rows only.
    """

    name = "stat_zscore"

    def fit(self, train: pd.DataFrame) -> "ZScoreDetector":
        X = train[["zscore"]].fillna(0.0).to_numpy()
        y = train["y"].to_numpy().astype(int)
        if len(np.unique(y)) < 2:
            self.model_ = ConstantProbability(y)
        else:
            self.model_ = LogisticRegression().fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(df[["zscore"]].fillna(0.0).to_numpy())[:, 1]
