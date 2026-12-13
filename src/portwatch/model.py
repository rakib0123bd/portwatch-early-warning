"""Machine-learning detectors (scikit-learn) with fixed, untuned hyper-parameters."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from portwatch.baseline import SeasonalBaseline
from portwatch.config import SEED
from portwatch.detectors import ConstantProbability, ZScoreDetector
from portwatch.features import FEATURES


class MLDetector:
    """Probability of an elevated month at the forecast horizon.

    ``kind="logistic"``: median imputation -> standardisation -> L2 logistic
    regression (scikit-learn default strength, C = 1).  Transparent; this is PortWatch's primary model.
    ``kind="gbm"``: median imputation -> gradient boosting (100 trees, depth 2,
    learning rate 0.05).  Reported as a secondary model.
    """

    def __init__(self, kind: str = "logistic") -> None:
        if kind not in ("logistic", "gbm"):
            raise ValueError(f"unknown model kind: {kind}")
        self.kind = kind
        self.name = f"ml_{kind}"

    def _pipeline(self) -> Pipeline:
        if self.kind == "logistic":
            return Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000)),  # default L2 penalty, C = 1
                ]
            )
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100, max_depth=2, learning_rate=0.05, random_state=SEED
                    ),
                ),
            ]
        )

    def fit(self, train: pd.DataFrame) -> "MLDetector":
        X = train[FEATURES].to_numpy(dtype=float)
        y = train["y"].to_numpy().astype(int)
        self.single_class_ = len(np.unique(y)) < 2
        self.model_ = ConstantProbability(y) if self.single_class_ else self._pipeline().fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(df[FEATURES].to_numpy(dtype=float))[:, 1]

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-feature log-odds contributions (logistic model only).

        contribution = coefficient x standardised feature value, i.e. how far
        each feature pushes the score above/below an average training month.
        """
        if self.kind != "logistic" or self.single_class_:
            return pd.DataFrame(0.0, index=df.index, columns=FEATURES)
        X = df[FEATURES].to_numpy(dtype=float)
        Z = self.model_[:-1].transform(X)
        return pd.DataFrame(Z * self.model_[-1].coef_[0], index=df.index, columns=FEATURES)


def make_detectors() -> dict[str, object]:
    """Fresh instances of every detector, keyed by name (baseline first)."""
    dets = [SeasonalBaseline(), ZScoreDetector(), MLDetector("logistic"), MLDetector("gbm")]
    return {d.name: d for d in dets}


def save_model(model: object, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path | str) -> object:
    return joblib.load(path)
