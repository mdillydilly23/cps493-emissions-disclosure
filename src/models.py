"""Estimators that work on the raw feature frame: industry baselines and per-sector models.

Each sets ``uses_raw_frame = True`` so ``make_model_pipeline`` and ``parameter_search``
hand it the feature DataFrame (with Sector and Industry) instead of an encoded array.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import INDUSTRY_COL, RANDOM_STATE, SECTOR_COL
from src.features import unit_aware


class GroupMeanRegressor(RegressorMixin, BaseEstimator):
    """Predict the training mean of the target for each group (default: industry)."""

    uses_raw_frame = True

    def __init__(self, group_col: str = INDUSTRY_COL):
        self.group_col = group_col

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, dtype=float))
        self.means_ = y.groupby(X[self.group_col].to_numpy()).mean()
        self.overall_ = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.group_col].map(self.means_).fillna(self.overall_).to_numpy(dtype=float)


class GroupRateClassifier(ClassifierMixin, BaseEstimator):
    """Score each row with its group's training positive rate (default: industry)."""

    uses_raw_frame = True

    def __init__(self, group_col: str = INDUSTRY_COL):
        self.group_col = group_col

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, dtype=float))
        self.classes_ = np.array([0, 1])
        self.rates_ = y.groupby(X[self.group_col].to_numpy()).mean()
        self.overall_ = float(y.mean())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        rate = X[self.group_col].map(self.rates_).fillna(self.overall_).to_numpy(dtype=float)
        return np.column_stack([1.0 - rate, rate])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _PerSector(BaseEstimator):
    """Fit one model per sector on unit-aware features.

    Sectors differ in which inputs drive emissions (electricity for a retailer,
    fuel and throughput for a mill), so one global slope per column cannot fit them.
    """

    uses_raw_frame = True

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        return unit_aware(X.drop(columns=[SECTOR_COL]))

    def _make_estimator(self):  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def _fit_sectors(self, X: pd.DataFrame, y: np.ndarray):
        # Imported here: preprocess imports this package's features module.
        from src.preprocess import make_preprocessor, split_feature_types

        sectors = X[SECTOR_COL].to_numpy()
        self.models_ = {}
        for sector in np.unique(sectors):
            mask = sectors == sector
            design = self._design(X.loc[mask])
            design = design.loc[:, design.nunique() > 1]
            numeric, categorical = split_feature_types(design, list(design.columns))
            pipe = Pipeline(
                [
                    ("prep", make_preprocessor(numeric, categorical, drop_first=True)),
                    ("model", self._make_estimator()),
                ]
            )
            self.models_[sector] = (list(design.columns), self._fit_one(pipe, design, y[mask]))
        return self

    def _fit_one(self, pipe, design, y):
        return pipe.fit(design, y)

    def _apply(self, X: pd.DataFrame, method: str, width: int, fallback) -> np.ndarray:
        sectors = X[SECTOR_COL].to_numpy()
        out = np.tile(np.asarray(fallback, dtype=float), (len(X), 1)) if width > 1 else np.full(len(X), fallback, dtype=float)
        for sector, (columns, pipe) in self.models_.items():
            mask = sectors == sector
            if mask.any():
                out[mask] = getattr(pipe, method)(self._design(X.loc[mask])[columns])
        return out


class PerSectorLasso(RegressorMixin, _PerSector):
    """One Lasso per sector on log and per-revenue quantities."""

    def __init__(self, alpha: float = 0.002, max_iter: int = 20000):
        self.alpha = alpha
        self.max_iter = max_iter

    def _make_estimator(self):
        return Lasso(alpha=self.alpha, max_iter=self.max_iter)

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        self.overall_ = float(y.mean())
        return self._fit_sectors(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._apply(X, "predict", 1, self.overall_)


class _Constant:
    """Stand-in for a sector whose training rows hold one class only."""

    def __init__(self, rate: float):
        self.rate = rate

    def predict_proba(self, X) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1.0 - self.rate), np.full(len(X), self.rate)])


class PerSectorLogistic(ClassifierMixin, _PerSector):
    """One class-balanced logistic regression per sector on unit-aware features."""

    def __init__(self, C: float = 1.0, max_iter: int = 2000):
        self.C = C
        self.max_iter = max_iter

    def _make_estimator(self):
        return LogisticRegression(
            C=self.C, max_iter=self.max_iter, class_weight="balanced", random_state=RANDOM_STATE
        )

    def _fit_one(self, pipe, design, y):
        if len(np.unique(y)) < 2:
            return _Constant(float(np.mean(y)))
        return pipe.fit(design, y)

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.overall_ = float(y.mean())
        return self._fit_sectors(X, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._apply(X, "predict_proba", 2, [1.0 - self.overall_, self.overall_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
