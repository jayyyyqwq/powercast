"""The forecasters being compared."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CopyColumn(RegressorMixin, BaseEstimator):
    """Predict by repeating one feature column. Needs no training: this is how
    'same hour yesterday' and 'same hour last week' are expressed."""

    def __init__(self, column: int = 0) -> None:
        self.column = column

    def fit(self, X: np.ndarray, y: np.ndarray) -> CopyColumn:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.column]


def _pipeline(estimator: BaseEstimator) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


# name -> (factory taking the feature names, needs the price_lags group)
Factory = Callable[[list[str]], BaseEstimator]

MODELS: dict[str, tuple[Factory, bool]] = {
    "persistence-24": (lambda names: CopyColumn(names.index("price_lag_24")), True),
    "persistence-168": (lambda names: CopyColumn(names.index("price_lag_168")), True),
    "ridge": (lambda names: _pipeline(Ridge(alpha=1.0)), False),
    "random-forest": (
        lambda names: RandomForestRegressor(
            n_estimators=60, max_depth=12, min_samples_leaf=3, n_jobs=1, random_state=0
        ),
        False,
    ),
    "gradient-boosting": (
        lambda names: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.06, random_state=0
        ),
        False,
    ),
}
