"""Walk-forward backtesting: refit on the past, forecast the next day, move on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone

from powercast.data import HOURS, Market
from powercast.features import GROUPS, WARMUP, build_features
from powercast.models import MODELS


@dataclass(frozen=True)
class Forecasts:
    y_true: np.ndarray  # hourly prices over the test days
    predictions: dict[str, np.ndarray]  # model -> hourly forecasts, same length

    def errors(self, model: str) -> np.ndarray:
        return self.predictions[model] - self.y_true

    def daily_loss(self, model: str, squared: bool = False) -> np.ndarray:
        """Mean loss per test day, the unit the significance test works on."""
        e = self.errors(model)
        loss = e**2 if squared else np.abs(e)
        return loss.reshape(-1, HOURS).mean(axis=1)

    def mae(self, model: str) -> float:
        return float(np.abs(self.errors(model)).mean())

    def rmse(self, model: str) -> float:
        return float(np.sqrt((self.errors(model) ** 2).mean()))


def walk_forward(
    market: Market,
    model_names: tuple[str, ...] | None = None,
    groups: tuple[str, ...] | None = None,
    test_start_day: int | None = None,
    refit_every: int = 14,
) -> Forecasts:
    """Forecast every day from ``test_start_day`` on, using only earlier days.

    The model is refitted every ``refit_every`` days on all rows strictly before
    the first hour of the day being forecast, then used for the days up to the
    next refit.
    """
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")
    names = model_names or tuple(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        raise ValueError(f"unknown models: {unknown}")
    selected = groups if groups is not None else tuple(GROUPS)
    if any(MODELS[n][1] for n in names) and "price_lags" not in selected:
        raise ValueError("persistence models need the price_lags feature group")

    x, feature_names = build_features(market, selected)
    y = market.price[WARMUP:]
    first_day = test_start_day if test_start_day is not None else (market.days * 3) // 5
    if not WARMUP // HOURS + 14 <= first_day < market.days:
        raise ValueError("test_start_day leaves too little training data or no test days")

    out: dict[str, list[np.ndarray]] = {n: [] for n in names}
    truth: list[np.ndarray] = []
    for block_start in range(first_day, market.days, refit_every):
        block_end = min(block_start + refit_every, market.days)
        train_end = block_start * HOURS - WARMUP  # rows strictly before the block
        lo, hi = train_end, block_end * HOURS - WARMUP
        for n in names:
            model = clone(MODELS[n][0](feature_names)).fit(x[:train_end], y[:train_end])
            out[n].append(model.predict(x[lo:hi]))
        truth.append(y[lo:hi])
    return Forecasts(np.concatenate(truth), {n: np.concatenate(p) for n, p in out.items()})
