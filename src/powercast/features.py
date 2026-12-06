"""Features for forecasting tomorrow's hourly prices from what is known today.

Every price feature is at least 24 hours old, so a day-ahead forecast never uses
a price that would not yet exist when the forecast is made.
"""

from __future__ import annotations

import numpy as np

from powercast.data import HOURS, Market

PRICE_LAGS = (24, 48, 168)
WARMUP = max(PRICE_LAGS)

GROUPS: dict[str, tuple[str, ...]] = {
    "price_lags": tuple(f"price_lag_{k}" for k in PRICE_LAGS) + ("price_lag_24_mean",),
    "exogenous": ("load_fc", "wind_fc", "residual_load_fc"),
    "calendar": ("hour_sin", "hour_cos", "dow", "weekend"),
}


def build_features(
    market: Market, groups: tuple[str, ...] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Feature matrix for hours ``WARMUP`` onward, and the column names kept."""
    wanted = set(groups) if groups is not None else set(GROUPS)
    unknown = wanted - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")

    n = len(market.price)
    idx = np.arange(WARMUP, n)
    hour, dow = idx % HOURS, (idx // HOURS) % 7

    columns: dict[str, np.ndarray] = {}
    for k in PRICE_LAGS:
        columns[f"price_lag_{k}"] = market.price[idx - k]
    day_before = np.stack([market.price[idx - 24 - j] for j in range(HOURS)])
    columns["price_lag_24_mean"] = day_before.mean(axis=0)
    columns["load_fc"] = market.load_fc[idx]
    columns["wind_fc"] = market.wind_fc[idx]
    columns["residual_load_fc"] = market.load_fc[idx] - market.wind_fc[idx]
    columns["hour_sin"] = np.sin(2 * np.pi * hour / HOURS)
    columns["hour_cos"] = np.cos(2 * np.pi * hour / HOURS)
    columns["dow"] = dow.astype(float)
    columns["weekend"] = (dow >= 5).astype(float)

    names = [c for g in GROUPS if g in wanted for c in GROUPS[g]]
    return np.column_stack([columns[c] for c in names]), names
