"""Hourly market data: synthetic, or from a CSV."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HOURS = 24


@dataclass(frozen=True)
class Market:
    """Hourly series starting at midnight. ``load_fc`` and ``wind_fc`` are the
    day-ahead forecasts that would be known when the price is forecast."""

    price: np.ndarray
    load_fc: np.ndarray
    wind_fc: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.price)
        if n == 0 or n % HOURS != 0:
            raise ValueError("a market needs whole days of hourly data")
        if len(self.load_fc) != n or len(self.wind_fc) != n:
            raise ValueError("price, load_fc and wind_fc must be the same length")
        if not all(np.isfinite(a).all() for a in (self.price, self.load_fc, self.wind_fc)):
            raise ValueError("data must be finite")

    @property
    def days(self) -> int:
        return len(self.price) // HOURS


def synthetic_market(days: int = 420, seed: int = 0) -> Market:
    """A market where price follows demand and wind, plus daily and weekly cycles,
    autocorrelated noise and occasional scarcity spikes."""
    rng = np.random.default_rng(seed)
    n = days * HOURS
    t = np.arange(n)
    hour, dow = t % HOURS, (t // HOURS) % 7

    daily = np.sin(2 * np.pi * (hour - 6) / HOURS)
    weekend = (dow >= 5).astype(float)
    load = (
        60
        + 12 * daily
        - 8 * weekend
        + 4 * np.sin(2 * np.pi * t / (HOURS * 365))
        + rng.normal(0, 2, n)
    )

    wind = np.zeros(n)
    shocks = rng.normal(0, 1.2, n)
    for i in range(1, n):
        wind[i] = 0.97 * wind[i - 1] + shocks[i]
    wind = np.clip(15 + 4 * wind, 0, None)

    noise = np.zeros(n)
    eps = rng.normal(0, 3, n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + eps[i]

    scarcity = np.maximum(load - wind - 55, 0)
    price = 30 + 1.1 * (load - 60) - 0.9 * (wind - 15) + 0.04 * scarcity**2 + noise
    spikes = (rng.random(n) < 0.01) & (scarcity > 5)
    price = np.maximum(price + spikes * rng.uniform(20, 60, n), 1.0)

    # What is known the day before: the truth, blurred.
    load_fc = load + rng.normal(0, 1.5, n)
    wind_fc = np.clip(wind + rng.normal(0, 1.5, n), 0, None)
    return Market(price, load_fc, wind_fc)


def read_csv(path: Path) -> Market:
    """Columns ``price,load_forecast,wind_forecast``, one row per hour from midnight."""
    needed = ("price", "load_forecast", "wind_forecast")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if any(c not in (reader.fieldnames or []) for c in needed):
            raise ValueError(f"{path} needs the columns {', '.join(needed)}")
        columns: dict[str, list[float]] = {c: [] for c in needed}
        for line_no, row in enumerate(reader, start=2):
            for c in needed:
                cell = row.get(c)
                try:
                    columns[c].append(float(cell))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    raise ValueError(f"{path} line {line_no}, column {c!r}: {cell!r}") from None
    if not columns["price"]:
        raise ValueError(f"{path} has no rows")
    return Market(*(np.array(columns[c]) for c in needed))
