"""The Diebold-Mariano test for equal forecast accuracy."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIN_ORIGINS = 30


@dataclass(frozen=True)
class DMResult:
    statistic: float  # negative: the first forecast has the lower loss
    p_value: float  # two-sided
    mean_diff: float  # mean(loss_a - loss_b)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 1) -> DMResult:
    """Test whether forecast A's losses differ from B's.

    The losses should be one number per forecast origin (here, per day). The
    variance of their mean uses Newey-West weights with ``lags`` lags, because
    errors on neighbouring days are correlated and ignoring that overstates
    significance. The p-value uses the normal approximation, which is fine for
    the 30 or more days that are required.
    """
    if loss_a.shape != loss_b.shape or loss_a.ndim != 1:
        raise ValueError("loss arrays must be 1-D and the same length")
    n = len(loss_a)
    if n < MIN_ORIGINS:
        raise ValueError(
            f"need at least {MIN_ORIGINS} forecast origins: the normal approximation "
            "overstates significance on fewer"
        )
    if not (np.isfinite(loss_a).all() and np.isfinite(loss_b).all()):
        raise ValueError("losses must be finite")

    d = loss_a - loss_b
    centred = d - d.mean()
    var = float(centred @ centred) / n
    for k in range(1, lags + 1):
        weight = 1.0 - k / (lags + 1.0)
        var += 2.0 * weight * float(centred[k:] @ centred[:-k]) / n
    var = max(var, 1e-18)

    stat = float(d.mean() / math.sqrt(var / n))
    p = math.erfc(abs(stat) / math.sqrt(2.0))
    return DMResult(stat, p, float(d.mean()))
