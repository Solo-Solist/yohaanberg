"""Benchmark for the risk models (spec 07 s5.7): the analytical nonlinear shrinkage of
Ledoit and Wolf (Annals of Statistics 48(5), 2020)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

ROOT5 = math.sqrt(5.0)


def _density(u: FloatArray) -> FloatArray:
    """Epanechnikov kernel with variance 1."""
    return np.asarray(3.0 / (4.0 * ROOT5) * np.maximum(1.0 - u**2 / 5.0, 0.0), dtype=np.float64)


def _hilbert(u: FloatArray) -> FloatArray:
    """Its Hilbert transform; the logarithm has weight 0 where it is infinite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log = (1.0 - u**2 / 5.0) * np.log(np.abs((ROOT5 - u) / (ROOT5 + u)))
    curved = 3.0 / (4.0 * ROOT5 * math.pi) * np.where(np.isfinite(log), log, 0.0)
    return np.asarray(curved - 3.0 * u / (10.0 * math.pi), dtype=np.float64)


def nonlinear_shrinkage(returns: FloatArray) -> FloatArray:
    """Covariance of the columns of ``returns`` (days, names; no gaps, equal weights).
    The eigenvectors are those of the sample covariance, the eigenvalues are corrected
    for the noise in it. Useless with about as many names as days, and refused there."""
    if not np.isfinite(returns).all():
        raise ValueError("the shrinkage estimator needs complete histories")
    days, names = returns.shape
    n = days - 1  # the mean is estimated
    ratio = names / n
    if days < 13 or 0.9 < ratio < 1.1:
        raise ValueError(f"{names} names on {days} days: take a longer or a shorter window")
    x = returns - returns.mean(axis=0)
    values, vectors = np.linalg.eigh(x.T @ x / n)
    values = values[max(0, names - n) :]  # the others are 0
    h = n ** (-1.0 / 3.0)
    width = h * values
    u = (values[:, None] - values) / width
    density = (_density(u) / width).mean(axis=1)
    hilbert = (_hilbert(u) / width).mean(axis=1)
    if names <= n:
        shrunk = values / (
            (math.pi * ratio * values * density) ** 2
            + (1.0 - ratio - math.pi * ratio * values * hilbert) ** 2
        )
    else:
        at_zero = (_hilbert(np.array([-1.0 / h])) / width).mean()
        null = np.full(names - n, 1.0 / (math.pi * (ratio - 1.0) * at_zero))
        shrunk = np.concatenate([null, 1.0 / (math.pi**2 * values * (density**2 + hilbert**2))])
    return np.asarray((vectors * shrunk) @ vectors.T, dtype=np.float64)
