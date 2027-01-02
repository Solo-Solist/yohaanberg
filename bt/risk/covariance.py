"""Factor covariance and specific risk of BT-IND1 (spec 07 s5.4 and s5.5). All values
are daily variances; every function sees only the history it is given, oldest first."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.risk.model_config import CovarianceConfig, EigenConfig, SpecificConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

FEW = 20  # returns: fewer say nothing about a volatility
LEAST = 1e-4  # of the largest variance: no eigenfactor has less


def decay(count: int, half_life: float) -> FloatArray:
    """Weights that sum to 1, the last observation the heaviest."""
    weights = 0.5 ** (np.arange(count - 1, -1, -1) / half_life)
    return np.asarray(weights / weights.sum(), dtype=np.float64)


# ---------------------------------------------------------------------- factor covariance


def newey_west_covariance(x: FloatArray, half_life: float, lags: int) -> FloatArray:
    """Exponentially weighted covariance plus ``(1 - l / (lags + 1)) (G_l + G_l')``."""
    w = decay(len(x), half_life)
    z = x - w @ x
    out = z.T @ (z * w[:, None])
    for lag in range(1, min(lags, len(x) - 1) + 1):
        cross = z[:-lag].T @ (z[lag:] * w[lag:, None])
        out += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    return np.asarray(out, dtype=np.float64)


def usual(volatility: FloatArray) -> FloatArray:
    """An industry with too few returns (NaN) moves like the middle one of the others."""
    known = np.isfinite(volatility)
    middle = float(np.median(volatility[known])) if known.any() else 0.0
    return np.where(known, volatility, middle)


def raw_covariance(
    x: FloatArray, config: CovarianceConfig, industries: slice = slice(0)
) -> FloatArray:
    """Volatilities and correlations estimated apart, each with its own half-life.
    ``industries``: columns that may have gaps (NaN). The days that one has tell its
    volatility, the others count as days on which it had nothing to do with the rest."""
    have = np.isfinite(x)
    x, gaps = np.where(have, x, 0.0), ~have.all(axis=0)
    variance = np.diagonal(
        newey_west_covariance(x, config.volatility_half_life, config.volatility_lags)
    )
    slow = newey_west_covariance(x, config.correlation_half_life, config.correlation_lags)
    # the serial correction can push a variance to nothing; keep a tenth of the plain one
    w = decay(len(x), config.volatility_half_life)
    volatility = np.sqrt(np.maximum(variance, 0.1 * (w @ (x - x.mean(axis=0)) ** 2)))
    volatility[gaps] /= np.sqrt(np.maximum(w @ have[:, gaps], 1e-300))
    volatility[gaps & (have.sum(axis=0) < FEW)] = np.nan
    volatility[industries] = usual(volatility[industries])
    spread = np.sqrt(np.maximum(np.diagonal(slow), 1e-300))
    correlation = np.clip(slow / np.outer(spread, spread), -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)
    return np.asarray(correlation * np.outer(volatility, volatility), dtype=np.float64)


def eigen(matrix: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Eigenvalues (rising, none under ``LEAST`` of the largest) and eigenvectors. One is 0: the
    industries sum to nothing. A bias in units of that would be a thousandfold, and from the day
    on which another industry begins those of the past no longer sum to nothing."""
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return np.maximum(values, LEAST * values[-1]), vectors


def eigen_bias(
    covariance: FloatArray,
    observations: int,
    config: CovarianceConfig,
    eigenfactor: EigenConfig,
    seed: int,
) -> FloatArray:
    """``v(k)``: by how much the volatility of the k-th eigenfactor of an estimated
    covariance is understated. Histories are drawn from ``covariance``, the covariance is
    estimated from each with the half-lives of the model, and the true variance of each
    estimated eigenfactor is compared with the estimate."""
    values, vectors = eigen(covariance)
    k = len(values)
    # work in the scale of the factors so that the volatilities can be re-estimated
    root = vectors * np.sqrt(values)
    fast = decay(observations, config.volatility_half_life)
    slow = decay(observations, config.correlation_half_life)
    rng = np.random.default_rng([eigenfactor.seed, seed])
    total = np.zeros(k)
    left = eigenfactor.simulations
    while left:
        batch = min(left, 25)
        left -= batch
        draws = rng.standard_normal((batch, observations, k)) @ root.T
        volatility = np.sqrt(np.einsum("t,mtk->mk", fast, draws**2))
        scatter = np.swapaxes(draws, 1, 2) @ (draws * slow[None, :, None])
        spread = np.sqrt(np.diagonal(scatter, axis1=1, axis2=2))
        ratio = volatility / spread
        estimate = scatter * ratio[:, :, None] * ratio[:, None, :]
        found, axes = np.linalg.eigh(estimate)
        truth = ((np.swapaxes(axes, 1, 2) @ root) ** 2).sum(axis=2)
        total += (truth / np.maximum(found, LEAST * found[:, -1:])).sum(axis=0)
    return np.asarray(np.sqrt(total / eigenfactor.simulations), dtype=np.float64)


def adjust_eigenfactors(covariance: FloatArray, bias: FloatArray, scale: float) -> FloatArray:
    """Each eigenvariance times ``gamma^2`` with ``gamma = scale x (v - 1) + 1``."""
    values, vectors = eigen(covariance)
    gamma = np.maximum(scale * (bias - 1.0) + 1.0, 0.1)
    return np.asarray((vectors * (values * gamma**2)) @ vectors.T, dtype=np.float64)


def regime_multiplier(squared_bias: FloatArray, half_life: float, min_sessions: int) -> float:
    """``lambda^2``: the weighted mean of the squared cross-sectional bias statistics;
    1 until there are ``min_sessions`` of them."""
    if len(squared_bias) < min_sessions:
        return 1.0
    return float(decay(len(squared_bias), half_life) @ squared_bias)


# -------------------------------------------------------------------------- specific risk


def _quartiles(u: FloatArray, count: IntArray) -> tuple[FloatArray, FloatArray]:
    """What ``np.nanpercentile`` gives at 25 and 75, sorting all columns at once."""
    ordered = np.sort(u, axis=0)  # NaN last
    columns = np.arange(u.shape[1])

    def at(share: float) -> FloatArray:
        place = share * (count - 1)
        below = np.floor(place).astype(np.int64)
        above = np.minimum(below + 1, count - 1)
        low, high = ordered[below, columns], ordered[above, columns]
        return np.asarray(low + (place - below) * (high - low), dtype=np.float64)

    return at(0.25), at(0.75)


def specific_volatility(
    u: FloatArray, half_life: float, config: SpecificConfig
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Per name: the time-series volatility (weighted mean of squares times the serial
    correction ``1 + 2 sum (1 - l/(L+1)) rho_l``), the number of observations, and the
    ratio of the plain to the robust standard deviation (1 for a normal, more with fat
    tails). NaN where a name has fewer than 20 returns."""
    have = np.isfinite(u)
    x = np.where(have, u, 0.0)
    count = have.sum(axis=0).astype(np.int64)
    w = decay(len(u), half_life)
    slow = decay(len(u), config.autocorrelation_half_life)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = (w @ x**2) / (w @ have)
        base = (slow @ x**2) / (slow @ have)
        serial = np.ones(u.shape[1])
        for lag in range(1, min(config.lags, len(u) - 1) + 1):
            weight = slow[lag:]
            pairs = weight @ (have[lag:] & have[:-lag])
            rho = (weight @ (x[lag:] * x[:-lag])) / pairs / base
            serial += 2.0 * (1.0 - lag / (config.lags + 1.0)) * np.nan_to_num(rho)
        volatility = np.sqrt(variance * np.maximum(serial, 0.1))
    ratio = np.ones(u.shape[1])
    enough = count >= FEW
    volatility[~enough | ~(volatility > 0)] = np.nan
    if enough.any():
        low, high = _quartiles(u[:, enough], count[enough])
        robust = (high - low) / 1.349
        plain = np.nanstd(u[:, enough], axis=0)
        ratio[enough] = np.divide(plain, robust, out=np.full(len(plain), np.inf), where=robust > 0)
    return volatility, count, ratio


def structural_volatility(
    volatility: FloatArray, good: BoolArray, design: FloatArray, cap: FloatArray
) -> FloatArray | None:
    """Volatility a name of these exposures has: ``E0 exp(X b)`` with ``b`` from a
    regression of the log volatility of the ``good`` names, and ``E0`` such that their
    cap-weighted mean is kept. None with too few good names. The regression is one of the
    distances from the mean, so that an industry without a good name gets that mean."""
    if good.sum() <= design.shape[1] + 10:
        return None
    root, logs = np.sqrt(np.sqrt(cap[good])), np.log(volatility[good])
    away = logs - np.average(logs, weights=root**2)
    b, *_ = np.linalg.lstsq(design[good] * root[:, None], away * root, rcond=None)
    fitted = np.exp(design @ b)
    scale = (cap[good] @ volatility[good]) / (cap[good] @ fitted[good])
    return np.asarray(scale * fitted, dtype=np.float64)


def blend_weight(count: IntArray, ratio: FloatArray, config: SpecificConfig) -> FloatArray:
    """Weight of a name's own history: less for a short one and for fat tails."""
    history = np.clip((count - config.blend_from_sessions) / config.blend_over_sessions, 0.0, 1.0)
    return np.asarray(history * np.minimum(1.0, np.exp(1.0 - ratio)), dtype=np.float64)


@dataclass(frozen=True)
class Shrunk:
    volatility: FloatArray
    intensity: FloatArray  # v: weight of the mean of the size group


def shrink_to_size_group(volatility: FloatArray, cap: FloatArray, groups: int, q: float) -> Shrunk:
    """Bayesian shrinkage towards the cap-weighted mean volatility of the name's size
    group; the further from it relative to the group's spread, the stronger."""
    order = np.argsort(np.argsort(cap, kind="stable"), kind="stable")
    group = order * min(groups, len(cap)) // len(cap)
    out, intensity = volatility.copy(), np.zeros(len(cap))
    for g in range(int(group.max()) + 1):
        own = group == g
        mean = np.average(volatility[own], weights=cap[own])
        away = q * np.abs(volatility[own] - mean)
        total = volatility[own].std() + away
        v = np.divide(away, total, out=np.zeros(len(away)), where=total > 0)
        intensity[own] = v
        out[own] = v * mean + (1.0 - v) * volatility[own]
    return Shrunk(out, intensity)


def specific_risk(
    u: FloatArray, design: FloatArray, cap: FloatArray, half_life: float, config: SpecificConfig
) -> FloatArray:
    """Specific volatility of every name before the regime adjustment: time series,
    blended with the structural model, shrunk."""
    own, count, ratio = specific_volatility(u, half_life, config)
    good = np.isfinite(own) & (count >= config.good_history_sessions)
    model = structural_volatility(own, good, design, cap)
    known = np.isfinite(own)
    if not known.any():
        raise ValueError("no name has a history of specific returns")
    if model is None:
        model = np.full(len(own), np.average(own[known], weights=cap[known]))
    weight = np.where(known, blend_weight(count, ratio, config), 0.0)
    blended = weight * np.where(known, own, 0.0) + (1.0 - weight) * model
    return shrink_to_size_group(blended, cap, config.size_groups, config.shrinkage_q).volatility
