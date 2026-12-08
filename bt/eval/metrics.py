"""Performance, signal and calibration metrics with the exact formulas of spec 08 s6
and s5.1 (ticket P2-06).

Conventions, the same everywhere:

- Returns are simple per-period returns. A Sharpe ratio is per period unless the function
  name says annualised; PSR, DSR and MinTRL take per-period Sharpe ratios.
- Standard deviations in ratios use ``ddof=1``. Skewness and kurtosis are population
  moments; kurtosis is raw (a normal distribution has 3).
- A NAV series starts with the value before the first return (``nav_from_returns``).
- Nothing here drops or fills missing values silently: NaN in gives an error, except in
  the cross-sectional signal metrics, which use the pairs where both values exist.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def _series(values: ArrayLike, name: str = "returns", min_length: int = 2) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if len(array) < min_length:
        raise ValueError(f"{name} needs at least {min_length} observations")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contain missing or infinite values")
    return array


# ------------------------------------------------------------------ moments and NAV


def skewness(returns: ArrayLike) -> float:
    """``g3 = mean((R - mu)^3) / sigma^3`` with population moments."""
    r = _series(returns)
    d = r - r.mean()
    return float((d**3).mean() / (d**2).mean() ** 1.5)


def kurtosis(returns: ArrayLike) -> float:
    """Raw kurtosis ``g4 = mean((R - mu)^4) / sigma^4``; a normal distribution has 3."""
    r = _series(returns)
    d = r - r.mean()
    return float((d**4).mean() / (d**2).mean() ** 2)


def nav_from_returns(returns: ArrayLike, start: float = 1.0) -> FloatArray:
    r = _series(returns, min_length=1)
    return np.concatenate([[start], start * np.cumprod(1.0 + r)])


def cagr(nav: ArrayLike, periods: int = 252) -> float:
    """``(NAV_T / NAV_0)^(A / T) - 1``; ``nav`` includes the starting value."""
    n = _series(nav, "nav")
    return float((n[-1] / n[0]) ** (periods / (len(n) - 1)) - 1.0)


@dataclass(frozen=True, slots=True)
class Drawdown:
    max_drawdown: float  # as a positive fraction of the peak
    peak: int  # index of the peak before the deepest trough
    trough: int
    time_to_trough: int  # periods from that peak to the trough
    longest_duration: int  # longest peak-to-recovery; unrecovered counts to the end


def drawdown(nav: ArrayLike) -> Drawdown:
    """``DD_t = 1 - NAV_t / max_{s<=t} NAV_s`` and its durations."""
    n = _series(nav, "nav")
    running = np.maximum.accumulate(n)
    depth = 1.0 - n / running
    trough = int(depth.argmax())
    peak = int(np.flatnonzero(n[: trough + 1] == running[trough])[-1])
    longest, last_peak, under = 0, 0, False
    for i in range(1, len(n)):
        if n[i] >= n[last_peak]:
            if under:
                longest = max(longest, i - last_peak)
            last_peak, under = i, False
        else:
            under = True
    if under:
        longest = max(longest, len(n) - 1 - last_peak)
    return Drawdown(float(depth[trough]), peak, trough, trough - peak, longest)


def calmar(nav: ArrayLike, periods: int = 252) -> float:
    worst = drawdown(nav).max_drawdown
    return math.inf if worst == 0 else cagr(nav, periods) / worst


def var_cvar(returns: ArrayLike, alpha: float = 0.05) -> tuple[float, float]:
    """Historical ``VaR = -q_alpha(R)`` and ``CVaR = -mean(R | R <= q_alpha(R))``."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    r = _series(returns)
    quantile = float(np.quantile(r, alpha))
    return -quantile, -float(r[r <= quantile].mean())


def hit_rate(returns: ArrayLike) -> float:
    return float((_series(returns, min_length=1) > 0).mean())


# ------------------------------------------------------------------ Sharpe and relatives


def sharpe_ratio(excess_returns: ArrayLike) -> float:
    """Per-period Sharpe ratio: ``mean(x) / std(x, ddof=1)``."""
    x = _series(excess_returns)
    spread = x.std(ddof=1)
    if spread == 0:
        raise ValueError("returns have no variation: the Sharpe ratio is not defined")
    return float(x.mean() / spread)


def sharpe_annualised(excess_returns: ArrayLike, periods: int = 252) -> float:
    """IID scaling: ``SR * sqrt(A)``."""
    return sharpe_ratio(excess_returns) * math.sqrt(periods)


def autocorrelation(values: ArrayLike, lag: int) -> float:
    x = _series(values)
    if not 1 <= lag < len(x):
        raise ValueError("lag must be between 1 and the length minus 1")
    d = x - x.mean()
    return float((d[lag:] * d[:-lag]).sum() / (d**2).sum())


def lo_eta(returns: ArrayLike, q: int) -> float:
    """Lo (2002): ``eta(q) = q / sqrt(q + 2 * sum_{k=1..q-1} (q - k) * rho_k)``.

    ``SR(q) = eta(q) * SR_1`` turns a per-period Sharpe ratio into a q-period one when
    returns are autocorrelated; with no autocorrelation ``eta = sqrt(q)``.
    """
    if q < 1:
        raise ValueError("q must be at least 1")
    weighted = sum((q - k) * autocorrelation(returns, k) for k in range(1, q))
    return q / math.sqrt(q + 2.0 * weighted)


def sharpe_se_iid(sharpe: float, observations: int) -> float:
    """Lo (2002), IID normal: ``sqrt((1 + SR^2 / 2) / T)``, per-period Sharpe."""
    return math.sqrt((1.0 + sharpe**2 / 2.0) / observations)


def _sharpe_variance_factor(sharpe: float, skew: float, kurt: float) -> float:
    factor = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2
    if factor <= 0:
        raise ValueError("skewness and kurtosis give a non-positive Sharpe variance")
    return factor


def sharpe_se_nonnormal(sharpe: float, observations: int, skew: float, kurt: float) -> float:
    """``sqrt((1 - g3*SR + ((g4 - 1)/4)*SR^2) / (T - 1))``: the PSR denominator."""
    return math.sqrt(_sharpe_variance_factor(sharpe, skew, kurt) / (observations - 1))


def _bartlett_covariance(columns: FloatArray, lags: int) -> FloatArray:
    """Newey-West long-run covariance of demeaned columns, Bartlett weights."""
    count = len(columns)
    total = columns.T @ columns / count
    for j in range(1, lags + 1):
        gamma = columns[j:].T @ columns[:-j] / count
        total = total + (1.0 - j / (lags + 1.0)) * (gamma + gamma.T)
    return np.asarray(total, dtype=np.float64)


def sharpe_se_hac(excess_returns: ArrayLike, lags: int) -> float:
    """Lo (2002), non-IID: delta method on (mean, variance) with a Newey-West
    covariance of their moment conditions. ``lags = 0`` gives the non-normal IID
    formula with ``T`` in place of ``T - 1``."""
    x = _series(excess_returns)
    if not 0 <= lags < len(x):
        raise ValueError("lags must be between 0 and the length minus 1")
    mu, variance = x.mean(), x.var()
    moments = np.column_stack([x - mu, (x - mu) ** 2 - variance])
    covariance = _bartlett_covariance(moments, lags)
    sigma = math.sqrt(variance)
    gradient = np.array([1.0 / sigma, -mu / (2.0 * sigma**3)])
    return math.sqrt(float(gradient @ covariance @ gradient) / len(x))


def sortino_annualised(returns: ArrayLike, mar: float = 0.0, periods: int = 252) -> float:
    """``mean(R - MAR) / sqrt(mean(min(0, R - MAR)^2)) * sqrt(A)``; downside deviation
    over all periods."""
    r = _series(returns) - mar
    downside = math.sqrt(float((np.minimum(r, 0.0) ** 2).mean()))
    return math.inf if downside == 0 else float(r.mean()) / downside * math.sqrt(periods)


def information_ratio(returns: ArrayLike, benchmark: ArrayLike, periods: int = 252) -> float:
    return sharpe_annualised(_active(returns, benchmark), periods)


def tracking_error(returns: ArrayLike, benchmark: ArrayLike, periods: int = 252) -> float:
    return float(_active(returns, benchmark).std(ddof=1)) * math.sqrt(periods)


def _active(returns: ArrayLike, benchmark: ArrayLike) -> FloatArray:
    r, b = _series(returns), _series(benchmark, "benchmark returns")
    if len(r) != len(b):
        raise ValueError("returns and benchmark returns must be equally long")
    return r - b


def beta(returns: ArrayLike, benchmark: ArrayLike) -> tuple[float, float]:
    """OLS beta of the returns on the benchmark, and their correlation."""
    r, b = _series(returns), _series(benchmark, "benchmark returns")
    if len(r) != len(b):
        raise ValueError("returns and benchmark returns must be equally long")
    covariance = np.cov(r, b, ddof=1)
    return (
        float(covariance[0, 1] / covariance[1, 1]),
        float(covariance[0, 1] / math.sqrt(covariance[0, 0] * covariance[1, 1])),
    )


# ------------------------------------------------------------------ selection-aware Sharpe


def probabilistic_sharpe_ratio(
    sharpe: float, observations: int, skew: float, kurt: float, benchmark_sharpe: float = 0.0
) -> float:
    """``PSR(SR*) = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + ((g4 - 1)/4)*SR^2))``."""
    if observations < 2:
        raise ValueError("observations must be at least 2")
    z = (sharpe - benchmark_sharpe) / sharpe_se_nonnormal(sharpe, observations, skew, kurt)
    return _NORMAL.cdf(z)


def expected_max_sharpe(trials: int, variance: float) -> float:
    """False Strategy Theorem: the expected best per-period Sharpe ratio among
    ``trials`` independent strategies with no skill, given the variance of the Sharpe
    ratios across trials::

        sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/K) + gamma * Phi^-1(1 - 1/(K*e)))
    """
    if trials < 2:
        raise ValueError("the expected maximum needs at least 2 trials")
    if variance < 0:
        raise ValueError("variance must not be negative")
    spread = (1.0 - EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / trials)
    spread += EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (trials * math.e))
    return math.sqrt(variance) * spread


def deflated_sharpe_ratio(
    sharpe: float, observations: int, skew: float, kurt: float, *, trials: int, variance: float
) -> float:
    """``DSR = PSR(SR0)`` with ``SR0`` the expected maximum under no skill. With one
    trial there is nothing to deflate and the threshold is zero."""
    threshold = 0.0 if trials == 1 else expected_max_sharpe(trials, variance)
    return probabilistic_sharpe_ratio(sharpe, observations, skew, kurt, threshold)


def min_track_record_length(
    sharpe: float, skew: float, kurt: float, benchmark_sharpe: float = 0.0, alpha: float = 0.05
) -> float:
    """Periods needed for ``PSR(SR*) >= 1 - alpha``::

    1 + (1 - g3*SR + ((g4 - 1)/4)*SR^2) * (Phi^-1(1 - alpha) / (SR - SR*))^2
    """
    if sharpe <= benchmark_sharpe:
        return math.inf
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    z = _NORMAL.inv_cdf(1.0 - alpha)
    factor = _sharpe_variance_factor(sharpe, skew, kurt)
    return 1.0 + factor * (z / (sharpe - benchmark_sharpe)) ** 2


def min_backtest_length_years(trials: int, expected_max_annual_sharpe: float) -> float:
    """Years of data below which the best of ``trials`` skill-less strategies is
    expected to show the given annualised Sharpe ratio (Bailey et al. 2014)."""
    if expected_max_annual_sharpe <= 0:
        raise ValueError("the Sharpe ratio must be positive")
    return (expected_max_sharpe(trials, 1.0) / expected_max_annual_sharpe) ** 2


# ------------------------------------------------------------------ signal statistics


def ranks(values: ArrayLike) -> FloatArray:
    """Ranks from 1, ties sharing their average rank."""
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x))
    ordered = x[order]
    start = 0
    for end in range(1, len(x) + 1):
        if end == len(x) or ordered[end] != ordered[start]:
            out[order[start:end]] = (start + end + 1) / 2.0
            start = end
    return out


def _pairs(a: ArrayLike, b: ArrayLike) -> tuple[FloatArray, FloatArray]:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("the two cross-sections must be one-dimensional and equally long")
    both = np.isfinite(x) & np.isfinite(y)
    return x[both], y[both]


def _correlation(x: FloatArray, y: FloatArray) -> float:
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def winsorise(values: FloatArray, lower: float = 1.0, upper: float = 99.0) -> FloatArray:
    low, high = np.percentile(values, [lower, upper])
    return np.clip(values, low, high)


def information_coefficient(signal: ArrayLike, forward_return: ArrayLike) -> float:
    """Pearson correlation over one date's cross-section, both sides winsorised at the
    1st and 99th percentile of that date. NaN with fewer than three pairs."""
    s, r = _pairs(signal, forward_return)
    if len(s) < 3:
        return math.nan
    return _correlation(winsorise(s), winsorise(r))


def rank_ic(signal: ArrayLike, forward_return: ArrayLike) -> float:
    """Spearman correlation over one date's cross-section."""
    s, r = _pairs(signal, forward_return)
    return _correlation(ranks(s), ranks(r))


def newey_west_lag(observations: int, horizon: int = 1) -> int:
    """``max(h - 1, floor(4 * (T / 100)^(2/9)))``."""
    return max(horizon - 1, int(4.0 * (observations / 100.0) ** (2.0 / 9.0)))


def newey_west_variance(values: ArrayLike, lags: int) -> float:
    """``g0 + 2 * sum_{j=1..m} (1 - j/(m+1)) * g_j`` with ``g_j`` the autocovariance."""
    x = _series(values, "values")
    if not 0 <= lags < len(x):
        raise ValueError("lags must be between 0 and the length minus 1")
    return float(_bartlett_covariance((x - x.mean())[:, None], lags)[0, 0])


def mean_t_stat(values: ArrayLike, lags: int | None = None, horizon: int = 1) -> float:
    """``t = mean / sqrt(S_NW / T)``; the lag defaults to ``newey_west_lag``."""
    x = _series(values, "values")
    m = newey_west_lag(len(x), horizon) if lags is None else lags
    return float(x.mean() / math.sqrt(newey_west_variance(x, min(m, len(x) - 1)) / len(x)))


def icir(ic_series: ArrayLike, periods: int | None = None, horizon: int = 1) -> float:
    """``mean(IC) / std(IC)``; with ``periods``, annualised by ``sqrt(A / h)`` (valid
    for non-overlapping dates only)."""
    ratio = sharpe_ratio(ic_series)
    return ratio if periods is None else ratio * math.sqrt(periods / horizon)


def half_life(ic_by_lag: Mapping[int, float]) -> int | None:
    """Smallest lag with ``IC(L) <= IC(0) / 2``; None if the IC never halves."""
    if 0 not in ic_by_lag:
        raise ValueError("the IC at lag 0 is needed")
    for lag in sorted(ic_by_lag):
        if lag > 0 and ic_by_lag[lag] <= ic_by_lag[0] / 2.0:
            return lag
    return None


def quantile_returns(signal: ArrayLike, forward_return: ArrayLike, buckets: int = 5) -> FloatArray:
    """Mean forward return of each signal bucket, lowest signal first, equal counts
    (the first buckets take the remainder)."""
    s, r = _pairs(signal, forward_return)
    if len(s) < buckets:
        raise ValueError("fewer securities than buckets")
    order = np.argsort(s, kind="mergesort")
    return np.array([float(r[part].mean()) for part in np.array_split(order, buckets)])


def quantile_spread(signal: ArrayLike, forward_return: ArrayLike, buckets: int = 5) -> float:
    means = quantile_returns(signal, forward_return, buckets)
    return float(means[-1] - means[0])


def monotonicity(bucket_means: ArrayLike) -> float:
    """Spearman correlation of the bucket number with the bucket's mean return."""
    means = np.asarray(bucket_means, dtype=np.float64)
    return _correlation(np.arange(1.0, len(means) + 1.0), ranks(means))


def coverage(signal: ArrayLike, in_universe: ArrayLike) -> float:
    """Share of the universe with a valid signal."""
    members = np.asarray(in_universe, dtype=bool)
    if not members.any():
        raise ValueError("the universe is empty")
    valid = np.isfinite(np.asarray(signal, dtype=np.float64)) & members
    return float(valid.sum() / members.sum())


def turnover(target_weights: ArrayLike, drifted_weights: ArrayLike) -> float:
    """One-sided: ``0.5 * sum |w - w~|`` with ``w~`` the weights before trading."""
    w, before = np.asarray(target_weights, float), np.asarray(drifted_weights, float)
    return 0.5 * float(np.abs(w - before).sum())


# ------------------------------------------------------------------ calibration


def brier_score(probabilities: ArrayLike, outcomes: ArrayLike) -> float:
    p, y = _probabilities(probabilities, outcomes)
    return float(((p - y) ** 2).mean())


def brier_skill_score(probabilities: ArrayLike, outcomes: ArrayLike) -> float:
    """``1 - BS / BS_clim`` with ``BS_clim = ybar * (1 - ybar)``."""
    _, y = _probabilities(probabilities, outcomes)
    climatology = float(y.mean() * (1.0 - y.mean()))
    if climatology == 0:
        raise ValueError("all outcomes are equal: the skill score is not defined")
    return 1.0 - brier_score(probabilities, outcomes) / climatology


def _probabilities(probabilities: ArrayLike, outcomes: ArrayLike) -> tuple[FloatArray, FloatArray]:
    p, y = _series(probabilities, "probabilities", 1), _series(outcomes, "outcomes", 1)
    if len(p) != len(y):
        raise ValueError("probabilities and outcomes must be equally long")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be between 0 and 1")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("outcomes must be 0 or 1")
    return p, y


@dataclass(frozen=True, slots=True)
class Calibration:
    ece: float
    mce: float
    confidence: tuple[float, ...]  # mean probability of each non-empty bin
    accuracy: tuple[float, ...]  # share of positive outcomes in it
    counts: tuple[int, ...]


def calibration(
    probabilities: ArrayLike,
    outcomes: ArrayLike,
    bins: int = 10,
    binning: Literal["width", "mass"] = "width",
) -> Calibration:
    """``ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)|`` and ``MCE = max_m`` of the
    same gap, over equal-width bins of the probability or equal-count bins. The bin
    table is what a reliability diagram plots, counts included."""
    p, y = _probabilities(probabilities, outcomes)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    if binning == "width":
        index = np.minimum((p * bins).astype(np.int64), bins - 1)
        groups = [np.flatnonzero(index == m) for m in range(bins)]
    else:
        groups = list(np.array_split(np.argsort(p, kind="mergesort"), bins))
    confidence, accuracy, counts = [], [], []
    for group in groups:
        if len(group):
            confidence.append(float(p[group].mean()))
            accuracy.append(float(y[group].mean()))
            counts.append(len(group))
    gaps = np.abs(np.array(accuracy) - np.array(confidence))
    weights = np.array(counts) / len(p)
    return Calibration(
        float((weights * gaps).sum()),
        float(gaps.max()),
        tuple(confidence),
        tuple(accuracy),
        tuple(counts),
    )


# ------------------------------------------------------------------ regression, costs, capacity


@dataclass(frozen=True, slots=True)
class Regression:
    coefficients: tuple[float, ...]  # intercept first
    t_stats: tuple[float, ...]  # Newey-West
    r_squared: float


def ols_newey_west(y: ArrayLike, regressors: ArrayLike, lags: int) -> Regression:
    """``y = a + b'x + e`` by least squares with Newey-West standard errors (factor
    attribution: annualise the intercept by the number of periods)."""
    target = _series(y, "y", 3)
    x = np.asarray(regressors, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    if len(x) != len(target) or not np.isfinite(x).all():
        raise ValueError("regressors must be finite and as long as y")
    design = np.column_stack([np.ones(len(target)), x])
    if len(target) <= design.shape[1]:
        raise ValueError("more coefficients than observations")
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    bread = np.linalg.inv(design.T @ design / len(target))
    meat = _bartlett_covariance(design * residual[:, None], lags)
    covariance = bread @ meat @ bread / len(target)
    total = float(((target - target.mean()) ** 2).sum())
    return Regression(
        tuple(float(c) for c in coefficients),
        tuple(
            float(c / math.sqrt(v)) for c, v in zip(coefficients, np.diag(covariance), strict=True)
        ),
        1.0 - float((residual**2).sum()) / total if total else math.nan,
    )


def cost_drag(
    gross_returns: ArrayLike, net_returns: ArrayLike, periods: int = 252
) -> tuple[float, float]:
    """``SR_gross - SR_net`` (annualised) and the annual cost in basis points of NAV."""
    gross, net = _series(gross_returns), _series(net_returns)
    if len(gross) != len(net):
        raise ValueError("gross and net returns must be equally long")
    drag = sharpe_annualised(gross, periods) - sharpe_annualised(net, periods)
    return drag, float((gross - net).mean()) * periods * 1e4


def capacity(aum: Sequence[float], net_sharpe: Sequence[float], keep: float = 0.7) -> float | None:
    """``capacity_70``: the largest AUM whose net Sharpe ratio is still at least
    ``keep`` times that of the smallest AUM; None if the smallest has no positive one."""
    if len(aum) != len(net_sharpe) or not aum:
        raise ValueError("aum and net_sharpe must be equally long and not empty")
    pairs = sorted(zip(aum, net_sharpe, strict=True))
    base = pairs[0][1]
    if base <= 0:
        return None
    return max(size for size, ratio in pairs if ratio >= keep * base)
