"""Value at risk of a book by filtered historical simulation, and its backtest (spec 07
s6.2; ticket P3-12).

``filter_history`` once -> ``scenarios`` per day -> ``value_at_risk`` per book. Each day
of the sample is divided by the volatility that was expected for it and multiplied by
today's. Losses are positive, as fractions of NAV.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.special import xlogy

from bt.risk.covariance import usual
from bt.risk.exposures import Exposures
from bt.risk.factor_returns import FactorReturns
from bt.risk.model import Snapshot
from bt.risk.scenario_config import VarConfig

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

VAR_LEVEL, CVAR_LEVEL = 0.99, 0.975


# --------------------------------------------------------------------------- the sample


def ewma_volatility(x: FloatArray, decay: float, min_observations: int) -> FloatArray:
    """``(sessions + 1, series)``: row ``t`` is the volatility expected for session ``t``
    from those before it, so the last row is for the next session. Equal weights until
    there are ``1 / (1 - decay)`` returns; a missing return changes nothing."""
    out = np.full((len(x) + 1, x.shape[1]), np.nan)
    variance, count = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for t, row in enumerate(x):
        seen = np.isfinite(row)
        count += seen
        weight = np.maximum(1.0 / np.maximum(count, 1.0), 1.0 - decay)
        variance = np.where(seen, variance + weight * (row**2 - variance), variance)
        out[t + 1] = np.where(count >= min_observations, np.sqrt(variance), np.nan)
    return out


def _borrowed(shocks: FloatArray) -> FloatArray:
    """A name or an industry without a shock on a day gets that of another one on the same
    day; otherwise its risk would be missing from that day."""
    out = shocks.copy()
    for row in out:
        known = np.isfinite(row)
        have, lack = np.flatnonzero(known), np.flatnonzero(~known)
        if len(have):
            row[lack] = row[have[lack % len(have)]]
    return out


@dataclass(frozen=True)
class FilteredHistory:
    dates: tuple[dt.date, ...]
    factor: FloatArray  # (sessions, factors): country, every industry group, styles
    factor_volatility: FloatArray  # (sessions + 1, factors), see ``ewma_volatility``
    factor_shock: FloatArray  # over the expected volatility, complete
    specific: FloatArray  # (sessions, names)
    specific_shock: FloatArray  # over the expected volatility, complete
    groups: int


def filter_history(
    returns: FactorReturns, dates: Sequence[dt.date], config: VarConfig
) -> FilteredHistory:
    if len(dates) != len(returns.country):
        raise ValueError(f"{len(dates)} dates for {len(returns.country)} sessions")
    groups = returns.group.shape[1]
    every, industry = np.arange(groups), slice(1, 1 + groups)
    moved = returns.moved(slice(None), every)
    volatility = ewma_volatility(moved, config.decay, config.min_observations)
    own = ewma_volatility(returns.specific, config.decay, config.min_observations)[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        shock, factor_shock = returns.specific / own, moved / volatility[:-1]
    factor_shock[:, industry] = np.nan_to_num(_borrowed(factor_shock[:, industry]))
    volatility[:, industry] = np.array([usual(row) for row in volatility[:, industry]])
    return FilteredHistory(
        tuple(dates),
        returns.columns(slice(None), every),
        volatility,
        factor_shock,
        returns.specific,
        _borrowed(np.where(np.isfinite(shock), shock, np.nan)),
        groups,
    )


@dataclass(frozen=True)
class Scenarios:
    """The sample for the names and factors of one snapshot, one row per day."""

    factor: FloatArray
    specific: FloatArray
    plain_factor: FloatArray  # as they were, not filtered
    plain_specific: FloatArray
    run: IntArray  # days that follow one another share a number


def scenarios(
    history: FilteredHistory, exposures: Exposures, snapshot: Snapshot, config: VarConfig
) -> Scenarios:
    """The last ``window_sessions`` days up to the day of ``snapshot`` and the stressed
    windows before it. Factors move with their own fast volatility, specific returns with
    the specific risk of the model."""
    last = snapshot.row
    dates = np.array(history.dates[: last + 1], dtype="datetime64[D]")
    chosen = np.arange(last + 1) > last - config.window_sessions
    for window in config.stressed_windows:
        chosen |= (dates >= np.datetime64(window.start)) & (dates <= np.datetime64(window.end))
    expected = history.factor_volatility
    chosen &= np.isfinite(history.factor[: last + 1, 0]) & np.isfinite(expected[: last + 1, 0])
    rows = np.flatnonzero(chosen)
    if len(rows) < config.min_sessions:
        raise ValueError(f"{len(rows)} days in the sample; {config.min_sessions} are needed")
    active = np.unique(exposures.group[last, snapshot.names])
    styles = np.arange(1 + history.groups, history.factor.shape[1])
    columns = np.concatenate([[0], 1 + active, styles])
    raw = history.factor[np.ix_(rows, columns)]
    # A volatility from about 30 days is noisy, which makes the shocks some 5% too large.
    # Factors get that noise back with today's volatility; the model's specific risk is
    # not noisy, so these shocks are brought to variance 1 first.
    own = history.specific_shock[np.ix_(rows, snapshot.names)]
    own = own * np.sqrt(snapshot.specific_variance / (own**2).mean(axis=0))
    plain = history.specific[np.ix_(rows, snapshot.names)]
    return Scenarios(
        history.factor_shock[np.ix_(rows, columns)] * expected[last + 1, columns],
        own,
        raw,
        np.where(np.isfinite(plain), plain, own),
        np.cumsum(np.diff(rows, prepend=rows[0]) > 1),
    )


# ------------------------------------------------------------------------------ measures


def tail(a: FloatArray, b: FloatArray, share: float) -> tuple[float, float]:
    """Loss that is exceeded with probability ``share``, and the mean loss beyond it, of
    ``a + b`` over every pairing of the two samples. That is what a bootstrap of ``b``
    tends to with many draws. The quantile is found by bisection on the count of pairs."""
    a, b = np.sort(a), np.sort(b)
    below = np.concatenate([[0.0], np.cumsum(b)])
    wanted = share * len(a) * len(b)
    low, high = float(a[0] + b[0]), float(a[-1] + b[-1])
    for _ in range(40):  # to about 1e-13 of NAV
        middle = 0.5 * (low + high)
        if np.searchsorted(b, middle - a, side="right").sum() >= wanted:
            high = middle
        else:
            low = middle
    count = np.searchsorted(b, high - a, side="right")
    total = float(count @ a + below[count].sum())
    return 0.0 - high, 0.0 - (total - (float(count.sum()) - wanted) * high) / wanted


def cornish_fisher(z: float, skew: float, excess_kurtosis: float) -> float:
    """The normal quantile ``z`` corrected for skew and fat tails. NaN when the correction
    does not rise all the way from the middle to ``z``: it is no quantile then."""
    s, k = skew, excess_kurtosis
    path = np.linspace(z, 0.0, 50)
    slope = (k / 8 - s**2 / 6) * path**2 + s / 3 * path + 1 - k / 8 + 5 * s**2 / 36
    if (slope <= 0).any():
        return float("nan")
    return z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36


def _shape(a: FloatArray, b: FloatArray) -> tuple[float, float]:
    """Skew and excess kurtosis of the sum of two independent samples."""
    second = third = fourth = 0.0
    for x in (a, b):
        x = x - x.mean()
        v = float((x**2).mean())
        second, third = second + v, third + float((x**3).mean())
        fourth += float((x**4).mean()) - 3 * v**2
    return (third / second**1.5, fourth / second**2) if second > 0 else (0.0, 0.0)


def _sums(values: FloatArray, run: IntArray, sessions: int) -> FloatArray:
    """Overlapping sums of ``sessions`` days, never across a gap in the sample."""
    windows = np.lib.stride_tricks.sliding_window_view(values, sessions).sum(axis=-1)
    return np.asarray(windows[run[sessions - 1 :] == run[: len(run) - sessions + 1]])


@dataclass(frozen=True)
class VarReport:
    var: float  # one day, 99%
    cvar: float  # one day, 97.5%
    long_var: float  # over ``long_horizon_sessions``
    long_cvar: float
    plain_var: float  # one day, returns as they were
    plain_cvar: float
    parametric_var: float  # volatility of the risk model, Cornish-Fisher
    sessions: int  # days in the sample


def value_at_risk(
    sample: Scenarios, snapshot: Snapshot, weights: FloatArray, config: VarConfig
) -> VarReport:
    """``weights`` in the name order of ``snapshot``, index futures looked through; for a
    long-only book less the benchmark."""
    loads = weights @ snapshot.exposures
    common, own = sample.factor @ loads, sample.specific @ weights
    n = config.long_horizon_sessions
    far = _sums(common, sample.run, n), _sums(own, sample.run, n)
    plain = sample.plain_factor @ loads + sample.plain_specific @ weights
    nothing = np.zeros(1)
    normal = float(stats.norm.ppf(1 - VAR_LEVEL))
    return VarReport(
        tail(common, own, 1 - VAR_LEVEL)[0],
        tail(common, own, 1 - CVAR_LEVEL)[1],
        tail(*far, 1 - VAR_LEVEL)[0],
        tail(*far, 1 - CVAR_LEVEL)[1],
        tail(plain, nothing, 1 - VAR_LEVEL)[0],
        tail(plain, nothing, 1 - CVAR_LEVEL)[1],
        -float(snapshot.volatility(weights)) * cornish_fisher(normal, *_shape(common, own)),
        len(common),
    )


# ------------------------------------------------------------------------------ backtest


@dataclass(frozen=True)
class VarBacktest:
    sessions: int
    exceptions: int
    kupiec_p: float  # is their number right?
    independence_p: float  # Christoffersen: do they come one after the other?
    coverage_p: float  # both together
    light: Literal["green", "amber", "red"]  # of the last ``backtest_sessions``


def backtest_var(returns: FloatArray, var: FloatArray, config: VarConfig) -> VarBacktest:
    """``returns`` of the book against the 99% ``var`` forecast the day before."""
    if returns.shape != var.shape or len(returns) < 2:
        raise ValueError("returns and VaR need the same length, at least two sessions")
    if not (np.isfinite(returns).all() and np.isfinite(var).all()):
        raise ValueError("returns and VaR must be finite")
    hit = returns < -var
    n, x, p = len(hit), int(hit.sum()), 1 - VAR_LEVEL

    def likelihood(misses: float, hits: float, share: float) -> float:
        return float(xlogy(misses, 1 - share) + xlogy(hits, share))

    kupiec = 2 * (likelihood(n - x, x, x / n) - likelihood(n - x, x, p))
    before, after = hit[:-1], hit[1:]
    split = [(int((~after[s]).sum()), int(after[s].sum())) for s in (~before, before)]
    each = sum(likelihood(a, b, b / (a + b)) for a, b in split if a + b)
    misses, hits = split[0][0] + split[1][0], split[0][1] + split[1][1]
    independence = 2 * (each - likelihood(misses, hits, hits / (n - 1)))
    recent = int(hit[-config.backtest_sessions :].sum())
    return VarBacktest(
        n,
        x,
        float(stats.chi2.sf(kupiec, 1)),
        float(stats.chi2.sf(max(independence, 0.0), 1)),
        float(stats.chi2.sf(max(kupiec + independence, 0.0), 2)),
        "red" if recent > config.red_above else "amber" if recent > config.amber_above else "green",
    )
