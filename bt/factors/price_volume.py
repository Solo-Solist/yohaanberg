"""Price and volume factors F01 to F18 (spec 04 s3.1; ticket P2-11).

Every function takes panels with one row per session and one column per security and
returns a panel of the same shape. The value in row ``t`` is computed from rows up to
and including ``t`` and from nothing else, so a panel cut after any row gives the same
values for the rows that remain (pitfall P1); ``bt.eval.pitfalls.audit_causal_features``
checks that from the outside.

The values are raw: the sign, the winsorising, the ranks and the neutralisation are the
job of ``bt.factors.preprocess``. ``PRICE_VOLUME`` gives each factor's ``FactorSpec``,
how far its definition was checked against a source, and where it departs from the spec.

Conventions (the spec is silent; see ADR 0042):

- A day without a trade has no return. The last close is carried for at most
  ``max_stale_sessions`` sessions, so the first return after a short gap spans the gap.
- A rolling statistic needs ``min_obs_share`` of its window, unless a paper says otherwise.
- Windows end on the row itself: ``R(a, b)`` is the return from row ``t - a`` to ``t - b``.

Rolling sums come from cumulative sums, so memory is a few panels per statistic and not
``sessions x names x window``. Medians and order statistics are done in blocks of rows.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from bt.factors.config import (
    BetaConfig,
    Family,
    MomentumScoreConfig,
    PriceVolumeConfig,
    SeasonalityConfig,
)
from bt.factors.preprocess import FactorSpec

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
Checked = Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]
Tier = Literal["CORE", "CAND"]

YEAR = 252
CRORE = 1e7
NO_SECTOR = -1
_BLOCK_CELLS = 8_000_000  # cells of (rows x names x window) handled at once


# ------------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class PricePanel:
    """What the factors read. Panels are ``(sessions, names)``; series are ``(sessions,)``.
    Every row holds what was known at that session's close."""

    sessions: tuple[dt.date, ...]
    ids: tuple[int, ...]
    close: FloatArray  # adjusted close; NaN on a day without a trade
    traded_value: FloatArray  # rupees
    delivery_pct: FloatArray  # delivered share of the traded quantity, in percent
    mcap: FloatArray  # free-float market cap
    sector: IntArray  # sector code of the day; NO_SECTOR where unknown
    universe: BoolArray  # the tradable universe of the day
    market: FloatArray  # daily simple return of the broad index (Nifty 500)
    large_cap: FloatArray  # daily simple return of the Nifty 50
    risk_free: FloatArray  # risk-free rate per session, simple
    next_session: dt.date  # the session after the last row

    def __post_init__(self) -> None:
        shape = (len(self.sessions), len(self.ids))
        if shape[0] < 2 or shape[1] < 1:
            raise ValueError("a price panel needs at least two sessions and one security")
        if any(b <= a for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly increasing")
        if self.next_session <= self.sessions[-1]:
            raise ValueError("next_session must follow the last session")
        if len(set(self.ids)) != shape[1]:
            raise ValueError("security ids must be unique")
        for name in ("close", "traded_value", "delivery_pct", "mcap", "sector", "universe"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        for name in ("market", "large_cap", "risk_free"):
            if getattr(self, name).shape != shape[:1]:
                raise ValueError(f"{name} needs one value per session")
        if (self.close[np.isfinite(self.close)] <= 0).any():
            raise ValueError("close prices must be positive")
        if (self.sector < NO_SECTOR).any():
            raise ValueError(f"sector codes are 0 or more, or {NO_SECTOR} for unknown")

    def first(self, rows: int) -> PricePanel:
        """The panel as it stood after its first ``rows`` sessions."""
        if not 2 <= rows <= len(self.sessions):
            raise ValueError(f"rows must be within 2..{len(self.sessions)}")
        if rows == len(self.sessions):
            return self
        return PricePanel(
            sessions=self.sessions[:rows],
            ids=self.ids,
            close=self.close[:rows],
            traded_value=self.traded_value[:rows],
            delivery_pct=self.delivery_pct[:rows],
            mcap=self.mcap[:rows],
            sector=self.sector[:rows],
            universe=self.universe[:rows],
            market=self.market[:rows],
            large_cap=self.large_cap[:rows],
            risk_free=self.risk_free[:rows],
            next_session=self.sessions[rows],
        )


# ----------------------------------------------------------------------- building blocks


def lag(values: FloatArray, sessions: int) -> FloatArray:
    """Row ``t`` gets the value of row ``t - sessions``; the first rows get NaN."""
    if sessions < 0:
        raise ValueError("a lag cannot be negative: that would read the future")
    out = np.full(values.shape, np.nan)
    if sessions < len(values):
        out[sessions:] = values[: len(values) - sessions]
    return out


def carry_forward(values: FloatArray, limit: int) -> FloatArray:
    """The last finite value of each column, carried for at most ``limit`` rows."""
    rows = np.arange(len(values)).reshape(-1, *([1] * (values.ndim - 1)))
    seen = np.where(np.isfinite(values), rows, -1)
    last = np.maximum.accumulate(seen, axis=0)
    out = np.take_along_axis(values, np.maximum(last, 0), axis=0)
    out[(last < 0) | (rows - last > limit)] = np.nan
    return out


def daily_returns(close: FloatArray, max_stale: int) -> tuple[FloatArray, FloatArray]:
    """``(returns, prices)``: simple returns on days with a trade, measured from the
    last close carried for at most ``max_stale`` sessions, and those carried prices."""
    prices = carry_forward(close, max_stale)
    returns = np.full(close.shape, np.nan)
    returns[1:] = prices[1:] / prices[:-1] - 1.0
    returns[~np.isfinite(close)] = np.nan
    return returns, prices


def compound_return(prices: FloatArray, start: int, end: int) -> FloatArray:
    """``R(start, end)``: the return from row ``t - start`` to row ``t - end``."""
    if not start > end >= 0:
        raise ValueError("R(a, b) needs a > b >= 0")
    return lag(prices, end) / lag(prices, start) - 1.0


def _window_sum(cumulative: FloatArray, window: int, skip: int) -> FloatArray:
    """Sum over rows ``t - skip - window + 1 .. t - skip`` from a cumulative sum that
    starts with a row of zeros. A window that begins before the data is cut short."""
    rows = len(cumulative) - 1
    high = np.clip(np.arange(rows) - skip + 1, 0, rows)
    low = np.clip(high - window, 0, rows)
    return np.asarray(cumulative[high] - cumulative[low], dtype=np.float64)


class Moments:
    """Rolling sums and cross-products of a few panels, over the rows where all of
    them have a value. Column 0 is the dependent variable of ``fit``."""

    def __init__(self, *columns: FloatArray) -> None:
        shape = np.broadcast_shapes(*(c.shape for c in columns))
        full = [np.broadcast_to(c, shape) for c in columns]
        present = np.ones(shape, dtype=bool)
        for column in full:
            present &= np.isfinite(column)
        self._columns = [np.where(present, c, 0.0) for c in full]
        self._present = present
        self._cache: dict[tuple[int, ...], FloatArray] = {}

    def _cumulative(self, key: tuple[int, ...]) -> FloatArray:
        if key not in self._cache:
            values: FloatArray = self._present.astype(np.float64)
            for index in key:
                values = values * self._columns[index]
            head = np.zeros((1, *values.shape[1:]))
            self._cache[key] = np.concatenate([head, np.cumsum(values, axis=0)])
        return self._cache[key]

    def count(self, window: int, skip: int = 0) -> FloatArray:
        return _window_sum(self._cumulative(()), window, skip)

    def total(self, i: int, window: int, skip: int = 0) -> FloatArray:
        return _window_sum(self._cumulative((i,)), window, skip)

    def product(self, i: int, j: int, window: int, skip: int = 0) -> FloatArray:
        return _window_sum(self._cumulative((min(i, j), max(i, j))), window, skip)

    def variance(self, window: int, min_obs: int, *, skip: int = 0) -> FloatArray:
        """Sample variance of column 0."""
        n = self.count(window, skip)
        with np.errstate(divide="ignore", invalid="ignore"):
            centred = self.product(0, 0, window, skip) - self.total(0, window, skip) ** 2 / n
            out = np.maximum(centred, 0.0) / (n - 1.0)
        out[n < max(min_obs, 2)] = np.nan
        return out

    def correlation(self, window: int, min_obs: int) -> FloatArray:
        """Correlation of columns 0 and 1."""
        n = self.count(window)
        with np.errstate(divide="ignore", invalid="ignore"):
            s0, s1 = self.total(0, window), self.total(1, window)
            v0 = self.product(0, 0, window) - s0 * s0 / n
            v1 = self.product(1, 1, window) - s1 * s1 / n
            out = (self.product(0, 1, window) - s0 * s1 / n) / np.sqrt(v0 * v1)
        out[(n < max(min_obs, 3)) | ~np.isfinite(out)] = np.nan
        return np.clip(out, -1.0, 1.0)

    def fit(self, window: int, min_obs: int) -> list[FloatArray]:
        """OLS of column 0 on an intercept and the other columns (one or two), over
        the window ending at each row. Returns ``[intercept, slope, ...]``."""
        k = len(self._columns) - 1
        if k not in (1, 2):
            raise ValueError("the rolling regression takes one or two regressors")
        n = self.count(window)
        with np.errstate(divide="ignore", invalid="ignore"):
            sums = [self.total(i, window) for i in range(k + 1)]

            def centred(i: int, j: int) -> FloatArray:
                return self.product(i, j, window) - sums[i] * sums[j] / n

            if k == 1:
                spread = centred(1, 1)
                slopes = [centred(1, 0) / spread]
                solvable = spread > 1e-12 * self.product(1, 1, window)
            else:
                v11, v22, v12 = centred(1, 1), centred(2, 2), centred(1, 2)
                det = v11 * v22 - v12 * v12
                c1, c2 = centred(1, 0), centred(2, 0)
                slopes = [(v22 * c1 - v12 * c2) / det, (v11 * c2 - v12 * c1) / det]
                solvable = det > 1e-10 * v11 * v22
            intercept = sums[0] / n
            for slope, total in zip(slopes, sums[1:], strict=True):
                intercept = intercept - slope * total / n
        bad = (n < max(min_obs, k + 2)) | ~solvable
        out = [intercept, *slopes]
        for values in out:
            values[bad | ~np.isfinite(values)] = np.nan
        return out

    def residuals(
        self, coefficients: Sequence[FloatArray], window: int, skip: int = 0
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(count, sum, sum of squares)`` of ``y - a - b.x`` over a window, for the
        coefficients given (which may come from a longer window)."""
        a, slopes = coefficients[0], coefficients[1:]
        n = self.count(window, skip)
        total = self.total(0, window, skip) - a * n
        squares = self.product(0, 0, window, skip) - 2.0 * a * self.total(0, window, skip)
        squares = squares + n * a * a
        for i, slope in enumerate(slopes, start=1):
            total = total - slope * self.total(i, window, skip)
            squares = squares - 2.0 * slope * self.product(i, 0, window, skip)
            squares = squares + 2.0 * a * slope * self.total(i, window, skip)
            for j, other in enumerate(slopes, start=1):
                squares = squares + slope * other * self.product(i, j, window, skip)
        return n, total, np.maximum(squares, 0.0)


def rolling_mean(values: FloatArray, window: int, min_obs: int) -> FloatArray:
    moments = Moments(values)
    n = moments.count(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = moments.total(0, window) / n
    out[n < max(min_obs, 1)] = np.nan
    return out


def rolling_sd(values: FloatArray, window: int, min_obs: int) -> FloatArray:
    return np.sqrt(Moments(values).variance(window, min_obs))


def _in_blocks(
    values: FloatArray,
    window: int,
    reduce: Callable[[FloatArray], tuple[FloatArray, ...]],
    outputs: int = 1,
) -> tuple[FloatArray, ...]:
    """``reduce`` maps ``(rows, names, window)`` to ``outputs`` arrays ``(rows, names)``;
    it is fed the window ending at each row, a block of rows at a time. Early windows
    are padded with NaN."""
    rows, names = values.shape
    padded = np.concatenate([np.full((window - 1, names), np.nan), values])
    windows = sliding_window_view(padded, window, axis=0)
    step = max(1, _BLOCK_CELLS // max(1, names * window))
    out = tuple(np.empty((rows, names)) for _ in range(outputs))
    for start in range(0, rows, step):
        results = reduce(np.asarray(windows[start : start + step]))
        for target, result in zip(out, results, strict=True):
            target[start : start + step] = result
    return out


def _median(block: FloatArray) -> tuple[FloatArray, IntArray]:
    """Median of the finite values along the last axis, and how many there were."""
    ordered = np.sort(block, axis=-1)  # NaN sorts last
    count = np.isfinite(block).sum(axis=-1).astype(np.int64)
    low = np.maximum((count - 1) // 2, 0)[..., None]
    high = np.maximum(count // 2, 0)[..., None]
    middle = np.take_along_axis(ordered, low, axis=-1) + np.take_along_axis(ordered, high, -1)
    return 0.5 * middle[..., 0], count


def rolling_max(values: FloatArray, window: int, min_obs: int) -> FloatArray:
    def reduce(block: FloatArray) -> tuple[FloatArray, ...]:
        finite = np.isfinite(block)
        out = np.where(finite, block, -np.inf).max(axis=-1)
        out[finite.sum(axis=-1) < max(min_obs, 1)] = np.nan
        return (out,)

    return _in_blocks(values, window, reduce)[0]


def rolling_top_mean(values: FloatArray, window: int, top: int, min_obs: int) -> FloatArray:
    """Mean of the ``top`` largest values of the window."""

    def reduce(block: FloatArray) -> tuple[FloatArray, ...]:
        finite = np.isfinite(block)
        largest = np.partition(np.where(finite, block, -np.inf), -top, axis=-1)[..., -top:]
        out = largest.mean(axis=-1)
        out[finite.sum(axis=-1) < max(min_obs, top)] = np.nan
        return (out,)

    return _in_blocks(values, window, reduce)[0]


def rolling_median(values: FloatArray, window: int, min_obs: int) -> FloatArray:
    def reduce(block: FloatArray) -> tuple[FloatArray, ...]:
        median, count = _median(block)
        median[count < max(min_obs, 1)] = np.nan
        return (median,)

    return _in_blocks(values, window, reduce)[0]


def rolling_median_mad(
    values: FloatArray, window: int, min_obs: int
) -> tuple[FloatArray, FloatArray]:
    """Median of the window, and the median absolute deviation from it."""

    def reduce(block: FloatArray) -> tuple[FloatArray, ...]:
        median, count = _median(block)
        spread, _ = _median(np.abs(block - median[..., None]))
        short = count < max(min_obs, 1)
        median[short] = np.nan
        spread[short] = np.nan
        return median, spread

    median, mad = _in_blocks(values, window, reduce, outputs=2)
    return median, mad


# --------------------------------------------------------------------- sector aggregates


def _by_sector(values: FloatArray, codes: IntArray, groups: int) -> FloatArray:
    """Sum of ``values`` per row and sector code: ``(sessions, groups)``."""
    rows = values.shape[0]
    flat = (np.arange(rows)[:, None] * groups + codes).ravel()
    sums = np.bincount(flat, weights=values.ravel(), minlength=rows * groups)
    return sums.reshape(rows, groups)


def sector_mean(
    values: FloatArray,
    sector: IntArray,
    members: BoolArray,
    *,
    weights: FloatArray | None = None,
    exclude_self: bool = False,
    unknown_is_a_group: bool = False,
) -> FloatArray:
    """For each name, the mean of ``values`` over the ``members`` of its sector on the
    row: equal-weighted, or weighted by ``weights``; with or without the name itself.

    A name of unknown sector gets NaN, or the mean of the unknown names when
    ``unknown_is_a_group`` (the way ``bt.factors.preprocess`` treats them)."""
    groups = int(sector.max()) + 2
    codes = np.where(sector == NO_SECTOR, groups - 1, sector)
    w = np.ones(values.shape) if weights is None else weights
    counted = members & np.isfinite(values) & np.isfinite(w) & (w > 0)
    if not unknown_is_a_group:
        counted &= sector != NO_SECTOR
    w = np.where(counted, w, 0.0)
    wv = np.where(counted, w * values, 0.0)
    ones = counted.astype(np.float64)
    names = np.take_along_axis(_by_sector(ones, codes, groups), codes, axis=1)
    total = np.take_along_axis(_by_sector(w, codes, groups), codes, axis=1)
    weighted = np.take_along_axis(_by_sector(wv, codes, groups), codes, axis=1)
    if exclude_self:
        names, total, weighted = names - ones, total - w, weighted - wv
    with np.errstate(divide="ignore", invalid="ignore"):
        out = weighted / total
    out[(names < 0.5) | ~np.isfinite(out)] = np.nan
    if not unknown_is_a_group:
        out[sector == NO_SECTOR] = np.nan
    return np.asarray(out, dtype=np.float64)


def own_sector_returns(
    returns: FloatArray, mcap: FloatArray, sector: IntArray, universe: BoolArray
) -> FloatArray:
    """Each name's sector return of the day without the name itself: the other
    universe members of its sector, weighted by the previous session's market cap.
    Stands in for the exchange's sector index, which is not ingested."""
    return sector_mean(returns, sector, universe, weights=lag(mcap, 1), exclude_self=True)


# --------------------------------------------------------------------------- the factors


def momentum(prices: FloatArray, lookback: int, skip: int) -> FloatArray:
    """F01, F02: ``R(lookback, skip)``."""
    return compound_return(prices, lookback, skip)


def momentum_ratios(
    prices: FloatArray, returns: FloatArray, config: PriceVolumeConfig
) -> tuple[FloatArray, FloatArray]:
    """F03, time-series half: ``R(k, 0) / (sd(log r) x sqrt(252))`` for both windows."""
    score = config.momentum_score
    window = score.volatility_window_sessions
    with np.errstate(invalid="ignore"):
        sd = rolling_sd(np.log1p(returns), window, config.min_obs(window)) * math.sqrt(YEAR)
        sd[sd <= 0] = np.nan
        short, long = (compound_return(prices, k, 0) / sd for k in score.windows_sessions)
    return short, long


def momentum_score(
    short: FloatArray, long: FloatArray, eligible: BoolArray, config: MomentumScoreConfig
) -> FloatArray:
    """F03, cross-sectional half: z-score each ratio over the eligible names of the
    row, cap at ``z_cap``, average with the weights; the score is ``1 + Z`` for
    ``Z >= 0`` and ``1 / (1 - Z)`` below."""
    used = eligible & np.isfinite(short) & np.isfinite(long)
    count = used.sum(axis=1, keepdims=True)
    combined = np.zeros(short.shape)
    for ratio, weight in zip((short, long), config.weights, strict=True):
        values = np.where(used, ratio, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = values.sum(axis=1, keepdims=True) / count
            centred = np.where(used, ratio - mean, 0.0)
            sd = np.sqrt((centred**2).sum(axis=1, keepdims=True) / count)
            z = np.clip(centred / sd, -config.z_cap, config.z_cap)
        combined += weight * z
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(combined >= 0, 1.0 + combined, 1.0 / (1.0 - combined))
    out[~used | ~np.isfinite(out)] = np.nan
    return np.asarray(out, dtype=np.float64)


def residual_momentum_daily(
    returns: FloatArray,
    market: FloatArray,
    own_sector: FloatArray | None,
    *,
    window: int = YEAR,
    skip: int = 21,
    min_obs: int,
) -> FloatArray:
    """F04, daily variant: regress the daily return on the broad index and the name's
    own sector over ``window`` sessions; the sum of the residuals of the window without
    its last ``skip`` sessions, over their standard deviation. Without sector returns
    the regression is on the index alone."""
    regressors = [market[:, None]] if own_sector is None else [market[:, None], own_sector]
    moments = Moments(returns, *regressors)
    coefficients = moments.fit(window, min_obs)
    n, total, squares = moments.residuals(coefficients, window - skip, skip)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.maximum(squares - total * total / n, 0.0) / (n - 1.0)
        out = total / np.sqrt(variance)
    out[(n < max(3, min_obs - skip)) | ~np.isfinite(out)] = np.nan
    return np.asarray(out, dtype=np.float64)


def residual_momentum_monthly(
    excess: FloatArray,
    factors: FloatArray,
    *,
    fit_months: int = 36,
    first: int = 12,
    last: int = 2,
) -> FloatArray:
    """F04 as specified (Blitz, Huij, Martens): ``excess`` is ``(months, names)``,
    ``factors`` is ``(months, k)`` (market excess, SMB, HML). Row ``m`` regresses the
    ``fit_months`` months ending at ``m`` and returns the sum of the residuals of the
    months ``first``..``last`` before the month that follows ``m``, over their standard
    deviation. A name needs every month of the window."""
    if not fit_months >= first > last >= 1:
        raise ValueError("needs fit_months >= first > last >= 1")
    months, names = excess.shape
    if factors.shape[0] != months or factors.ndim != 2:
        raise ValueError("factors needs one row per month")
    out = np.full((months, names), np.nan)
    for m in range(fit_months - 1, months):
        rows = slice(m - fit_months + 1, m + 1)
        design = np.column_stack([np.ones(fit_months), factors[rows]])
        complete = np.isfinite(excess[rows]).all(axis=0)
        if not np.isfinite(design).all() or not complete.any():
            continue
        y = excess[rows][:, complete]
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        eps = (y - design @ coefficients)[fit_months - first : fit_months - last + 1]
        sd = eps.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[m, complete] = np.where(sd > 0, eps.sum(axis=0) / sd, np.nan)
    return out


def high_52_week(close: FloatArray, prices: FloatArray, min_obs: int) -> FloatArray:
    """F05: the price over the highest close of the last 252 sessions."""
    return prices / rolling_max(close, YEAR, min_obs)


def industry_momentum(
    prices: FloatArray, mcap: FloatArray, sector: IntArray, universe: BoolArray
) -> FloatArray:
    """F06: the market-cap weighted ``R(126, 21)`` of the other names of the sector."""
    return sector_mean(
        compound_return(prices, 126, 21), sector, universe, weights=mcap, exclude_self=True
    )


def information_discreteness(
    returns: FloatArray, prices: FloatArray, *, window: int = YEAR, skip: int = 21, min_obs: int
) -> FloatArray:
    """Da, Gurun and Warachka (2014), equation 1: ``sign(PRET) x (%neg - %pos)`` over
    rows ``t - window .. t - skip``. A high value is a jumpy path, a low one a smooth
    path."""
    span = window - skip
    present = np.isfinite(returns)
    n = Moments(returns).count(span, skip)
    with np.errstate(invalid="ignore"):
        ups = Moments(np.where(present, (returns > 0).astype(np.float64), np.nan))
        downs = Moments(np.where(present, (returns < 0).astype(np.float64), np.nan))
        share = (downs.total(0, span, skip) - ups.total(0, span, skip)) / n
        out = np.sign(compound_return(prices, window, skip)) * share
    out[n < min_obs] = np.nan
    return np.asarray(out, dtype=np.float64)


def frog_in_the_pan(
    returns: FloatArray, prices: FloatArray, *, window: int = YEAR, skip: int = 21, min_obs: int
) -> FloatArray:
    """F07: minus the information discreteness, so that higher is a smoother trend
    (the spec's sign; its formula as written gives the opposite, see ADR 0042)."""
    return -information_discreteness(returns, prices, window=window, skip=skip, min_obs=min_obs)


def reversal_1m(prices: FloatArray, sector: IntArray, universe: BoolArray) -> FloatArray:
    """F08: ``-R(21, 0)``, less its mean over the universe names of the sector."""
    past = compound_return(prices, 21, 0)
    return -(past - sector_mean(past, sector, universe, unknown_is_a_group=True))


def reversal_1w(
    prices: FloatArray, mcap: FloatArray, sector: IntArray, universe: BoolArray
) -> FloatArray:
    """F09: ``-(R(5, 0) - sector R(5, 0))``, the sector weighted by market cap."""
    past = compound_return(prices, 5, 0)
    return -(past - sector_mean(past, sector, universe, weights=mcap))


def volatility(returns: FloatArray, min_obs: int, *, window: int = YEAR) -> FloatArray:
    """F10: annualised standard deviation of daily returns."""
    return rolling_sd(returns, window, min_obs) * math.sqrt(YEAR)


def beta_bab(returns: FloatArray, market: FloatArray, config: BetaConfig) -> FloatArray:
    """F11, Frazzini and Pedersen (2014): correlation of overlapping 3-day log returns
    over five years, times the ratio of one-year volatilities of daily log returns,
    shrunk towards 1."""
    log_stock = np.log1p(returns)
    log_market = np.log1p(market)[:, None]
    window, need = config.volatility_window_sessions, config.volatility_min_obs
    ratio = rolling_sd(log_stock, window, need) / rolling_sd(log_market, window, need)
    stock_sum, market_sum = log_stock.copy(), log_market.copy()
    for k in range(1, config.overlap_sessions):
        stock_sum += lag(log_stock, k)
        market_sum += lag(log_market, k)
    rho = Moments(stock_sum, market_sum).correlation(
        config.correlation_window_sessions, config.correlation_min_obs
    )
    with np.errstate(invalid="ignore"):
        beta = rho * ratio
    return np.asarray(
        config.shrink_weight * beta + (1.0 - config.shrink_weight) * config.prior, np.float64
    )


def idiosyncratic_volatility(
    returns: FloatArray,
    market: FloatArray,
    own_sector: FloatArray | None,
    *,
    window: int = 63,
    min_obs: int,
) -> FloatArray:
    """F12: standard deviation of the residuals of the daily return on the broad index
    and the name's own sector (the index alone without sector returns)."""
    regressors = [market[:, None]] if own_sector is None else [market[:, None], own_sector]
    moments = Moments(returns, *regressors)
    n, _, squares = moments.residuals(moments.fit(window, min_obs), window)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.sqrt(squares / (n - len(regressors) - 1.0))
    out[~np.isfinite(out)] = np.nan
    return np.asarray(out, dtype=np.float64)


def max_5(returns: FloatArray, min_obs: int, *, window: int = 21) -> FloatArray:
    """F13: mean of the five highest daily returns of the last 21 sessions."""
    return rolling_top_mean(returns, window, 5, min_obs)


def jensen_alpha(
    returns: FloatArray,
    benchmark: FloatArray,
    risk_free: FloatArray,
    min_obs: int,
    *,
    window: int = YEAR,
) -> FloatArray:
    """F14: ``mean(r - rf) - beta x mean(r_m - rf)`` over 252 sessions, annualised."""
    moments = Moments(returns - risk_free[:, None], (benchmark - risk_free)[:, None])
    return moments.fit(window, min_obs)[0] * YEAR


def amihud(
    returns: FloatArray, traded_value: FloatArray, min_obs: int, *, window: int = 63
) -> FloatArray:
    """F15: log of the mean of ``abs(r) / traded value in crore`` over 63 sessions."""
    with np.errstate(divide="ignore", invalid="ignore"):
        impact = np.abs(returns) / np.where(traded_value > 0, traded_value / CRORE, np.nan)
        mean = rolling_mean(impact, window, min_obs)
        out = np.log(np.where(mean > 0, mean, np.nan))
    return np.asarray(out, dtype=np.float64)


def abnormal_turnover(traded_value: FloatArray, config: PriceVolumeConfig) -> FloatArray:
    """F16: log of the 21-session over the 252-session average traded value."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rolling_mean(traded_value, 21, config.min_obs(21)) / rolling_mean(
            traded_value, YEAR, config.min_obs(YEAR)
        )
        out = np.log(np.where(ratio > 0, ratio, np.nan))
    return np.asarray(out, dtype=np.float64)


def abnormal_delivery(delivery_pct: FloatArray, config: PriceVolumeConfig) -> FloatArray:
    """F17: the 5-session mean delivery share, less the 252-session median, over the
    252-session median absolute deviation."""
    recent = rolling_mean(delivery_pct, 5, config.min_obs(5))
    median, mad = rolling_median_mad(delivery_pct, YEAR, config.min_obs(YEAR))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (recent - median) / np.where(mad > 0, mad, np.nan)
    return np.asarray(out, dtype=np.float64)


def same_month_seasonality(
    prices: FloatArray,
    sessions: Sequence[dt.date],
    next_session: dt.date,
    config: SeasonalityConfig,
) -> FloatArray:
    """F18: for the calendar month of the next session, the mean return of that month
    in each of the previous ``years`` years (``min_years`` of them at least)."""
    month = np.array([d.year * 12 + d.month - 1 for d in sessions])
    target = np.append(month[1:], next_session.year * 12 + next_session.month - 1)
    ends = np.flatnonzero(np.append(month[1:] != month[:-1], True))
    end_of = {int(month[row]): int(row) for row in ends}
    out = np.full(prices.shape, np.nan)
    for wanted in np.unique(target):
        past = []
        for year in range(1, config.years + 1):
            m = int(wanted) - 12 * year
            if m in end_of and m - 1 in end_of:
                past.append(prices[end_of[m]] / prices[end_of[m - 1]] - 1.0)
        if len(past) < config.min_years:
            continue
        stack = np.array(past)
        seen = np.isfinite(stack)
        count = seen.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(seen, stack, 0.0).sum(axis=0) / count
        mean[count < config.min_years] = np.nan
        out[target == wanted] = mean
    return out


# ----------------------------------------------------------------------------- catalogue


@dataclass(frozen=True, slots=True)
class FactorDef:
    id: str
    spec: FactorSpec
    checked: Checked  # how far the definition was checked against a source
    note: str  # the source read, or what is still open
    family: Family  # whose prior IC and whose family cap apply (spec 04 s4.4)
    tier: Tier  # the spec's status column: CORE, or candidate


def _define(
    id_: str,
    name: str,
    sign: int,
    checked: Checked,
    note: str,
    family: Family,
    tier: Tier,
    *,
    neutral: bool = True,
) -> FactorDef:
    spec = FactorSpec(name, sign, sector_neutral=neutral)
    return FactorDef(id_, spec, checked, note, family, tier)


_FP = "Frazzini and Pedersen, Betting against beta, JFE 2014, equations 14 and 15"
_ID = "Da, Gurun and Warachka, Frog in the pan, RFS 2014, equation 1"
_SPEC = "as written in spec 04 s3.1; the paper behind it was not opened"

PRICE_VOLUME: dict[str, FactorDef] = {
    d.spec.name: d
    for d in (
        _define("F01", "MOM_12_1", 1, "UNVERIFIED", _SPEC, "momentum", "CORE"),
        _define("F02", "MOM_6_1", 1, "UNVERIFIED", _SPEC, "momentum", "CORE"),
        _define(
            "F03",
            "NMS",
            1,
            "SECONDARY",
            "shape from a published summary of the NSE methodology; the price dates and "
            "the z cap are not confirmed in the methodology document",
            "momentum",
            "CORE",
        ),
        _define(
            "F04",
            "RESMOM",
            1,
            "UNVERIFIED",
            "daily variant on the broad index and the name's sector; the monthly variant "
            "needs SMB and HML, which need fundamentals",
            "momentum",
            "CORE",
        ),
        _define("F05", "HIGH52", 1, "UNVERIFIED", _SPEC, "momentum", "CORE"),
        _define("F06", "INDMOM", 1, "UNVERIFIED", _SPEC, "momentum", "CAND", neutral=False),
        _define(
            "F07",
            "FIP",
            1,
            "VERIFIED",
            _ID + "; the factor is minus the paper's measure, because the spec's formula "
            "and its sign disagree",
            "momentum",
            "CAND",
        ),
        _define("F08", "STR_1M", 1, "UNVERIFIED", _SPEC, "others", "CAND"),
        _define(
            "F09", "STR_1W", 1, "UNVERIFIED", _SPEC + "; read as -(R - sector R)", "others", "CAND"
        ),
        _define("F10", "VOL_252", -1, "UNVERIFIED", _SPEC, "low_risk", "CORE"),
        _define("F11", "BETA_BAB", -1, "VERIFIED", _FP, "low_risk", "CORE"),
        _define("F12", "IVOL_63", -1, "UNVERIFIED", _SPEC, "low_risk", "CORE"),
        _define("F13", "MAX5", -1, "UNVERIFIED", _SPEC, "low_risk", "CAND"),
        _define("F14", "JALPHA_252", 1, "UNVERIFIED", _SPEC, "momentum", "CORE"),
        _define("F15", "AMIHUD", 1, "UNVERIFIED", _SPEC, "others", "CAND"),
        _define(
            "F16",
            "TURN_ABN",
            -1,
            "UNVERIFIED",
            _SPEC + "; sign unverified in India",
            "others",
            "CAND",
        ),
        _define("F17", "DELIV_ABN", 1, "UNVERIFIED", _SPEC + "; sign unverified", "others", "CAND"),
        _define(
            "F17x",
            "DELIV_X_RET",
            1,
            "UNVERIFIED",
            _SPEC + "; interaction feature",
            "others",
            "CAND",
        ),
        _define("F18", "SEAS_SM", 1, "UNVERIFIED", _SPEC, "others", "CAND"),
    )
}


def compute_price_volume(panel: PricePanel, config: PriceVolumeConfig) -> dict[str, FloatArray]:
    """Raw values of every factor of ``PRICE_VOLUME``, each ``(sessions, names)``."""
    returns, prices = daily_returns(panel.close, config.max_stale_sessions)
    need = config.min_obs
    sector_returns = own_sector_returns(returns, panel.mcap, panel.sector, panel.universe)
    short, long = momentum_ratios(prices, returns, config)
    delivery = abnormal_delivery(panel.delivery_pct, config)
    with np.errstate(invalid="ignore"):
        delivery_x_return = delivery * np.sign(compound_return(prices, 5, 0))
    out = {
        "MOM_12_1": momentum(prices, YEAR, 21),
        "MOM_6_1": momentum(prices, 126, 21),
        "NMS": momentum_score(short, long, panel.universe, config.momentum_score),
        "RESMOM": residual_momentum_daily(
            returns, panel.market, sector_returns, min_obs=need(YEAR)
        ),
        "HIGH52": high_52_week(panel.close, prices, need(YEAR)),
        "INDMOM": industry_momentum(prices, panel.mcap, panel.sector, panel.universe),
        "FIP": frog_in_the_pan(returns, prices, min_obs=need(YEAR - 21)),
        "STR_1M": reversal_1m(prices, panel.sector, panel.universe),
        "STR_1W": reversal_1w(prices, panel.mcap, panel.sector, panel.universe),
        "VOL_252": volatility(returns, need(YEAR)),
        "BETA_BAB": beta_bab(returns, panel.market, config.beta),
        "IVOL_63": idiosyncratic_volatility(
            returns, panel.market, sector_returns, min_obs=need(63)
        ),
        "MAX5": max_5(returns, need(21)),
        "JALPHA_252": jensen_alpha(returns, panel.large_cap, panel.risk_free, need(YEAR)),
        "AMIHUD": amihud(returns, panel.traded_value, need(63)),
        "TURN_ABN": abnormal_turnover(panel.traded_value, config),
        "DELIV_ABN": delivery,
        "DELIV_X_RET": delivery_x_return,
        "SEAS_SM": same_month_seasonality(
            prices, panel.sessions, panel.next_session, config.seasonality
        ),
    }
    if set(out) != set(PRICE_VOLUME):
        raise RuntimeError("the factor catalogue and the computed factors differ")
    return out


# ------------------------------------------------------------------- index replication


def momentum_basket(
    scores: FloatArray, ids: Sequence[int], eligible: BoolArray, *, size: int = 30
) -> tuple[int, ...]:
    """The ``size`` eligible names with the highest momentum score on one date (ties
    go to the lower id). The index's buffer rule for existing members is not applied."""
    usable = [i for i in range(len(ids)) if eligible[i] and math.isfinite(scores[i])]
    usable.sort(key=lambda i: (-float(scores[i]), ids[i]))
    return tuple(sorted(ids[i] for i in usable[:size]))


def overlap_share(projected: Sequence[int], actual: Sequence[int]) -> float:
    """Share of the actual constituents that the projection holds (spec 04 T7)."""
    if not actual:
        raise ValueError("the actual basket is empty")
    return len(set(projected) & set(actual)) / len(set(actual))
