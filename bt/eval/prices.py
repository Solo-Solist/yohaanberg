"""The price panel a backtest engine trades on (spec 08 s3.3 ``PriceSet``; P2-04).

Sessions down, securities across. Prices are total-return adjusted, so the ratio of two
prices of one security is the return a holder earned between them. Everything used to
decide whether and at what cost a trade happens on a session (liquidity, volatility,
spread) is estimated from earlier sessions only.

The panel is the engine's, not the strategy's: it holds the whole sample, future
included. A strategy reads the past through ``bt.data.portal`` and hands weights over.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from bt.common.rules import MarketRules
from bt.common.rules.models import TickKind
from bt.costs.config import OTHER_BUCKET
from bt.costs.model import CostModel
from bt.costs.spread import abdi_ranaldo_spread

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
_CHUNK = 256  # sessions per block of the rolling statistics, to bound memory

BAR_FIELDS = ("open", "high", "low", "close", "prev_close", "vwap", "volume", "cpf", "csf")


@dataclass(frozen=True)
class PriceSet:
    """``(sessions, securities)`` arrays. NaN means no bar that session."""

    sessions: tuple[dt.date, ...]
    ids: tuple[int, ...]
    close: FloatArray
    can_buy: BoolArray
    can_sell: BoolArray
    open: FloatArray | None = None
    vwap: FloatArray | None = None
    adv_inr: FloatArray | None = None  # rupees traded a day, estimated before the session
    sigma: FloatArray | None = None  # daily volatility, estimated before the session
    half_spread: FloatArray | None = None  # fraction of price, estimated before the session
    y: FloatArray | None = None  # impact coefficient of each security
    terminal_return: FloatArray | None = None  # delisting return, on the last traded session
    notes: tuple[str, ...] = ()  # approximations made while building the panel

    def __post_init__(self) -> None:
        if not self.sessions or not self.ids:
            raise ValueError("a price set needs at least one session and one security")
        if any(a >= b for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly ascending")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("security ids must be unique")
        shape = (len(self.sessions), len(self.ids))
        for name in (
            "close",
            "can_buy",
            "can_sell",
            "open",
            "vwap",
            "adv_inr",
            "sigma",
            "half_spread",
            "terminal_return",
        ):
            array = getattr(self, name)
            if array is not None and array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
        if self.y is not None and self.y.shape != (shape[1],):
            raise ValueError(f"y has shape {self.y.shape}, expected {(shape[1],)}")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.sessions), len(self.ids)

    def execution_prices(self, exec_px: str) -> FloatArray:
        prices = {"close": self.close, "open": self.open, "vwap": self.vwap}.get(exec_px)
        if prices is None:
            raise ValueError(f"the price set has no {exec_px!r} prices")
        return prices

    @property
    def has_cost_inputs(self) -> bool:
        return all(a is not None for a in (self.adv_inr, self.sigma, self.half_spread, self.y))


def forward_fill(values: FloatArray) -> FloatArray:
    """Each NaN takes the last earlier value in its column; NaN before the first."""
    rows = np.arange(values.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(values), rows, 0), axis=0)
    return np.take_along_axis(values, last, axis=0)


def rolling_before(
    values: FloatArray,
    window: int,
    statistic: Callable[..., Any],
    min_obs: int,
    **options: Any,
) -> FloatArray:
    """``statistic`` of the ``window`` sessions before each session, NaNs ignored.

    Row ``i`` uses rows ``i - window .. i - 1`` only. NaN where fewer than ``min_obs``
    of them hold a value.
    """
    if window < 1 or not 1 <= min_obs <= window:
        raise ValueError("need window >= 1 and 1 <= min_obs <= window")
    sessions, securities = values.shape
    padded = np.concatenate([np.full((window, securities), np.nan), values])
    windows = sliding_window_view(padded, window, axis=0)  # (sessions + 1, securities, window)
    out = np.full(values.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows give NaN
        for start in range(0, sessions, _CHUNK):
            block = windows[start : min(start + _CHUNK, sessions)]
            result = statistic(block, axis=-1, **options)
            enough = np.isfinite(block).sum(axis=-1) >= min_obs
            out[start : start + len(block)] = np.where(enough, result, np.nan)
    return out


def previous_month_last(values: FloatArray, sessions: Sequence[dt.date]) -> FloatArray:
    """For each session, the last value of the previous calendar month (forward-filled)."""
    filled = forward_fill(values)
    out = np.full(values.shape, np.nan)
    month_last: int | None = None  # row of the last session of the month before the current
    for i, day in enumerate(sessions):
        if i and (sessions[i - 1].year, sessions[i - 1].month) != (day.year, day.month):
            month_last = i - 1
        if month_last is not None:
            out[i] = filled[month_last]
    return out


def tick_sizes(
    rules: MarketRules, sessions: Sequence[dt.date], raw_close: FloatArray, kind: TickKind
) -> FloatArray:
    """Tick of every security on every session, from the dated tick regimes.

    Where the tick depends on the previous month's last close and a security has none
    (its first month), the last close before the session is used.
    """
    reference = previous_month_last(raw_close, sessions)
    before = np.concatenate(
        [np.full((1, raw_close.shape[1]), np.nan), forward_fill(raw_close)[:-1]]
    )
    reference = np.where(np.isfinite(reference), reference, before)
    out = np.full(raw_close.shape, np.nan)
    for i, day in enumerate(sessions):
        regime = rules.tick_regime(kind, day)
        row = np.full(raw_close.shape[1], float(regime.slabs[-1].tick))
        for slab in reversed(regime.slabs[:-1]):
            assert slab.upto is not None
            limit = float(slab.upto)
            inside = reference[i] <= limit if slab.inclusive else reference[i] < limit
            row = np.where(inside, float(slab.tick), row)
        out[i] = row
    return out


def _pivot(
    bars: pa.Table, sessions: Sequence[dt.date], ids: Sequence[int]
) -> dict[str, FloatArray]:
    row_of = {day: i for i, day in enumerate(sessions)}
    column_of = {security_id: j for j, security_id in enumerate(ids)}
    days = bars.column("trade_date").to_pylist()
    securities = bars.column("security_id").to_pylist()
    keep = [k for k, day in enumerate(days) if day in row_of]
    rows = np.array([row_of[days[k]] for k in keep], dtype=np.int64)
    columns = np.array([column_of[securities[k]] for k in keep], dtype=np.int64)
    if len(set(zip(rows.tolist(), columns.tolist(), strict=True))) != len(keep):
        raise ValueError("bars hold more than one row for a security and date")
    out: dict[str, FloatArray] = {}
    for name in BAR_FIELDS:
        if name not in bars.schema.names:
            continue
        column = bars.column(name).cast(pa.float64()).to_numpy(zero_copy_only=False)
        array = np.full((len(sessions), len(ids)), np.nan)
        array[rows, columns] = column[keep]
        out[name] = array
    return out


def price_set_from_bars(
    bars: pa.Table,
    sessions: Sequence[dt.date],
    *,
    cost_model: CostModel | None = None,
    rules: MarketRules | None = None,
    liquidity_window: int = 20,
    buckets: Mapping[int, str] | None = None,
    terminal_returns: Mapping[int, tuple[dt.date, float]] | None = None,
) -> PriceSet:
    """Build the panel from total-return adjusted bars (``PortalView.bars`` with the
    fields in ``BAR_FIELDS``; ``vwap`` is optional).

    - A session with a bar and volume is tradable. A one-price session (high equal to
      low) that closed above the previous close blocks buys, one that closed below
      blocks sells: the stock sat at a price band (spec 08 s3.5 rule 3, pitfall P11).
    - With ``cost_model`` and ``rules``: traded value is the median of raw close times
      raw volume, and volatility the standard deviation of daily log returns, over the
      ``liquidity_window`` sessions before each session; the half-spread is the
      Abdi-Ranaldo estimate up to the previous session, floored at the configured
      number of ticks.
    - ``terminal_returns`` maps a security to its last traded session and the delisting
      return a holder gets after that session's close.
    """
    required = [n for n in BAR_FIELDS if n != "vwap" and n not in bars.schema.names]
    if required:
        raise ValueError(f"bars lack the fields {required}")
    sessions = tuple(sessions)
    ids = tuple(sorted(set(bars.column("security_id").to_pylist())))
    data = _pivot(bars, sessions, ids)
    close, high, low = data["close"], data["high"], data["low"]
    traded = np.isfinite(close) & (np.nan_to_num(data["volume"]) > 0)
    one_price = traded & (high == low)
    can_buy = traded & ~(one_price & (close > data["prev_close"]))
    can_sell = traded & ~(one_price & (close < data["prev_close"]))
    notes = ["price-band locks are inferred from one-price sessions, not from band files"]

    liquidity: dict[str, FloatArray] = {}
    if cost_model is not None:
        if rules is None:
            raise ValueError("pass rules with cost_model: the spread floor needs tick sizes")
        min_obs = max(liquidity_window // 2, 2)
        raw_close = close / data["cpf"]
        listed = np.maximum.accumulate(np.isfinite(close), axis=0)
        value = np.where(traded, raw_close * data["volume"] / data["csf"], 0.0)
        value = np.where(listed, value, np.nan)
        liquidity["adv_inr"] = rolling_before(value, liquidity_window, np.nanmedian, min_obs)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_return = np.log(close[1:] / close[:-1])
        log_return = np.concatenate([np.full((1, len(ids)), np.nan), log_return])
        liquidity["sigma"] = rolling_before(
            log_return, liquidity_window, np.nanstd, min_obs, ddof=1
        )
        spread_config = cost_model.config.spread
        spread = np.full(close.shape, np.nan)
        for j in range(len(ids)):
            estimate = abdi_ranaldo_spread(
                high[:, j],
                low[:, j],
                close[:, j],
                window=spread_config.window_sessions,
                min_pairs=spread_config.min_pairs,
                estimator=spread_config.estimator,
            )
            spread[1:, j] = estimate[:-1]  # known before the session
        tick = tick_sizes(rules, sessions, raw_close, TickKind.CASH)
        raw_before = np.concatenate([np.full((1, len(ids)), np.nan), forward_fill(raw_close)[:-1]])
        floor = float(spread_config.min_half_spread_ticks) * tick / raw_before
        liquidity["half_spread"] = np.maximum(spread / 2, floor)
        bucket_of = buckets or {}
        liquidity["y"] = np.array(
            [cost_model.y(bucket_of.get(security_id, OTHER_BUCKET)) for security_id in ids]
        )
        notes.append("traded value is raw close times volume, not turnover")

    terminal: FloatArray | None = None
    if terminal_returns:
        terminal = np.full(close.shape, np.nan)
        row_of = {day: i for i, day in enumerate(sessions)}
        for security_id, (last_day, value_after) in terminal_returns.items():
            if security_id in ids and last_day in row_of:
                terminal[row_of[last_day], ids.index(security_id)] = value_after

    return PriceSet(
        sessions=sessions,
        ids=ids,
        close=close,
        can_buy=can_buy,
        can_sell=can_sell,
        open=data["open"],
        vwap=data.get("vwap"),
        terminal_return=terminal,
        notes=tuple(notes),
        **liquidity,
    )
