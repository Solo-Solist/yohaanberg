"""What the optimiser is asked: one day's inputs and the limits as rows of numbers
(spec 07 s3.1 to s3.5; ticket P3-10).

Everything is a fraction of NAV. ``Constraints`` is built once from the inputs and used
twice: by the solver (``optimiser.py``) and by ``Constraints.violations``, plain
arithmetic that does not trust the solver.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from bt.common.config import RiskConfig
from bt.common.rules.models import Segment, Side
from bt.costs.model import CostModel
from bt.portfolio.config import HoldingConfig, OptimiserConfig
from bt.risk.model import Snapshot

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

SESSIONS_PER_YEAR = 252
NO_GROUP = -1
TIGHT_BAND = 0.05  # a name with this price band or a tighter one counts double (s6.6)


@dataclass(frozen=True)
class Holdings:
    cash: FloatArray  # shares held, >= 0
    futures: FloatArray  # single-stock futures, signed
    index: FloatArray  # index futures, signed

    @property
    def net(self) -> FloatArray:
        return self.cash + self.futures


@dataclass(frozen=True)
class LegCosts:
    """Cost of a trade ``z``: ``rate x |z| + impact x |z| ** exponent``."""

    buy: FloatArray
    sell: FloatArray
    impact: FloatArray


@dataclass(frozen=True)
class Costs:
    cash: LegCosts
    futures: LegCosts
    index: LegCosts  # impact is not used: linear only
    exponent: float
    hold_futures: FloatArray  # per session
    hold_index: FloatArray


@dataclass(frozen=True)
class Inputs:
    """One day. Arrays have one entry per name of ``risk``, in its order; a name that is
    held must be among them. Index columns: one per index future."""

    risk: Snapshot
    alpha: FloatArray  # expected residual return over the next session (``aim_alpha``)
    beta: FloatArray
    adv: FloatArray  # traded value per day, as a multiple of NAV
    sector: IntArray
    fno: BoolArray  # single-stock futures exist
    restricted: BoolArray  # banned, or open interest near the market-wide limit
    frozen: BoolArray  # no trade today (corporate action, no price)
    index_weights: FloatArray  # (names, indices)
    margin: FloatArray  # initial margin per unit of single-stock futures
    index_margin: FloatArray
    costs: Costs
    current: Holdings
    business_group: IntArray | None = None  # NO_GROUP: none
    collateral: FloatArray | None = None  # margin credit per unit of pledged shares
    benchmark: FloatArray | None = None  # weights, for the long-only book
    band: FloatArray | None = None  # daily price band (0.05: 5%); F&O names have none
    sell_only: BoolArray | None = None  # its shares must not be bought
    exposure: float = 1.0  # share of the full size the book may have (``sizing.py``)

    def __post_init__(self) -> None:
        n, m = len(self.risk.ids), self.index_weights.shape[1]
        for name in ("alpha", "beta", "adv", "sector", "fno", "restricted", "frozen", "margin"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} needs one entry per name of the risk model")
        for name in ("business_group", "collateral", "benchmark", "band", "sell_only"):
            values = getattr(self, name)
            if values is not None and values.shape != (n,):
                raise ValueError(f"{name} needs one entry per name of the risk model")
        if self.index_weights.shape[0] != n or self.index_margin.shape != (m,):
            raise ValueError("index weights and margins do not fit")
        held = self.current
        if held.cash.shape != (n,) or held.futures.shape != (n,) or held.index.shape != (m,):
            raise ValueError("the current holdings do not fit the names")
        if (held.cash < 0).any():
            raise ValueError("shares cannot be held short")
        numbers = [self.alpha, self.beta, self.adv, self.index_weights, self.margin,
                   self.index_margin, held.cash, held.futures, held.index]  # fmt: skip
        if not all(np.isfinite(values).all() for values in numbers):
            raise ValueError("every input must be a finite number")
        if (self.adv < 0).any():
            raise ValueError("adv must not be negative")
        if not 0 <= self.exposure <= 1:
            raise ValueError("exposure must be between 0 and 1")


# ----------------------------------------------------------------------- alpha and costs


def aim_alpha(
    expected: FloatArray, horizon: int, half_life: float, trading_rate: float
) -> FloatArray:
    """Expected return over ``horizon`` sessions (``calibrate``) to the alpha of the
    objective: ``IC x daily residual volatility x score`` (spec 07 s3.3 step 2, which is
    the expected return over ``sqrt(horizon)``), less for a signal that decays fast. A
    name without an expected return gets zero."""
    decay = np.log(2) / half_life
    out: FloatArray = np.nan_to_num(expected) / np.sqrt(horizon) / (1 + decay * trading_rate)
    return out


def trade_costs(
    model: CostModel,
    day: dt.date,
    *,
    adv: FloatArray,
    volatility: FloatArray,
    half_spread: FloatArray,
    futures_half_spread: FloatArray,
    index_half_spread: FloatArray,
    buckets: Sequence[str],
    holding: HoldingConfig,
    exchange: str = "NSE",
) -> Costs:
    """The coefficients of spec 07 s3.2 from the cost model every other part uses.
    ``adv`` as a multiple of NAV. A name without volume costs nothing here: it cannot be
    traded either."""
    exponent = model.config.impact.cost_exponent
    y = np.array([model.y(bucket) for bucket in buckets])
    impact = np.zeros(len(adv))
    has = adv > 0
    impact[has] = y[has] * volatility[has] * adv[has] ** (1 - exponent)

    def leg(segment: Segment, spread: FloatArray, bent: FloatArray) -> LegCosts:
        buy, sell = (
            float(model.explicit_rate(day, exchange, segment, side))
            for side in (Side.BUY, Side.SELL)
        )
        return LegCosts(buy + spread, sell + spread, bent)

    futures = leg(Segment.FUT, futures_half_spread, impact)
    index = leg(Segment.FUT, index_half_spread, np.zeros(len(index_half_spread)))

    def hold(costs: LegCosts, spread: FloatArray) -> FloatArray:
        # Rolling pays the charges of a purchase and a sale, and the calendar spread
        # twice, instead of the outright spread.
        roll = costs.buy + costs.sell - 2 * spread
        roll = roll + 2 * holding.half_calendar_spread + holding.basis_cost
        return np.asarray(roll * holding.rolls_per_year / SESSIONS_PER_YEAR, dtype=np.float64)

    return Costs(
        leg(Segment.EQ_DELIVERY, half_spread, impact),
        futures,
        index,
        exponent,
        hold(futures, futures_half_spread),
        hold(index, index_half_spread),
    )


# ------------------------------------------------------------------------------- limits


@dataclass(frozen=True)
class Constraints:
    """``net``: ``|rows @ (x + W h) - offset| <= bound``. ``gross``: ``rows @ |x| +
    on_index x sum |h| <= bound``. Bounds per name are ``low <= leg <= high``."""

    long_only: bool
    cash_low: FloatArray
    cash_high: FloatArray
    futures_low: FloatArray
    futures_high: FloatArray
    name_low: FloatArray
    name_high: FloatArray
    trade_max: FloatArray
    net_names: tuple[str, ...]
    net_rows: FloatArray
    net_offset: FloatArray
    net_bound: FloatArray
    gross_names: tuple[str, ...]
    gross_rows: FloatArray
    gross_on_index: FloatArray
    gross_bound: FloatArray
    top_ten: float | None
    index_gross: float | None  # long-only: hedges only, up to this
    daily_volatility: float
    capital: float
    turnover: float
    offset: FloatArray  # what risk is measured against: the benchmark, or zero

    def tightened(self, by: float) -> Constraints:
        """Every limit of the book as a whole tighter by ``by``."""

        def less(bound: FloatArray) -> FloatArray:
            return np.asarray(np.maximum(bound - by, 0.0), dtype=np.float64)

        return replace(
            self,
            net_bound=less(self.net_bound),
            gross_bound=less(self.gross_bound),
            top_ten=None if self.top_ten is None else self.top_ten - by,
            daily_volatility=self.daily_volatility * (1 - min(by * 10, 0.05)),
            capital=self.capital - by,
            turnover=self.turnover - by,
        )

    def violations(
        self, inputs: Inputs, book: Holdings, tolerance: float = 1e-6
    ) -> dict[str, float]:
        """By how much each broken limit is exceeded."""
        held, x = inputs.current, book.net
        total = x + inputs.index_weights @ book.index
        found: dict[str, float] = {}

        def note(name: str, excess: float) -> None:
            if excess > tolerance:
                found[name] = excess

        cash_trade, futures_trade = book.cash - held.cash, book.futures - held.futures
        note("cash", _outside(book.cash, self.cash_low, self.cash_high))
        note("futures", _outside(book.futures, self.futures_low, self.futures_high))
        note("position", _outside(x, self.name_low, self.name_high))
        traded = np.abs(cash_trade) + np.abs(futures_trade)
        note("participation", float((traded - self.trade_max).max(initial=0.0)))
        for name, row, offset, bound in zip(
            self.net_names, self.net_rows, self.net_offset, self.net_bound, strict=True
        ):
            note(name, abs(float(row @ total) - offset) - bound)
        for name, row, on_index, bound in zip(
            self.gross_names, self.gross_rows, self.gross_on_index, self.gross_bound, strict=True
        ):
            note(name, float(row @ np.abs(x) + on_index * np.abs(book.index).sum()) - bound)
        if self.top_ten is not None:
            note("top_ten", float(np.sort(np.abs(x))[-10:].sum()) - self.top_ten)
        if self.index_gross is not None:
            note("overlay", float(np.abs(book.index).sum()) - self.index_gross)
            note("overlay_long", float(book.index.max(initial=0.0)))
        note(
            "volatility",
            float(inputs.risk.volatility(total - self.offset)) - self.daily_volatility,
        )
        note("capital", capital_used(inputs, book) - self.capital)
        note("turnover", float(traded.sum()) - self.turnover)
        return found


def _outside(values: FloatArray, low: FloatArray, high: FloatArray) -> float:
    return float(np.maximum(low - values, values - high).max(initial=0.0))


def capital_used(inputs: Inputs, book: Holdings) -> float:
    """Shares in full, futures at their margin, less the credit for pledged shares."""
    credit = 0.0 if inputs.collateral is None else float(inputs.collateral @ book.cash)
    margin = inputs.margin @ np.abs(book.futures) + inputs.index_margin @ np.abs(book.index)
    return float(book.cash.sum() + margin) - credit


def outside_futures(inputs: Inputs) -> FloatArray:
    """How much a position counts towards the limit on names without futures."""
    tight = np.zeros(len(inputs.fno), bool) if inputs.band is None else inputs.band <= TIGHT_BAND
    return np.where(inputs.fno, 0.0, np.where(tight, 2.0, 1.0))


def is_style(factor: str) -> bool:
    """Style factors of BT-IND1; the others are the country and the industries."""
    return factor != "COUNTRY" and not factor.startswith(("SECTOR_", "MACRO_"))


@dataclass(frozen=True)
class Relaxed:
    turnover: float = 1.0
    style: float = 1.0
    sector_net: float = 1.0


def _dummies(codes: IntArray, *, skip: int | None = None) -> tuple[IntArray, FloatArray]:
    groups = np.unique(codes)
    if skip is not None:
        groups = groups[groups != skip]
    return groups, (codes[None, :] == groups[:, None]).astype(np.float64)


def build_constraints(
    inputs: Inputs, config: OptimiserConfig, risk: RiskConfig, relaxed: Relaxed | None = None
) -> Constraints:
    """The limits of the day. ``relaxed`` can loosen turnover, style and sector net, and
    nothing else. ``inputs.exposure`` shrinks every limit on the size of the book, so
    that the book gets smaller whichever of them holds it.

    A position over its cap (a price move, a fallen ADV) has to come down as fast as the
    participation limit allows (``forced_share`` of it: an exact amount could not be met
    in whole shares); the cap itself is out of reach that day. No other name gets that
    room."""
    relaxed = relaxed or Relaxed()
    limits, long_only = risk.limits, risk.book_mode == "long_only"
    held, n, size = inputs.current, len(inputs.alpha), inputs.exposure
    trade_max = np.where(inputs.frozen, 0.0, config.participation_max * inputs.adv)

    # Futures: free in F&O names, reduce-only when restricted or gone from the list.
    toward_zero_low, toward_zero_high = np.minimum(held.futures, 0), np.maximum(held.futures, 0)
    free = inputs.fno & ~inputs.restricted & (not long_only)
    futures_low = np.where(free, -np.inf, toward_zero_low)
    no_longs = config.shorts_only_via_futures
    futures_high = np.where(free & (not no_longs), np.inf, toward_zero_high)

    liquid = limits.days_to_liquidate_name.soft * limits.liquidation.adv_participation * inputs.adv
    if long_only:
        if inputs.benchmark is None:
            raise ValueError("the long-only book needs benchmark weights")
        offset = inputs.benchmark
        active = size * risk.long_only.single_name_active_abs.soft
        high = np.minimum(offset + active, np.maximum(liquid, 0.0))
        low = np.minimum(np.maximum(offset - active, 0.0), high)
    else:
        offset = np.zeros(n)
        high = size * np.minimum(limits.single_name_long.soft, liquid)
        low = -size * np.minimum(limits.single_name_short.soft, liquid)
    now = held.net
    # Where the bound cannot be reached today: most of the way a day allows.
    high = np.maximum(high, now - config.forced_share * trade_max)
    low = np.minimum(low, now + config.forced_share * trade_max)
    cash_high = np.full(n, np.inf)
    if inputs.sell_only is not None:
        cash_high = np.where(inputs.sell_only, held.cash, cash_high)
        low = np.where(inputs.sell_only, np.minimum(low, now), low)

    net: list[tuple[str, FloatArray, float]] = []
    gross: list[tuple[str, FloatArray, float, float]] = []
    ones = np.ones(n)
    if long_only:  # its cash alone is an active beta, so this one stays
        net.append(("beta", inputs.beta, risk.long_only.active_beta_abs_hard))
    else:
        net.append(("net", ones, size * limits.net_exposure_abs.soft))
        net.append(("beta", inputs.beta, size * limits.predicted_beta_abs.soft))
        gross.append(("gross", ones, 1.0, size * limits.gross.soft))
        outside = outside_futures(inputs)
        gross.append(("non_fno_gross", outside, 0.0, size * limits.non_fno_gross.soft))
    for code, row in zip(*_dummies(inputs.sector), strict=True):
        bound = size * limits.sector_net_abs.soft * relaxed.sector_net
        net.append((f"sector_net:{code}", row, bound))
        if not long_only:
            gross.append((f"sector_gross:{code}", row, 0.0, size * limits.sector_gross.soft))
    if inputs.business_group is not None:
        for code, row in zip(*_dummies(inputs.business_group, skip=NO_GROUP), strict=True):
            net.append((f"group_net:{code}", row, size * limits.business_group_net_abs.soft))
            if not long_only:
                gross.append(
                    (f"group_gross:{code}", row, 0.0, size * limits.business_group_gross.soft)
                )
    for k, factor in enumerate(inputs.risk.factors):
        if is_style(factor):
            bound = config.style_overrides.get(factor, limits.style_exposure_abs_std.soft)
            bound = size * bound * relaxed.style
            net.append((f"style:{factor}", inputs.risk.exposures[:, k], bound))

    rows = np.vstack([row for _, row, _ in net])
    annual = (
        risk.long_only.tracking_error_annual.hard
        if long_only
        else config.risk_cap_multiple * limits.ex_ante_vol_annual.soft
    )
    buffer = config.cash_buffer_long_only if long_only else config.cash_buffer
    return Constraints(
        long_only=long_only,
        cash_low=np.zeros(n),
        cash_high=cash_high,
        futures_low=futures_low,
        futures_high=futures_high,
        name_low=low,
        name_high=high,
        trade_max=trade_max,
        net_names=tuple(name for name, _, _ in net),
        net_rows=rows,
        net_offset=rows @ offset,
        net_bound=np.array([bound for _, _, bound in net]),
        gross_names=tuple(name for name, _, _, _ in gross),
        gross_rows=np.array([row for _, row, _, _ in gross]).reshape(len(gross), n),
        gross_on_index=np.array([on for _, _, on, _ in gross]),
        gross_bound=np.array([bound for _, _, _, bound in gross]),
        top_ten=None if long_only else size * limits.top10_gross.soft,
        index_gross=risk.long_only.overlay_gross_hard if long_only else None,
        daily_volatility=size * annual / float(np.sqrt(SESSIONS_PER_YEAR)),
        capital=1.0 - buffer,
        turnover=config.turnover_max * relaxed.turnover,
        offset=offset,
    )
