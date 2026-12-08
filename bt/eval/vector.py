"""Vectorised research engine: target weights in, daily net returns out (spec 08 D1, D3,
s3.3; ticket P2-04).

Weights decided on session ``t`` are traded on session ``t + delay_days`` at that
session's open, VWAP or close, never earlier. Between rebalances positions drift with
prices. A name that cannot be traded keeps its position and the gap is reported.

One session, in order:

1. Positions earn the move from the previous close to the execution price.
2. If a decision executes today, each tradable name is moved to ``weight x NAV`` at the
   execution price; costs are taken from cash. Where a sale is blocked, purchases are
   cut pro rata by the cash it would have raised, so a block never becomes leverage.
3. Positions earn the move from the execution price to the close.
4. A security on its last traded session is turned into cash at its delisting return.
5. Cash earns the cash return of the session, if one is given.

This engine is for fast research over many trials. It knows no lots, no settlement and
no margin; the event-driven engine is the record for anything promoted (spec 08 D1).
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pyarrow as pa

from bt.common.errors import BTError
from bt.common.hashing import hash_object
from bt.common.metrics import ENGINE_INVOCATIONS
from bt.common.rules import Segment, Side
from bt.costs.config import ExecStyle
from bt.costs.model import CostModel, ExplicitTerms, impact_fraction
from bt.eval.prices import BoolArray, FloatArray, PriceSet, forward_fill
from bt.eval.registry.core import TrialRegistry, active_registry, summary_metrics

ExecPx = Literal["vwap", "open", "close"]
_STYLE: dict[str, ExecStyle] = {"vwap": "VWAP_NEXT", "open": "OPEN_NEXT", "close": "CLOSE_NEXT"}
_EPS = 1e-12


class BacktestError(BTError):
    """A backtest was asked for something it must not do, or went bankrupt."""


@dataclass(frozen=True)
class Weights:
    """Signed target weights as fractions of NAV, one row per decision session."""

    decided_on: tuple[dt.date, ...]
    ids: tuple[int, ...]
    values: FloatArray

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.decided_on), len(self.ids)):
            raise ValueError(
                f"weights have shape {self.values.shape}, expected "
                f"{(len(self.decided_on), len(self.ids))}"
            )
        if any(a >= b for a, b in zip(self.decided_on, self.decided_on[1:], strict=False)):
            raise ValueError("decision dates must be strictly ascending")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("security ids must be unique")
        if not np.isfinite(self.values).all():
            raise ValueError("weights must be finite numbers; use 0 for no position")


@dataclass(frozen=True)
class VectorCosts:
    """How trades are costed. ``capital_inr`` is the rupee value of a NAV of 1.0 at the
    start: fixed charges and market impact depend on the size of the book."""

    model: CostModel
    capital_inr: float
    exchange: str = "NSE"
    long_segment: Segment = Segment.EQ_DELIVERY
    short_segment: Segment | None = None  # None: negative weights are refused
    multiplier: float = 1.0  # stress runs: 1.5, 2.0
    participation_flag: float = 0.05  # trades above this share of a day's value are counted

    def __post_init__(self) -> None:
        if not self.capital_inr > 0:
            raise ValueError("capital_inr must be positive")
        if self.multiplier < 0:
            raise ValueError("multiplier must not be negative")

    def settings(self) -> dict[str, Any]:
        return {
            "capital_inr": self.capital_inr,
            "exchange": self.exchange,
            "long_segment": self.long_segment.value,
            "short_segment": None if self.short_segment is None else self.short_segment.value,
            "multiplier": self.multiplier,
            "costs_config": hash_object(self.model.config.model_dump(mode="json")),
        }


@dataclass(frozen=True)
class VectorResult:
    hypothesis_id: str
    sessions: tuple[dt.date, ...]
    ids: tuple[int, ...]
    returns_net: FloatArray
    returns_gross: FloatArray  # net plus the day's costs over the opening NAV
    nav: FloatArray  # closing NAV, 1.0 before the first session
    weights: FloatArray  # closing positions as fractions of closing NAV
    turnover: FloatArray  # value bought plus value sold, over NAV at execution
    cost_explicit: FloatArray  # fractions of the opening NAV
    cost_implicit: FloatArray
    unfilled: FloatArray  # wanted trades that could not be done, over NAV at execution
    diagnostics: dict[str, Any] = field(default_factory=dict)
    result_hash: str = ""
    trial_id: str = ""  # the run's id in the trial registry

    @property
    def promotable(self) -> bool:
        """False for a run that no promotion gate may use (no costs, same-bar fills)."""
        return not self.diagnostics["not_promotable"]

    def to_table(self) -> pa.Table:
        return pa.table(
            {
                "trade_date": pa.array(self.sessions, type=pa.date32()),
                "return_net": self.returns_net,
                "return_gross": self.returns_gross,
                "nav": self.nav,
                "turnover": self.turnover,
                "cost_explicit": self.cost_explicit,
                "cost_implicit": self.cost_implicit,
                "unfilled": self.unfilled,
            }
        )


def _align(weights: Weights, prices: PriceSet) -> FloatArray:
    column_of = {security_id: j for j, security_id in enumerate(prices.ids)}
    unknown = [security_id for security_id in weights.ids if security_id not in column_of]
    if unknown:
        raise ValueError(f"weights name securities the price set does not hold: {unknown[:10]}")
    out = np.zeros((len(weights.decided_on), len(prices.ids)))
    out[:, [column_of[security_id] for security_id in weights.ids]] = weights.values
    return out


def _execution_rows(
    weights: Weights, prices: PriceSet, delay_days: int
) -> tuple[dict[int, int], int]:
    row_of = {day: i for i, day in enumerate(prices.sessions)}
    not_sessions = [day for day in weights.decided_on if day not in row_of]
    if not_sessions:
        raise ValueError(
            f"decision dates that are not sessions of the price set: {not_sessions[:5]}"
        )
    rows: dict[int, int] = {}
    dropped = 0
    for k, day in enumerate(weights.decided_on):
        at = row_of[day] + delay_days
        if at < len(prices.sessions):
            rows[at] = k
        else:
            dropped += 1
    return rows, dropped


class _Costing:
    """Costs of one execution session, in NAV units."""

    def __init__(self, costs: VectorCosts, prices: PriceSet, style: ExecStyle) -> None:
        if not prices.has_cost_inputs:
            raise BacktestError(
                "costs were asked for but the price set has no adv_inr, sigma, half_spread and y; "
                "build it with a cost model, or run without costs (not promotable)"
            )
        self._costs = costs
        self._prices = prices
        impact = costs.model.config.impact
        self._k = impact.style_multiplier[style]
        self._exponent = impact.cost_exponent
        self._terms: dict[tuple[dt.date, Segment, Side], ExplicitTerms] = {}

    def usable(self, i: int) -> BoolArray:
        p = self._prices
        assert p.adv_inr is not None
        assert p.sigma is not None
        assert p.half_spread is not None
        usable: BoolArray = (
            np.isfinite(p.adv_inr[i])
            & (np.nan_to_num(p.adv_inr[i]) > 0)
            & np.isfinite(p.sigma[i])
            & np.isfinite(p.half_spread[i])
        )
        return usable

    def _explicit(self, day: dt.date, segment: Segment, side: Side, value: FloatArray) -> float:
        key = (day, segment, side)
        if key not in self._terms:
            self._terms[key] = self._costs.model.explicit_terms(
                day, self._costs.exchange, segment, side
            )
        return float(self._terms[key].cost(value).sum())

    def charge(
        self, i: int, before: FloatArray, after: FloatArray
    ) -> tuple[float, float, float, int]:
        """Explicit cost, implicit cost (NAV units), highest participation and the
        number of trades above the participation flag, for moving ``before`` to ``after``."""
        costs, p = self._costs, self._prices
        assert p.adv_inr is not None
        assert p.sigma is not None
        assert p.half_spread is not None
        assert p.y is not None
        day, capital = p.sessions[i], costs.capital_inr
        long_delta = (np.maximum(after, 0) - np.maximum(before, 0)) * capital
        short_delta = (np.minimum(after, 0) - np.minimum(before, 0)) * capital
        explicit = self._explicit(day, costs.long_segment, Side.BUY, np.maximum(long_delta, 0))
        explicit += self._explicit(day, costs.long_segment, Side.SELL, np.maximum(-long_delta, 0))
        if costs.short_segment is not None:
            segment = costs.short_segment
            explicit += self._explicit(day, segment, Side.BUY, np.maximum(short_delta, 0))
            explicit += self._explicit(day, segment, Side.SELL, np.maximum(-short_delta, 0))
        traded = np.abs(after - before)
        moving = traded > 0
        participation = np.divide(
            traded * capital, p.adv_inr[i], out=np.zeros_like(traded), where=moving
        )
        sigma = np.where(moving, p.sigma[i], 0.0)
        half_spread = np.where(moving, p.half_spread[i], 0.0)
        fraction = self._k * (
            half_spread + impact_fraction(participation, sigma, p.y, self._exponent)
        )
        implicit = float((traded * fraction).sum())
        over = int((participation > costs.participation_flag).sum())
        return (
            explicit / capital * costs.multiplier,
            implicit * costs.multiplier,
            float(participation.max(initial=0.0)),
            over,
        )


def vector_backtest(
    weights: Weights,
    prices: PriceSet,
    *,
    hypothesis_id: str,
    exec_px: ExecPx = "vwap",
    delay_days: int = 1,
    costs: VectorCosts | None = None,
    diagnostic: bool = False,
    cash_return: FloatArray | None = None,
    max_gross: float = 1.0,
    data_snapshot_id: str = "",
    universe_id: str = "",
    parent_trial_id: str = "",
    registry: TrialRegistry | None = None,
) -> VectorResult:
    """Run one trial and put it on record. See the module text for the order of events
    in a session.

    The run is admitted by the trial registry first (the active one unless ``registry``
    is given): the hypothesis must be registered, open, within its trial budget, and
    the sessions outside its unopened vault. The result, or the failure, is logged
    before this returns. There is no way to run off the record.

    ``delay_days = 0`` (trading at the close the decision was made on) is refused unless
    ``diagnostic`` is set, and such a run is never promotable; neither is a run without
    costs. ``max_gross`` bounds the sum of absolute weights of a decision.
    """
    if not hypothesis_id.strip():
        raise BacktestError("a backtest needs a hypothesis_id: every run is a registered trial")
    book = registry if registry is not None else active_registry()
    digest = hashlib.sha256()
    digest.update(hash_object([day.isoformat() for day in weights.decided_on]).encode())
    digest.update(hash_object(list(weights.ids)).encode())
    digest.update(np.ascontiguousarray(weights.values, dtype=np.float64).tobytes())
    parameters = {
        "engine": "vector",
        "exec_px": exec_px,
        "delay_days": delay_days,
        "max_gross": max_gross,
        "costs": None if costs is None else costs.settings(),
        "cash_return": cash_return is not None,
        "weights_sha256": digest.hexdigest(),
    }
    cfg = {**parameters, "securities": len(prices.ids), "data_snapshot_id": data_snapshot_id}
    ticket = book.admit(
        hypothesis_id,
        engine="vector",
        param_hash=hash_object(parameters),
        date_range=(prices.sessions[0], prices.sessions[-1]),
        diagnostic=diagnostic,
    )
    ENGINE_INVOCATIONS.labels(engine="vector").inc()
    try:
        result = _simulate(
            weights,
            prices,
            hypothesis_id=hypothesis_id,
            exec_px=exec_px,
            delay_days=delay_days,
            costs=costs,
            diagnostic=diagnostic,
            cash_return=cash_return,
            max_gross=max_gross,
            data_snapshot_id=data_snapshot_id,
        )
    except Exception as error:
        book.log_failure(ticket, cfg=cfg, error=error)
        raise
    record = book.log_trial(
        ticket,
        cfg=cfg,
        metrics={
            **summary_metrics(result.returns_net, result.returns_gross),
            "promotable": float(result.promotable),
        },
        sessions=result.sessions,
        returns_net=result.returns_net,
        returns_gross=result.returns_gross,
        result_hash=result.result_hash,
        data_snapshot_id=data_snapshot_id,
        universe_id=universe_id,
        parent_trial_id=parent_trial_id,
    )
    return replace(result, trial_id=record.trial_id)


def _simulate(
    weights: Weights,
    prices: PriceSet,
    *,
    hypothesis_id: str,
    exec_px: ExecPx,
    delay_days: int,
    costs: VectorCosts | None,
    diagnostic: bool,
    cash_return: FloatArray | None,
    max_gross: float,
    data_snapshot_id: str,
) -> VectorResult:
    if exec_px not in _STYLE:
        raise ValueError(f"exec_px must be one of {sorted(_STYLE)}")
    if delay_days < 0:
        raise ValueError("delay_days must not be negative")
    style = _STYLE[exec_px]
    if delay_days == 0:
        if not diagnostic:
            raise BacktestError(
                "delay_days = 0 trades at the close the decision was made on; "
                "allowed only as a labelled diagnostic (diagnostic=True)"
            )
        if exec_px != "close":
            raise BacktestError("with delay_days = 0 only the close can be the execution price")
        style = "CLOSE_SAME_DIAGNOSTIC"
    sessions, securities = prices.shape
    if cash_return is not None and cash_return.shape != (sessions,):
        raise ValueError(f"cash_return has shape {cash_return.shape}, expected {(sessions,)}")

    target_weights = _align(weights, prices)
    gross = np.abs(target_weights).sum(axis=1)
    if (gross > max_gross + 1e-9).any():
        worst = weights.decided_on[int(gross.argmax())]
        raise BacktestError(
            f"weights decided on {worst} add up to {gross.max():.4f} in absolute value, "
            f"above max_gross = {max_gross}"
        )
    if (target_weights < 0).any() and costs is not None and costs.short_segment is None:
        raise BacktestError(
            "negative weights need a short_segment in the costs: shares cannot be held "
            "short overnight in the cash market"
        )
    execution_row, dropped = _execution_rows(weights, prices, delay_days)
    exec_prices = prices.execution_prices(exec_px)
    costing = None if costs is None else _Costing(costs, prices, style)

    mark = forward_fill(prices.close)
    with np.errstate(invalid="ignore", divide="ignore"):
        growth = np.ones_like(mark)
        growth[1:] = mark[1:] / mark[:-1]
    growth = np.where(np.isfinite(growth), growth, 1.0)

    nav = np.empty(sessions)
    net = np.empty(sessions)
    gross_returns = np.empty(sessions)
    held = np.zeros((sessions, securities))
    turnover = np.zeros(sessions)
    cost_explicit = np.zeros(sessions)
    cost_implicit = np.zeros(sessions)
    unfilled = np.zeros(sessions)
    counts = dict.fromkeys(
        (
            "trades",
            "blocked",
            "uncosted",
            "cash_limited",
            "terminal_events",
            "stale_position_days",
        ),
        0,
    )
    over_flag = 0
    max_participation = 0.0

    positions = np.zeros(securities)
    cash = 1.0
    nav_before = 1.0
    for i in range(sessions):
        k = execution_row.get(i)
        if k is None:
            positions = positions * growth[i]
        else:
            px, close = exec_prices[i], prices.close[i]
            priced = np.isfinite(px) & np.isfinite(close) & (np.nan_to_num(px) > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                pre = px / mark[i - 1] if i else np.ones(securities)
                post = close / px
            pre = np.where(priced, np.where(np.isfinite(pre), pre, 1.0), growth[i])
            post = np.where(priced, post, 1.0)
            at_exec = positions * pre
            nav_exec = cash + float(at_exec.sum())
            if nav_exec <= 0:
                raise BacktestError(f"NAV is not positive on {prices.sessions[i]}")
            wanted = target_weights[k] * nav_exec - at_exec
            moving = np.abs(wanted) > _EPS
            allowed = priced & np.where(wanted > 0, prices.can_buy[i], prices.can_sell[i])
            counts["blocked"] += int((moving & ~allowed).sum())
            if costing is not None:
                costed = costing.usable(i)
                counts["uncosted"] += int((moving & allowed & ~costed).sum())
                allowed &= costed
            delta = np.where(moving & allowed, wanted, 0.0)
            # A sale that could not be done must not be replaced by borrowed cash:
            # purchases shrink pro rata by what the missing sales would have paid.
            shortfall = float((delta - wanted).sum())
            buying = float(delta[delta > 0].sum())
            if shortfall > _EPS and buying > 0:
                delta = np.where(delta > 0, delta * max(0.0, 1.0 - shortfall / buying), delta)
                counts["cash_limited"] += 1
            after = at_exec + delta
            counts["trades"] += int((delta != 0).sum())
            turnover[i] = float(np.abs(delta).sum()) / nav_exec
            unfilled[i] = float(np.abs(wanted - delta).sum()) / nav_exec
            if costing is not None:
                explicit, implicit, top, over = costing.charge(i, at_exec, after)
                cost_explicit[i] = explicit / nav_before
                cost_implicit[i] = implicit / nav_before
                max_participation = max(max_participation, top)
                over_flag += over
                cash = nav_exec - float(after.sum()) - explicit - implicit
            else:
                cash = nav_exec - float(after.sum())
            positions = after * post

        if prices.terminal_return is not None:
            ending = np.isfinite(prices.terminal_return[i]) & (positions != 0)
            if ending.any():
                cash += float((positions[ending] * (1.0 + prices.terminal_return[i][ending])).sum())
                positions = np.where(ending, 0.0, positions)
                counts["terminal_events"] += int(ending.sum())
        counts["stale_position_days"] += int(
            ((positions != 0) & ~np.isfinite(prices.close[i])).sum()
        )
        if cash_return is not None:
            cash *= 1.0 + float(cash_return[i])

        nav[i] = cash + float(positions.sum())
        if nav[i] <= 0:
            raise BacktestError(f"NAV is not positive on {prices.sessions[i]}")
        net[i] = nav[i] / nav_before - 1.0
        gross_returns[i] = net[i] + cost_explicit[i] + cost_implicit[i]
        held[i] = positions / nav[i]
        nav_before = float(nav[i])

    not_promotable = []
    if costs is None:
        not_promotable.append("no costs")
    if delay_days == 0:
        not_promotable.append("same-bar execution")
    settings = {
        "hypothesis_id": hypothesis_id,
        "exec_px": exec_px,
        "delay_days": delay_days,
        "style": style,
        "max_gross": max_gross,
        "data_snapshot_id": data_snapshot_id,
        "costs": None if costs is None else costs.settings(),
        "cash_return": cash_return is not None,
    }
    diagnostics: dict[str, Any] = {
        **settings,
        **counts,
        "decisions": len(weights.decided_on),
        "decisions_dropped": dropped,
        "max_participation": max_participation,
        "trades_over_participation_flag": over_flag,
        "not_promotable": not_promotable,
        "price_notes": list(prices.notes),
    }
    digest = hashlib.sha256()
    digest.update(hash_object(settings).encode())
    digest.update(hash_object([day.isoformat() for day in prices.sessions]).encode())
    digest.update(hash_object(list(prices.ids)).encode())
    for array in (net, gross_returns, held, turnover, cost_explicit, cost_implicit, unfilled):
        digest.update(np.ascontiguousarray(array).tobytes())
    return VectorResult(
        hypothesis_id=hypothesis_id,
        sessions=prices.sessions,
        ids=prices.ids,
        returns_net=net,
        returns_gross=gross_returns,
        nav=nav,
        weights=held,
        turnover=turnover,
        cost_explicit=cost_explicit,
        cost_implicit=cost_implicit,
        unfilled=unfilled,
        diagnostics=diagnostics,
        result_hash=digest.hexdigest(),
    )
