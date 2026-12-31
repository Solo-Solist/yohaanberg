"""The event-driven daily engine for cash equities (spec 08 s3.3, s3.4; ticket P2-05).

One session, in the order of spec 08 s3.4 (steps for futures, options and margin are
not built yet and are named where they will go):

1.  The rules of the day are read as of the session (inside each call that needs them).
2.  Corporate actions with this ex-date are applied to holdings and open orders.
3.  Holdings in securities that stopped trading become cash at their delisting value.
4.  Trades and other cash due today settle.
5.  (Expiry of derivatives.)  6. (Universe: the strategy reads it from its portal view.)
7.  (Margin check.)
8.  AUCTION: orders at the open fill.
9.  CONTINUOUS: VWAP and limit orders fill.
10. CLOSE: orders at the close fill.
11. Holdings are marked at the close. Costs were charged with each fill.
12. NAV, cash buckets and counts are recorded.
13. DECISION: the strategy sees the book and its point-in-time view and returns a
    target; open orders are cancelled and new ones made, eligible from a later session.
14. The state of the book and its open orders is hashed.

Within a phase sales fill before purchases, each side in order of order id.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_FLOOR, Decimal
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from bt.common.calendars import TradingCalendar
from bt.common.hashing import hash_object
from bt.common.metrics import ENGINE_INVOCATIONS
from bt.common.rules import MarketRules, Side
from bt.common.timeutil import IST
from bt.costs.config import OTHER_BUCKET, ExecStyle
from bt.costs.model import CostModel
from bt.data.adjust.delisting import TerminalEvent
from bt.data.adjust.engine import DIVIDEND_TYPES, Event
from bt.data.portal import DataPortal, PortalView
from bt.eval.event.fills import PAISA, PHASE_OF, Bar, Fill, FillModel, Liquidity, Order, Phase
from bt.eval.event.ledger import ONE, ZERO, ActionResult, Ledger
from bt.eval.prices import FloatArray, PriceSet
from bt.eval.registry.core import TrialRegistry, active_registry, summary_metrics
from bt.eval.vector import BacktestError

_PHASES: tuple[Phase, ...] = ("AUCTION", "CONTINUOUS", "CLOSE")


@dataclass(frozen=True)
class EventConfig:
    hypothesis_id: str
    initial_cash: Decimal
    exec_style: ExecStyle = "VWAP_NEXT"
    delay_days: int = 1
    decision_time: dt.time = dt.time(20, 0)
    max_participation: float = 0.05
    carry_remainder: bool = True
    cost_multiplier: float = 1.0
    usable_sale_proceeds: Decimal = ONE
    dividend_payment_lag: int = 0  # sessions from the ex-date to the cash
    lock_fill_fraction: float = 0.0
    exchange: str = "NSE"
    data_snapshot_id: str = ""

    def __post_init__(self) -> None:
        if not self.hypothesis_id.strip():
            raise BacktestError("a backtest needs a hypothesis_id: every run is a registered trial")
        if self.delay_days < 1:
            raise BacktestError(
                "delay_days must be at least 1: this engine never fills on the decision session"
            )
        if self.exec_style not in PHASE_OF:
            raise ValueError(f"exec_style {self.exec_style!r} cannot be filled by this engine")
        if self.exec_style == "LIMIT":
            raise ValueError("exec_style LIMIT needs a limit price, which no strategy can give yet")
        if self.dividend_payment_lag < 0:
            raise ValueError("dividend_payment_lag must not be negative")

    def settings(self) -> dict[str, Any]:
        return {name: str(getattr(self, name)) for name in sorted(self.__dataclass_fields__)}


class MarketData:
    """Unadjusted bars and liquidity estimates by session, as the engine steps through
    them. The engine holds the whole sample; a strategy sees only its portal view."""

    def __init__(
        self,
        sessions: Sequence[dt.date],
        bars: Mapping[dt.date, Mapping[int, Bar]],
        liquidity: Mapping[dt.date, Mapping[int, Liquidity]],
    ) -> None:
        self.sessions = tuple(sessions)
        if any(a >= b for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly ascending")
        self._bars = bars
        self._liquidity = liquidity

    def bars(self, session: dt.date) -> Mapping[int, Bar]:
        return self._bars.get(session, {})

    def liquidity(self, session: dt.date) -> Mapping[int, Liquidity]:
        return self._liquidity.get(session, {})

    @classmethod
    def from_tables(
        cls, raw: pa.Table, prices: PriceSet, *, buckets: Mapping[int, str] | None = None
    ) -> MarketData:
        """``raw``: unadjusted portal bars (``adjusted="none"``) with open, high, low,
        close, prev_close, volume and optionally vwap and turnover_inr. Where the file with
        the average prices was missing, they are what was paid over the shares traded.
        ``prices``: the adjusted panel of the same sessions, built with a cost model, for
        the liquidity estimates."""
        if not prices.has_cost_inputs:
            raise BacktestError(
                "the price set has no liquidity estimates; build it with a cost model"
            )
        assert prices.adv_inr is not None
        assert prices.sigma is not None
        assert prices.half_spread is not None
        columns = raw.to_pydict()
        vwaps = columns.get("vwap") or [None] * raw.num_rows
        paid = columns.get("turnover_inr") or [None] * raw.num_rows
        bars: dict[dt.date, dict[int, Bar]] = {}
        for i, day in enumerate(columns["trade_date"]):
            vwap, volume = vwaps[i], columns["volume"][i]
            if vwap is None and paid[i] and volume:
                vwap = (paid[i] / volume).quantize(PAISA)
            bars.setdefault(day, {})[columns["security_id"][i]] = Bar(
                open=columns["open"][i],
                high=columns["high"][i],
                low=columns["low"][i],
                close=columns["close"][i],
                prev_close=columns["prev_close"][i],
                volume=volume,
                vwap=vwap,
            )
        liquidity: dict[dt.date, dict[int, Liquidity]] = {}
        usable = (
            np.isfinite(prices.adv_inr)
            & np.isfinite(prices.sigma)
            & np.isfinite(prices.half_spread)
        )
        for i, j in zip(*np.nonzero(usable), strict=True):
            security_id = prices.ids[j]
            liquidity.setdefault(prices.sessions[i], {})[security_id] = Liquidity(
                adv_inr=float(prices.adv_inr[i, j]),
                sigma=float(prices.sigma[i, j]),
                half_spread=float(prices.half_spread[i, j]),
                bucket=(buckets or {}).get(security_id, OTHER_BUCKET),
            )
        return cls(prices.sessions, bars, liquidity)


@dataclass(frozen=True)
class TargetPortfolio:
    """What the book should hold: weights as fractions of NAV, or share quantities.
    A security not named has a target of zero."""

    weights: Mapping[int, float] | None = None
    quantities: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if (self.weights is None) == (self.quantities is None):
            raise ValueError("give either weights or quantities")
        if self.weights is not None and any(w < 0 for w in self.weights.values()):
            raise BacktestError(
                "negative weights: shares cannot be short overnight in the cash market"
            )
        if self.quantities is not None and any(q < 0 for q in self.quantities.values()):
            raise BacktestError(
                "negative quantities: shares cannot be short overnight in the cash market"
            )


@dataclass(frozen=True)
class Context:
    """What a strategy may see at a decision."""

    session: dt.date
    decision_ts: dt.datetime
    nav: float
    positions: Mapping[int, int]
    closes: Mapping[int, Decimal]  # today's closes of securities that traded
    buying_power: Decimal
    view: PortalView | None  # point-in-time data; None when the run has no portal


class Strategy(Protocol):
    def on_decision(self, ctx: Context) -> TargetPortfolio | None: ...


@dataclass(frozen=True)
class DayRecord:
    session: dt.date
    nav: float
    free: Decimal
    blocked: Decimal
    unsettled: Decimal
    costs: Decimal  # explicit costs charged today
    slip: Decimal  # spread and impact paid in fill prices today
    state_hash: str = ""
    stale: tuple[int, ...] = ()  # held securities with no bar today, kept at the last mark


@dataclass(frozen=True)
class Payout:
    """A holding turned into cash at its delisting value (pitfall P5)."""

    security_id: int
    session: dt.date
    quantity: int
    last_close: Decimal
    value_per_share: Decimal
    cash: Decimal

    @property
    def pnl(self) -> Decimal:
        """Against the last traded close, which the book was marked at."""
        return self.cash - self.last_close * self.quantity


@dataclass
class EventResult:
    hypothesis_id: str
    days: list[DayRecord]
    fills: list[Fill]
    actions: list[ActionResult]
    payouts: list[Payout] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    result_hash: str = ""
    trial_id: str = ""  # the run's id in the trial registry

    @property
    def sessions(self) -> tuple[dt.date, ...]:
        return tuple(day.session for day in self.days)

    @property
    def nav(self) -> FloatArray:
        return np.array([day.nav for day in self.days], dtype=np.float64)

    def returns(self, initial_cash: Decimal, *, gross: bool = False) -> FloatArray:
        """Daily net returns; with ``gross``, costs and slip of the day added back."""
        nav = np.concatenate([[float(initial_cash)], self.nav])
        out: FloatArray = nav[1:] / nav[:-1] - 1.0
        if gross:
            paid = np.array([float(day.costs + day.slip) for day in self.days])
            out = out + paid / nav[:-1]
        return out


@dataclass
class Book:
    """Everything that goes from one session to the next."""

    ledger: Ledger
    marks: dict[int, Decimal] = field(default_factory=dict)  # last close of each security
    orders: list[Order] = field(default_factory=list)  # open

    @classmethod
    def opened(cls, config: EventConfig) -> Book:
        return cls(Ledger(config.initial_cash, usable_sale_proceeds=config.usable_sale_proceeds))


OnDay = Callable[[DayRecord, Book, TargetPortfolio | None], None]


@dataclass(frozen=True)
class _Given:
    targets: Mapping[dt.date, TargetPortfolio]

    def on_decision(self, ctx: Context) -> TargetPortfolio | None:
        return self.targets.get(ctx.session)


class EventEngine:
    def __init__(
        self,
        market: MarketData,
        *,
        calendar: TradingCalendar,
        rules: MarketRules,
        cost_model: CostModel,
        events: Sequence[Event] = (),
        terminal: Mapping[int, TerminalEvent] | None = None,
        portal: DataPortal | None = None,
        t1_from: Mapping[int, dt.date] | None = None,
    ) -> None:
        closed = [day for day in market.sessions if not calendar.is_session(day)]
        if closed:
            raise BacktestError(
                f"the market data has sessions on days the exchange was closed: {closed[:5]}"
            )
        self.market = market
        self.calendar = calendar
        self._rules = rules
        self._costs = cost_model
        self._events: dict[dt.date, list[Event]] = {}
        for event in sorted(events, key=lambda e: (e.ex_date, e.security_id, e.ca_type.value)):
            if event.usable:
                self._events.setdefault(event.ex_date, []).append(event)
        self._terminal = dict(terminal or {})
        self._portal = portal
        self._t1_from = dict(t1_from or {})

    # ------------------------------------------------------------------ the run

    def run(
        self,
        strategy: Strategy,
        config: EventConfig,
        *,
        decide_on: Sequence[dt.date] | None = None,
        universe_id: str = "",
        parent_trial_id: str = "",
        registry: TrialRegistry | None = None,
        on_day: OnDay | None = None,
    ) -> EventResult:
        """Step through every session of the market data and put the run on record.
        ``decide_on`` limits the decision step to those sessions (default: every
        session).

        The run is admitted by the trial registry first (the active one unless
        ``registry`` is given) and its result, or its failure, is logged before this
        returns. A strategy that exposes ``params`` (a mapping of plain values) is one
        trial per distinct ``params`` and settings; one that does not is a new trial on
        every run, so that an unknown configuration is never counted as a repeat.
        ``on_day`` is called at the end of each session with its record, the book and
        the target decided on it; it must not change the book.
        """
        sessions = self.market.sessions
        if not sessions:
            raise BacktestError("the market data has no session")
        book = registry if registry is not None else active_registry()
        params = getattr(strategy, "params", None)
        settings = config.settings()
        parameters = {
            "engine": "event",
            "strategy": type(strategy).__qualname__,
            "strategy_params": dict(params) if params is not None else uuid.uuid4().hex,
            "settings": {
                name: value
                for name, value in settings.items()
                if name not in ("hypothesis_id", "data_snapshot_id")
            },
            "decide_on": None if decide_on is None else [day.isoformat() for day in decide_on],
        }
        cfg = {**parameters, "data_snapshot_id": config.data_snapshot_id}
        if params is None:
            cfg["strategy_params"] = None
        ticket = book.admit(
            config.hypothesis_id,
            engine="event",
            param_hash=hash_object(parameters),
            date_range=(sessions[0], sessions[-1]),
        )
        ENGINE_INVOCATIONS.labels(engine="event").inc()
        try:
            # no decision whose orders could only fill after the last session
            fills_from = dict(zip(sessions, sessions[config.delay_days :], strict=False))
            result = self._run(strategy, config, decide_on, fills_from, on_day)
        except Exception as error:
            book.log_failure(ticket, cfg=cfg, error=error)
            raise
        record = book.log_trial(
            ticket,
            cfg=cfg,
            metrics=summary_metrics(
                result.returns(config.initial_cash), result.returns(config.initial_cash, gross=True)
            ),
            sessions=result.sessions,
            returns_net=result.returns(config.initial_cash),
            returns_gross=result.returns(config.initial_cash, gross=True),
            result_hash=result.result_hash,
            data_snapshot_id=config.data_snapshot_id,
            universe_id=universe_id,
            parent_trial_id=parent_trial_id,
        )
        result.trial_id = record.trial_id
        return result

    def replay(
        self,
        targets: Mapping[dt.date, TargetPortfolio],
        config: EventConfig,
        on_day: OnDay | None = None,
    ) -> EventResult:
        """The run that follows from decisions already on record. No trial: nothing is
        chosen here. Only for the shadow of a paper book (``bt.live.paper``)."""
        fills_from = {day: self.calendar.shift(day, config.delay_days) for day in targets}
        return self._run(_Given(targets), config, list(targets), fills_from, on_day)

    def _run(
        self,
        strategy: Strategy,
        config: EventConfig,
        decide_on: Sequence[dt.date] | None,
        fills_from: Mapping[dt.date, dt.date],
        on_day: OnDay | None,
    ) -> EventResult:
        sessions = self.market.sessions
        schedule = set(sessions if decide_on is None else decide_on)
        unknown = sorted(schedule - set(sessions))
        if unknown:
            raise ValueError(f"decision dates that are not sessions of the data: {unknown[:5]}")
        book = Book.opened(config)
        counts: Counter[str] = Counter()
        result = EventResult(config.hypothesis_id, [], [], [])
        chain = hashlib.sha256(hash_object(config.settings()).encode())

        for session in sessions:
            day = self.trade(book, session, config, result, counts)
            target = None
            # 13. decision
            if session in schedule and session in fills_from:
                target = strategy.on_decision(self.context(book, session, day.nav, config))
                if target is not None:
                    counts["decisions"] += 1
                    counts["orders_cancelled_by_new_decision"] += len(book.orders)
                    self.decide(book, session, fills_from[session], target, day.nav, config)
            # 14. state
            state = hash_object(
                {
                    "session": session.isoformat(),
                    "ledger": book.ledger.state(),
                    "orders": [
                        [o.order_id, o.security_id, o.side.value, o.quantity] for o in book.orders
                    ],
                    "nav": repr(day.nav),
                }
            )
            chain.update(state.encode())
            result.days.append(replace(day, state_hash=state))
            if on_day is not None:
                on_day(day, book, target)

        result.diagnostics = {
            **config.settings(),
            **dict(sorted(counts.items())),
            "open_orders_at_end": len(book.orders),
            "delisting_pnl": str(sum((p.pnl for p in result.payouts), ZERO)),
            "fills": len(result.fills),
        }
        result.result_hash = chain.hexdigest()
        return result

    # --------------------------------------------- one session; also the paper ledger's

    def trade(
        self,
        book: Book,
        session: dt.date,
        config: EventConfig,
        result: EventResult,
        counts: Counter[str],
    ) -> DayRecord:
        """Steps 2 to 12: what happens to the book until the close. Fills, corporate
        actions and payouts are added to ``result``."""
        ledger, marks = book.ledger, book.marks
        fill_model = FillModel(
            self._costs,
            exchange=config.exchange,
            lock_fill_fraction=config.lock_fill_fraction,
            cost_multiplier=config.cost_multiplier,
        )
        multiplier = Decimal(repr(config.cost_multiplier))
        bars = self.market.bars(session)
        # 2. corporate actions
        for event in self._events.get(session, ()):
            cum_close = marks.get(event.security_id)
            if cum_close is None:
                continue
            lag = config.dividend_payment_lag if event.ca_type in DIVIDEND_TYPES else 1
            due = self.calendar.shift(session, lag) if lag else session
            done = ledger.apply_action(event, cum_close, cash_due=due)
            if done is not None:
                result.actions.append(done)
                counts["corporate_actions"] += 1
            if event.ca_type not in DIVIDEND_TYPES and event.price_factor is not None:
                marks[event.security_id] = cum_close * event.price_factor
                book.orders = [self._rescale(o, event) for o in book.orders]
        # 3. delistings
        for security_id, ending in self._terminal.items():
            if ending.last_trade_date < session and ledger.quantity(security_id):
                value = ending.last_close * (ONE + ending.delist_return)
                held = ledger.quantity(security_id)
                cash = ledger.delist(
                    security_id, value, cash_due=max(session, ending.effective_date)
                )
                result.payouts.append(
                    Payout(security_id, session, held, ending.last_close, value, cash)
                )
                counts["delistings"] += 1
                book.orders = [o for o in book.orders if o.security_id != security_id]
        # 4. settlement
        ledger.settle(session)

        # 8-10. fills
        costs_today, slip_today = ZERO, ZERO
        sold_today: set[int] = set()
        liquidity = self.market.liquidity(session)
        for phase in _PHASES:
            due_now = [
                o for o in book.orders if PHASE_OF[o.style] == phase and o.eligible_from <= session
            ]
            due_now.sort(key=lambda o: (o.side is Side.BUY, o.order_id))
            for order in due_now:
                book.orders.remove(order)
                fill, remaining, reason = self._execute(
                    order, session, bars, liquidity, ledger, fill_model, multiplier, sold_today
                )
                counts[f"orders_{reason.lower()}"] += 1
                if fill is not None:
                    result.fills.append(fill)
                    costs_today += fill.costs.total * multiplier
                    slip_today += abs(fill.price - fill.reference_price) * fill.quantity
                if remaining and order.carry_remainder:
                    book.orders.append(replace(order, quantity=remaining))
                elif remaining:
                    counts["orders_cancelled_unfilled"] += 1

        # 11-12. marks and the record
        for security_id, bar in bars.items():
            marks[security_id] = bar.close
        stale = [sid for sid in ledger.positions if sid not in bars]
        counts["stale_position_days"] += len(stale)
        nav = ledger.nav({sid: float(marks[sid]) for sid in ledger.positions})
        if nav <= 0:
            raise BacktestError(f"NAV is not positive on {session}")
        return DayRecord(
            session=session,
            nav=nav,
            free=ledger.free,
            blocked=ledger.blocked,
            unsettled=ledger.unsettled,
            costs=costs_today,
            slip=slip_today,
            stale=tuple(sorted(stale)),
        )

    def context(self, book: Book, session: dt.date, nav: float, config: EventConfig) -> Context:
        """What a strategy sees after the close of ``session``."""
        decision_ts = dt.datetime.combine(session, config.decision_time, tzinfo=IST)
        return Context(
            session=session,
            decision_ts=decision_ts,
            nav=nav,
            positions=dict(sorted(book.ledger.positions.items())),
            closes={sid: bar.close for sid, bar in self.market.bars(session).items()},
            buying_power=book.ledger.buying_power(),
            view=None if self._portal is None else self._portal.at(decision_ts),
        )

    def decide(
        self,
        book: Book,
        session: dt.date,
        eligible: dt.date,
        target: TargetPortfolio,
        nav: float,
        config: EventConfig,
    ) -> None:
        """Step 13: orders towards ``target`` take the place of all open ones."""
        deltas = self._deltas(target, book.ledger, book.marks, nav)
        book.orders = [
            Order(
                order_id=f"{session:%Y%m%d}-{number:05d}",
                security_id=security_id,
                side=side,
                quantity=quantity,
                style=config.exec_style,
                decided_on=session,
                eligible_from=eligible,
                max_participation=config.max_participation,
                carry_remainder=config.carry_remainder,
                reason="rebalance",
            )
            for number, (security_id, side, quantity) in enumerate(deltas, 1)
        ]

    # ------------------------------------------------------------------ pieces

    @staticmethod
    def _rescale(order: Order, event: Event) -> Order:
        """An open order follows a split or bonus of its security."""
        if order.security_id != event.security_id or event.share_factor is None:
            return order
        quantity = int((event.share_factor * order.quantity).to_integral_value(ROUND_FLOOR))
        return replace(order, quantity=max(quantity, 1))

    def _settle_on(self, security_id: int, session: dt.date) -> dt.date:
        cycle = self._rules.settlement_cycle(
            "CASH", session, t1_from=self._t1_from.get(security_id)
        )
        return self.calendar.shift(session, cycle.value)

    def _execute(
        self,
        order: Order,
        session: dt.date,
        bars: Mapping[int, Bar],
        liquidity: Mapping[int, Liquidity],
        ledger: Ledger,
        fill_model: FillModel,
        multiplier: Decimal,
        sold_today: set[int],
    ) -> tuple[Fill | None, int, str]:
        """Fill what the rules and the book allow; book it. Returns the fill, the
        quantity left and the reason."""
        bar, estimate = bars.get(order.security_id), liquidity.get(order.security_id)
        selling = order.side is Side.SELL
        cap = ledger.quantity(order.security_id) if selling else None
        if selling and cap == 0:
            return None, 0, "NOTHING_HELD"
        outcome = fill_model.fill(
            order,
            session,
            bar,
            estimate,
            dp_charged=order.security_id in sold_today,
            max_quantity=cap,
        )
        fill = outcome.fill
        reason: str = outcome.reason
        while fill is not None and not selling:
            needed = fill.value + fill.costs.total * multiplier
            power = ledger.buying_power()
            if needed <= power:
                break
            affordable = int(power * fill.quantity / needed)
            affordable = min(affordable, fill.quantity - 1)
            reason = "CASH_LIMITED"
            if affordable <= 0:
                return None, order.quantity, reason
            fill = fill_model.fill(order, session, bar, estimate, max_quantity=affordable).fill
        if fill is None:
            return None, outcome.remaining, reason
        settle_on = self._settle_on(order.security_id, session)
        costs = fill.costs.total * multiplier
        if selling:
            ledger.sell(order.security_id, fill.quantity, fill.price, costs, settle_on=settle_on)
            sold_today.add(order.security_id)
            # A sale capped by the holding leaves nothing more to sell.
            left = min(order.quantity - fill.quantity, ledger.quantity(order.security_id))
        else:
            ledger.buy(order.security_id, fill.quantity, fill.price, costs, settle_on=settle_on)
            left = order.quantity - fill.quantity
        return fill, left, reason

    @staticmethod
    def _deltas(
        target: TargetPortfolio, ledger: Ledger, marks: Mapping[int, Decimal], nav: float
    ) -> list[tuple[int, Side, int]]:
        """Orders that move the book to the target, sized at the latest closes."""
        wanted: dict[int, int] = {}
        if target.quantities is not None:
            wanted = dict(target.quantities)
        else:
            assert target.weights is not None
            for security_id, weight in target.weights.items():
                price = marks.get(security_id)
                if price is None or price <= 0:
                    raise BacktestError(
                        f"security {security_id} has a target weight and no price to size it"
                    )
                wanted[security_id] = int(Decimal(repr(weight * nav)) / price)
        deltas = []
        for security_id in sorted(set(wanted) | set(ledger.positions)):
            change = wanted.get(security_id, 0) - ledger.quantity(security_id)
            if change:
                deltas.append((security_id, Side.BUY if change > 0 else Side.SELL, abs(change)))
        return deltas
