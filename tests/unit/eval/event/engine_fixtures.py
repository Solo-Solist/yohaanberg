"""Helpers of the event engine tests: a small market, scripted strategies, and the
market with corporate actions that the parity tests run on."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import numpy as np

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules
from bt.costs.model import CostModel
from bt.data.adjust.delisting import Method, TerminalEvent
from bt.data.corpactions.subject import CaType
from bt.eval.event.engine import (
    Context,
    EventConfig,
    EventEngine,
    EventResult,
    MarketData,
    TargetPortfolio,
)
from bt.eval.event.fills import Bar, Liquidity
from bt.eval.prices import BAR_FIELDS, price_set_from_bars
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import INDEX, at, eq_rows, make_portal

D = Decimal
H = "H-TEST-0001"
CASH = D("10000000")
LIQUID = Liquidity(adv_inr=5e9, sigma=0.02, half_spread=0.001)
APRIL = (dt.date(2026, 4, 1), dt.date(2026, 4, 20))


def flat_bar(price: str, previous: str | None = None, volume: int = 10_000_000) -> Bar:
    p = D(price)
    return Bar(p, p, p, p, D(previous) if previous else p, volume, vwap=p)


def ranged_bar(price: str, previous: str | None = None, volume: int = 10_000_000) -> Bar:
    p = D(price)
    return Bar(p, p + 2, p - 2, p, D(previous) if previous else p, volume, vwap=p)


def market(
    nse: TradingCalendar,
    closes: dict[int, list[str | None]],
    span: tuple[dt.date, dt.date] = APRIL,
    bars: dict[tuple[int, int], Bar] | None = None,
) -> MarketData:
    """Bars with a small range around each close; ``None`` is a session without a bar;
    ``bars`` replaces single bars by (session number, security)."""
    count = len(next(iter(closes.values())))
    sessions = nse.sessions_in_range(*span)[:count]
    by_day: dict[dt.date, dict[int, Bar]] = {}
    liquidity: dict[dt.date, dict[int, Liquidity]] = {}
    for security_id, series in closes.items():
        previous: str | None = None
        for i, price in enumerate(series):
            liquidity.setdefault(sessions[i], {})[security_id] = LIQUID
            if price is None:
                continue
            bar = (bars or {}).get((i, security_id)) or ranged_bar(price, previous)
            by_day.setdefault(sessions[i], {})[security_id] = bar
            previous = price
    return MarketData(sessions, by_day, liquidity)


class Scripted:
    """Returns the target written for each session number; nothing on other sessions."""

    def __init__(self, data: MarketData, script: dict[int, TargetPortfolio]) -> None:
        self._by_day = {data.sessions[i]: target for i, target in script.items()}
        self.seen: list[Context] = []

    def on_decision(self, ctx: Context) -> TargetPortfolio | None:
        self.seen.append(ctx)
        return self._by_day.get(ctx.session)


def run(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    data: MarketData,
    script: dict[int, TargetPortfolio],
    **options: Any,
) -> tuple[EventResult, Scripted]:
    engine_options = {k: options.pop(k) for k in ("events", "terminal", "t1_from") if k in options}
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model, **engine_options)
    settings: dict[str, Any] = {"hypothesis_id": H, "initial_cash": CASH}
    settings.update(options)
    strategy = Scripted(data, script)
    return engine.run(strategy, EventConfig(**settings)), strategy


def quantities(**holdings: int) -> TargetPortfolio:
    return TargetPortfolio(quantities={int(k[1:]): v for k, v in holdings.items()})


class EqualWeight:
    """Equal weights over the index members known at the decision, from the portal view."""

    def __init__(self) -> None:
        self.decisions: list[tuple[dt.date, list[int]]] = []

    def on_decision(self, ctx: Context) -> TargetPortfolio | None:
        assert ctx.view is not None
        members = [sid for sid in ctx.view.universe(INDEX) if sid in ctx.closes]
        self.decisions.append((ctx.session, members))
        return TargetPortfolio(weights=dict.fromkeys(members, 0.98 / len(members)))


SPLIT, BONUS, PAYOUT = dt.date(2023, 9, 15), dt.date(2024, 2, 9), dt.date(2023, 11, 10)
IDS = list(range(1, 9))
BIG = EventConfig(
    hypothesis_id=H,
    initial_cash=D("1000000000"),
    exec_style="CLOSE_NEXT",
    max_participation=1.0,
    cost_multiplier=0.0,
)


def parity_world(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    *,
    dividend: bool,
    engine_knows_the_actions: bool = True,
) -> tuple[EventEngine, Any, list[dt.date]]:
    """Eight securities with a 1:5 split, a 1:1 bonus and (optionally) a 1.5% dividend;
    raw prices fall on the ex-dates as they would. Returns the engine on raw prices and
    events, the adjusted price set of the same market, and the sessions."""
    actions = [
        event(3, CaType.SPLIT, SPLIT, r="0.2", m="5"),
        event(6, CaType.BONUS, BONUS, r="0.5", m="2"),
    ]
    if dividend:
        actions.append(event(5, CaType.DIVIDEND, PAYOUT, r="0.985"))  # of the last close
    rows = []
    for r in eq_rows(nse):
        r = dict(r, volume=50_000_000, published_at=None)
        for security_id, ex_date, divisor in ((3, SPLIT, 5), (6, BONUS, 2)):
            if r["security_id"] == security_id and r["trade_date"] >= ex_date:
                for name in ("open", "high", "low", "close"):
                    r[name] = (r[name] / divisor).quantize(D("0.01"))
                if r["trade_date"] > ex_date:
                    r["prev_close"] = (r["prev_close"] / divisor).quantize(D("0.01"))
        rows.append(r)
    portal = make_portal(nse, rows, corporate_actions=actions)
    sessions = sorted({r["trade_date"] for r in rows})
    view = portal.at(at(sessions[-1]))
    fields = [name for name in BAR_FIELDS if name != "vwap"]
    prices = price_set_from_bars(
        view.bars(IDS, fields, len(sessions)), sessions, cost_model=cost_model, rules=rules
    )
    raw_fields = ["open", "high", "low", "close", "prev_close", "volume"]
    raw = view.bars(IDS, raw_fields, len(sessions), "none")
    engine = EventEngine(
        MarketData.from_tables(raw, prices),
        calendar=nse,
        rules=rules,
        cost_model=cost_model,
        events=actions if engine_knows_the_actions else (),
        portal=portal,
    )
    return engine, prices, sessions


def busy_world(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    seed: int = 0,
    count: int = 60,
    known: int | None = None,
) -> tuple[EventEngine, dict[dt.date, TargetPortfolio]]:
    """Twelve securities over the first ``count`` sessions of 2026 (or of the calendar)
    with a split, a dividend, a delisting, sessions without a bar and orders too large
    for one day, and a target every few sessions. ``known``: the market data ends after
    that many sessions."""
    rng = np.random.default_rng(seed)
    start = max(dt.date(2026, 1, 1), nse.coverage_start)
    sessions = nse.sessions_in_range(start, nse.coverage_end)[:count]
    ids = list(range(1, 13))
    price = dict(zip(ids, rng.uniform(80, 900, len(ids)), strict=True))
    events = [
        event(2, CaType.SPLIT, sessions[20], r="0.2", m="5"),
        event(3, CaType.DIVIDEND, sessions[31], r="0.98"),
    ]
    gone = TerminalEvent(
        security_id=4,
        kind="COMPULSORY",
        method=Method.NO_RECORD,
        exchange="NSE",
        last_trade_date=sessions[40],
        last_close=D("100"),
        effective_date=sessions[43],
        delist_return=D("-0.55"),
        floor_return=D("-1"),
        cash_per_share=D("45"),
    )
    bars: dict[dt.date, dict[int, Bar]] = {day: {} for day in sessions}
    liquidity: dict[dt.date, dict[int, Liquidity]] = {day: {} for day in sessions}
    last: dict[int, Decimal] = {}
    for i, day in enumerate(sessions):
        for sid in ids:
            if sid == 2 and i == 20:
                price[2] /= 5
            price[sid] = float(price[sid] * np.exp(rng.normal(0, 0.02)))
            liquidity[day][sid] = Liquidity(float(rng.uniform(1e8, 9e8)), 0.02, 0.001)
            if (sid == 4 and i > 40) or rng.random() < 0.03:
                continue
            close, low, high = (
                D(repr(price[sid] * f)).quantize(D("0.05")) for f in (1.0, 0.99, 1.01)
            )
            close = D("100") if sid == 4 and i == 40 else close
            volume = int(rng.integers(2_000, 60_000))
            vwap = (low + high + close) / 3
            bars[day][sid] = Bar(low, high, low, close, last.get(sid, close), volume, vwap)
            last[sid] = close
    targets: dict[dt.date, TargetPortfolio] = {}
    for i in range(0, count, 4):
        priced = [sid for sid in ids if any(sid in bars[day] for day in sessions[: i + 1])]
        weights = rng.dirichlet(np.ones(len(priced))) * 0.97
        weights[rng.random(len(priced)) < 0.3] = 0.0
        held = {sid: float(w) for sid, w in zip(priced, weights, strict=True)}
        if i > 40:
            held.pop(4, None)
        targets[sessions[i]] = TargetPortfolio(weights=held)
    ended = sessions[:known]
    engine = EventEngine(
        MarketData(ended, {day: bars[day] for day in ended}, liquidity),
        calendar=nse,
        rules=rules,
        cost_model=cost_model,
        events=events,
        terminal={4: gone},
    )
    return engine, targets
