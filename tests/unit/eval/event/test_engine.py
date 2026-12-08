"""Event engine for cash equities (P2-05): spec 08 s9 tests A1, A2, A5, A12, A13, A14
and pitfalls P3, P5, P11, P12, P26."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules, Segment, Side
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
from bt.eval.registry import InMemoryRegistry
from bt.eval.vector import BacktestError, VectorCosts, Weights, vector_backtest
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import INDEX, at, eq_rows, make_portal, memberships

D = Decimal
H = "H-TEST-0001"
CASH = D("10000000")
LIQUID = Liquidity(adv_inr=5e9, sigma=0.02, half_spread=0.001)
APRIL = (dt.date(2026, 4, 1), dt.date(2026, 4, 20))


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def cost_model(rules: MarketRules) -> CostModel:
    return CostModel.from_config(CONFIG_DIR, rules)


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


# ------------------------------------------------------------------ the basic day


def test_a_strategy_that_never_trades_keeps_its_cash(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Spec 08 A2."""
    data = market(nse, {1: ["100"] * 5})
    result, strategy = run(nse, rules, cost_model, data, {})
    assert result.nav.tolist() == [1e7] * 5
    assert result.fills == []
    assert all(day.costs == 0 and day.free == CASH for day in result.days)
    assert len(strategy.seen) == 4  # no decision on the last session: nothing could fill
    assert result.diagnostics["fills"] == 0


def test_one_purchase_through_fill_settlement_and_marks_by_hand(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Decide 1,000 shares after the close of 2026-04-01; VWAP of 2026-04-02 is 500.

    Slip = 0.001 + 0.02 x sqrt(500000 / 5e9) = 0.0012: price 500.60, value 5,00,600.
    Costs are the cost model's contract note for that purchase. Settles T+1 on 2026-04-06.
    The close moves to 510 on 2026-04-07: NAV rises by 10,000.
    """
    data = market(nse, {1: ["500", "500", "500", "510"]})
    result, strategy = run(nse, rules, cost_model, data, {0: quantities(s1=1000)})
    (fill,) = result.fills
    assert (fill.session, fill.quantity, fill.price) == (data.sessions[1], 1000, D("500.60"))
    assert fill.session > strategy.seen[0].session  # pitfall P3
    note = cost_model.explicit(data.sessions[1], "NSE", Segment.EQ_DELIVERY, Side.BUY, fill.value)
    costs = note.total.quantize(D("0.01"))
    day1, day2, day3 = result.days[1], result.days[2], result.days[3]
    assert day1.blocked == D("500600.00")
    assert day1.free == CASH - D("500600.00") - costs
    assert day1.nav == pytest.approx(float(CASH - costs - D("600.00")))
    assert (day1.costs, day1.slip) == (note.total, D("600.00"))
    assert day2.blocked == 0  # paid on T+1
    assert day2.free == day1.free
    assert day3.nav == pytest.approx(day2.nav + 10_000)
    assert result.returns(CASH)[1] == pytest.approx(-float(costs + 600) / 1e7)
    assert result.returns(CASH, gross=True)[1] == pytest.approx(0.0, abs=1e-9)
    assert strategy.seen[1].positions == {1: 1000}
    assert strategy.seen[1].closes == {1: D("500")}
    assert strategy.seen[1].decision_ts == at(data.sessions[1])
    assert strategy.seen[1].view is None


def test_weights_are_sized_in_whole_shares_at_the_decision_close(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["300", "300", "300"], 2: ["7000", "7000", "7000"]})
    target = TargetPortfolio(weights={1: 0.5, 2: 0.25})
    result, _ = run(nse, rules, cost_model, data, {0: target}, exec_style="CLOSE_NEXT")
    bought = {fill.security_id: fill.quantity for fill in result.fills}
    assert bought == {1: 16_666, 2: 357}  # floor(50,00,000 / 300), floor(25,00,000 / 7000)
    assert {fill.phase for fill in result.fills} == {"CLOSE"}


# ------------------------------------------------------------------ settlement (P12, A14)


def test_a_purchase_before_the_t1_migration_settles_two_sessions_later(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Sessions: 2023-01-24, 25, 27 (26 is a holiday), 30. Decided on the 24th, bought on
    the 25th under T+2: paid on the 30th, still blocked on the 27th. The last securities
    moved to T+1 on 2023-01-27: decided on the 25th, bought on the 27th, paid on the 30th."""
    span = (dt.date(2023, 1, 24), dt.date(2023, 1, 31))
    data = market(nse, {1: ["100"] * 5}, span)
    old, _ = run(nse, rules, cost_model, data, {0: quantities(s1=1000)})
    assert [day.blocked > 0 for day in old.days] == [False, True, True, False, False]
    new, _ = run(nse, rules, cost_model, data, {1: quantities(s1=1000)})
    assert [day.blocked > 0 for day in new.days] == [False, False, True, False, False]
    # A security that had already moved to T+1 settles the next session even before.
    moved, _ = run(
        nse, rules, cost_model, data, {0: quantities(s1=1000)}, t1_from={1: dt.date(2022, 2, 25)}
    )
    assert [day.blocked > 0 for day in moved.days] == [False, True, False, False, False]
    for result in (old, new, moved):
        for day in result.days:
            assert day.free + day.blocked + day.unsettled >= day.blocked  # buckets add up


def test_a_rotation_is_paid_by_the_sales_of_the_same_session(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100"] * 5, 2: ["100"] * 5})
    script = {0: quantities(s1=99_000), 2: quantities(s2=98_000)}
    result, _ = run(nse, rules, cost_model, data, script)
    sides = [(f.session, f.side, f.security_id) for f in result.fills]
    assert sides == [
        (data.sessions[1], Side.BUY, 1),
        (data.sessions[3], Side.SELL, 1),  # the sale fills first and funds the purchase
        (data.sessions[3], Side.BUY, 2),
    ]
    assert result.fills[2].quantity == 98_000
    assert result.days[3].free < 0 < result.days[3].unsettled  # paid from proceeds still due
    assert result.days[4].free > 0
    strict, _ = run(nse, rules, cost_model, data, script, usable_sale_proceeds=D(0))
    assert strict.fills[2].quantity < 1_000  # only the little settled cash left
    assert strict.diagnostics["orders_cash_limited"] == 1


# ------------------------------------------------------------------ fills over days


def test_a_locked_stock_is_not_bought_until_it_trades_again(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Spec 08 A12 / pitfall P11."""
    locked = {(1, 1): flat_bar("110", "100"), (2, 1): flat_bar("121", "110")}
    data = market(nse, {1: ["100", "110", "121", "125", "125"]}, bars=locked)
    result, _ = run(nse, rules, cost_model, data, {0: quantities(s1=1000)})
    assert [fill.session for fill in result.fills] == [data.sessions[3]]
    assert result.diagnostics["orders_locked"] == 2
    assert result.days[2].nav == 1e7


def test_a_large_order_fills_over_several_sessions_or_is_cut(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    thin = {(i, 1): ranged_bar("100", "100", volume=40_000) for i in range(6)}
    data = market(nse, {1: ["100"] * 6}, bars=thin)
    result, _ = run(nse, rules, cost_model, data, {0: quantities(s1=5000)})
    assert [fill.quantity for fill in result.fills] == [2000, 2000, 1000]  # 5% of 40,000 a day
    assert [fill.order_id for fill in result.fills] == [result.fills[0].order_id] * 3
    cut, _ = run(nse, rules, cost_model, data, {0: quantities(s1=5000)}, carry_remainder=False)
    assert [fill.quantity for fill in cut.fills] == [2000]
    assert cut.diagnostics["orders_cancelled_unfilled"] == 1
    replaced, _ = run(
        nse, rules, cost_model, data, {0: quantities(s1=5000), 1: quantities(s1=2500)}
    )
    assert [fill.quantity for fill in replaced.fills] == [2000, 500]  # a new decision replaces
    assert replaced.diagnostics["orders_cancelled_by_new_decision"] == 1


def test_a_session_without_a_bar_fills_nothing_and_keeps_the_last_mark(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100", "100", None, None, "120"]})
    result, _ = run(nse, rules, cost_model, data, {0: quantities(s1=1000), 1: quantities()})
    assert [(f.side, f.session) for f in result.fills] == [
        (Side.BUY, data.sessions[1]),
        (Side.SELL, data.sessions[4]),
    ]
    assert result.diagnostics["orders_no_bar"] == 2
    assert result.diagnostics["stale_position_days"] == 2
    assert result.days[3].nav == result.days[1].nav


# ------------------------------------------------------------------ corporate actions


def test_a_split_and_a_dividend_on_a_holding(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["1000", "1000", "200", "200", "197", "197", "197"]})
    days = data.sessions
    actions = [
        event(1, CaType.SPLIT, days[2], r="0.2", m="5"),
        event(1, CaType.DIVIDEND, days[4], r="0.985", cash="3.00"),
    ]
    result, strategy = run(
        nse,
        rules,
        cost_model,
        data,
        {0: quantities(s1=1000)},
        events=actions,
        dividend_payment_lag=2,
    )
    assert strategy.seen[2].positions == {1: 5000}
    assert result.days[2].nav == pytest.approx(result.days[1].nav)  # a split is not a loss
    assert [(a.ca_type, a.quantity_after, a.cash) for a in result.actions] == [
        (CaType.SPLIT, 5000, D(0)),
        (CaType.DIVIDEND, 5000, D("15000.00")),
    ]
    assert result.days[4].nav == pytest.approx(result.days[3].nav)  # 3 down, 3 receivable
    assert [day.unsettled for day in result.days[3:]] == [0, D("15000.00"), D("15000.00"), 0]
    assert result.days[6].free == result.days[5].free + D("15000.00")
    assert result.diagnostics["corporate_actions"] == 2


def test_an_open_order_follows_a_split(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    locked = {(1, 1): flat_bar("1100", "1000")}
    data = market(nse, {1: ["1000", "1100", "220", "220"]}, bars=locked)
    split = [event(1, CaType.SPLIT, data.sessions[2], r="0.2", m="5")]
    result, _ = run(nse, rules, cost_model, data, {0: quantities(s1=100)}, events=split)
    assert [(f.session, f.quantity) for f in result.fills] == [(data.sessions[2], 500)]


def test_a_delisted_holding_is_paid_out_at_its_delisting_value(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Spec 08 A13 / pitfall P5: last close 80, delisting return -55%."""
    data = market(nse, {1: ["100", "100", "80", None, None], 2: ["50"] * 5})
    days = data.sessions
    ending = TerminalEvent(
        security_id=1,
        kind="PRESUMED",
        method=Method.NO_RECORD,
        exchange="NSE",
        last_trade_date=days[2],
        last_close=D("80"),
        effective_date=days[3],
        delist_return=D("-0.55"),
        floor_return=D("-1"),
        cash_per_share=D("36"),
    )
    result, strategy = run(
        nse, rules, cost_model, data, {0: quantities(s1=1000)}, terminal={1: ending}
    )
    assert strategy.seen[3].positions == {}
    assert result.days[3].nav == pytest.approx(result.days[2].nav - 1000 * (80 - 36))
    assert result.days[3].free == result.days[2].free + D("36000.00")
    assert result.diagnostics["delistings"] == 1
    assert result.diagnostics["stale_position_days"] == 0


# ------------------------------------------------------------------ identity and refusals


def test_the_same_run_gives_the_same_hashes(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Spec 08 A1."""
    data = market(nse, {1: ["100", "101", "103", "102"], 2: ["50", "50", "49", "51"]})
    script = {0: TargetPortfolio(weights={1: 0.5, 2: 0.4}), 1: TargetPortfolio(weights={2: 0.9})}
    first, _ = run(nse, rules, cost_model, data, script)
    second, _ = run(nse, rules, cost_model, data, script)
    assert first.result_hash == second.result_hash
    assert [d.state_hash for d in first.days] == [d.state_hash for d in second.days]
    assert len({d.state_hash for d in first.days}) == 4
    other, _ = run(nse, rules, cost_model, data, script, exec_style="CLOSE_NEXT")
    doubled, _ = run(nse, rules, cost_model, data, script, cost_multiplier=2.0)
    assert len({first.result_hash, other.result_hash, doubled.result_hash}) == 3
    assert float(doubled.days[1].costs) == pytest.approx(2 * float(first.days[1].costs), rel=5e-3)


class Tuned(Scripted):
    """A scripted strategy that says what its parameters are."""

    def __init__(self, data: MarketData, script: dict[int, TargetPortfolio], lookback: int) -> None:
        super().__init__(data, script)
        self.params = {"lookback": lookback}


class Broken:
    def on_decision(self, ctx: Context) -> TargetPortfolio | None:
        raise RuntimeError("no data today")


def test_every_run_is_a_trial_on_record(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    trial_registry: InMemoryRegistry,
) -> None:
    """Spec 08 D5. A strategy with ``params`` is one trial per configuration; one
    without is a new trial on every run, so nothing unknown is counted as a repeat."""
    data = market(nse, {1: ["100", "101", "103", "102"], 2: ["50", "50", "49", "51"]})
    script = {0: TargetPortfolio(weights={1: 0.5, 2: 0.4})}
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model)
    config = EventConfig(hypothesis_id=H, initial_cash=CASH, data_snapshot_id="snap-3")
    first = engine.run(Tuned(data, script, 5), config, universe_id="two_stocks")
    engine.run(Tuned(data, script, 5), config)
    engine.run(Tuned(data, script, 10), config)
    assert trial_registry.n_raw(H) == 2
    engine.run(Scripted(data, script), config)
    engine.run(Scripted(data, script), config)
    assert trial_registry.n_raw(H) == 4
    with pytest.raises(RuntimeError, match="no data today"):
        engine.run(Broken(), config)
    runs = trial_registry.trials(H)
    assert [run.status for run in runs] == ["finished"] * 5 + ["failed"]
    assert runs[5].error == "RuntimeError: no data today"
    record = runs[0]
    assert (record.trial_id, record.engine, record.result_hash) == (
        first.trial_id,
        "event",
        first.result_hash,
    )
    assert (record.universe_id, record.data_snapshot_id) == ("two_stocks", "snap-3")
    assert record.date_range == (data.sessions[0], data.sessions[-1])
    assert record.cfg["strategy"] == "Tuned"
    assert record.cfg["strategy_params"] == {"lookback": 5}
    assert runs[3].cfg["strategy_params"] is None
    assert record.returns_net == pytest.approx(first.returns(CASH))
    assert record.metrics["observations"] == 4.0
    empty = EventEngine(MarketData((), {}, {}), calendar=nse, rules=rules, cost_model=cost_model)
    with pytest.raises(BacktestError, match="no session"):
        empty.run(Scripted(data, {}), config)


def test_what_the_engine_must_not_do_is_refused(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100"] * 3})
    with pytest.raises(BacktestError, match="needs a hypothesis_id"):
        EventConfig(hypothesis_id="", initial_cash=CASH)
    with pytest.raises(BacktestError, match="never fills on the decision session"):
        EventConfig(hypothesis_id=H, initial_cash=CASH, delay_days=0)
    with pytest.raises(ValueError, match="cannot be filled by this engine"):
        EventConfig(hypothesis_id=H, initial_cash=CASH, exec_style="CLOSE_SAME_DIAGNOSTIC")
    with pytest.raises(ValueError, match="dividend_payment_lag"):
        EventConfig(hypothesis_id=H, initial_cash=CASH, dividend_payment_lag=-1)
    with pytest.raises(BacktestError, match="cannot be short overnight"):
        TargetPortfolio(weights={1: -0.1})
    with pytest.raises(BacktestError, match="cannot be short overnight"):
        TargetPortfolio(quantities={1: -5})
    with pytest.raises(ValueError, match="either weights or quantities"):
        TargetPortfolio()
    with pytest.raises(BacktestError, match="no price to size it"):
        run(nse, rules, cost_model, data, {0: TargetPortfolio(weights={9: 0.5})})
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model)
    with pytest.raises(ValueError, match="not sessions of the data"):
        engine.run(
            Scripted(data, {}),
            EventConfig(hypothesis_id=H, initial_cash=CASH),
            decide_on=[dt.date(2026, 4, 4)],
        )
    with pytest.raises(ValueError, match="strictly ascending"):
        MarketData([data.sessions[1], data.sessions[0]], {}, {})


def test_delay_and_decision_schedule(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100"] * 6})
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model)
    strategy = Scripted(data, {0: quantities(s1=100), 2: quantities(s1=300)})
    result = engine.run(
        strategy,
        EventConfig(hypothesis_id=H, initial_cash=CASH, delay_days=2),
        decide_on=[data.sessions[0], data.sessions[2]],
    )
    assert [ctx.session for ctx in strategy.seen] == [data.sessions[0], data.sessions[2]]
    assert [(f.session, f.quantity) for f in result.fills] == [
        (data.sessions[2], 100),
        (data.sessions[4], 200),
    ]


# ------------------------------------------------------------------ parity (A5, P26)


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
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel, *, dividend: bool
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
        events=actions,
        portal=portal,
    )
    return engine, prices, sessions


def test_event_and_vectorised_engines_agree_on_a_monthly_equal_weight_book(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Spec 08 A5 with locks and lots off and costs at zero: unadjusted prices plus
    corporate-action events against total-return adjusted prices. Daily returns must
    correlate at 0.999 or better and differ by at most 10 bps a year. The engines size
    differently (whole shares at the decision close against weights at the execution
    close), which is where the small gap comes from."""
    engine, prices, sessions = parity_world(nse, rules, cost_model, dividend=True)
    decide_on = sessions[40:-1:21]
    strategy = EqualWeight()
    event_run = engine.run(strategy, BIG, decide_on=decide_on)
    values = np.zeros((len(decide_on), len(IDS)))
    for k, (_, members) in enumerate(strategy.decisions):
        values[k, [IDS.index(m) for m in members]] = 0.98 / len(members)
    vector_run = vector_backtest(
        Weights(tuple(decide_on), tuple(IDS), values),
        prices,
        hypothesis_id=H,
        exec_px="close",
        costs=VectorCosts(cost_model, capital_inr=1e9, multiplier=0.0),
    )
    ours = event_run.returns(BIG.initial_cash)
    theirs = vector_run.returns_net
    assert len({tuple(m) for _, m in strategy.decisions}) == 3  # the membership changed twice
    assert event_run.diagnostics["corporate_actions"] >= 3
    assert event_run.diagnostics["stale_position_days"] == 0
    assert np.corrcoef(ours, theirs)[0, 1] >= 0.999
    years = len(sessions) / 252
    annual_gap = abs(np.prod(1 + ours) ** (1 / years) - np.prod(1 + theirs) ** (1 / years))
    assert annual_gap <= 0.0010
    assert np.abs(ours - theirs).max() < 5e-4
    assert all(fill.session > min(decide_on) for fill in event_run.fills)


@pytest.mark.parametrize(("dividend", "tolerance"), [(False, 1e-9), (True, 2e-4)])
def test_buy_and_hold_parity_through_corporate_actions(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    dividend: bool,
    tolerance: float,
) -> None:
    """Pitfall P26. One decision, then nothing. The vectorised run gets the weights the
    event engine's whole shares came to, so the two books are the same and only the
    treatment of corporate actions can differ.

    Through the split and the bonus the daily returns are equal. A dividend is cash in
    the event engine and stays cash, while adjusted prices reinvest it on the ex-date:
    after it the books differ by that cash (0.3% of NAV here), which is up to 1.5 bp on
    a day the stock moves 5%. That gap is the difference between the two conventions,
    not an error, so the 1 bp limit of the spec holds only without dividends.
    """
    engine, prices, sessions = parity_world(nse, rules, cost_model, dividend=dividend)
    start = sessions[40:41]
    held = engine.run(EqualWeight(), BIG, decide_on=start)
    same = np.zeros((1, len(IDS)))
    for fill in held.fills:
        same[0, IDS.index(fill.security_id)] = float(fill.value / BIG.initial_cash)
    vector_held = vector_backtest(
        Weights(tuple(start), tuple(IDS), same),
        prices,
        hypothesis_id=H,
        exec_px="close",
        costs=VectorCosts(cost_model, capital_inr=1e9, multiplier=0.0),
    )
    gap = np.abs(held.returns(BIG.initial_cash) - vector_held.returns_net)
    assert gap.max() < tolerance
    assert held.diagnostics["corporate_actions"] == (2 if dividend else 1)
    assert len(held.fills) == 5
    before_payout = [i for i, day in enumerate(sessions) if day < PAYOUT]
    assert gap[before_payout].max() < 1e-9


def test_the_strategy_sees_only_what_was_known_at_its_decision(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    rows = eq_rows(nse)
    portal = make_portal(nse, rows, members=memberships())
    sessions = sorted({r["trade_date"] for r in rows})[:60]
    data = market(nse, {1: ["100"] * 60}, (sessions[0], sessions[-1]))

    class Looks:
        def __init__(self) -> None:
            self.latest: list[tuple[dt.date, dt.date]] = []

        def on_decision(self, ctx: Context) -> TargetPortfolio | None:
            assert ctx.view is not None
            bars = ctx.view.bars([1], ["close"], 5, "none")
            self.latest.append((ctx.session, max(bars.column("trade_date").to_pylist())))
            return None

    looks = Looks()
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model, portal=portal)
    engine.run(looks, EventConfig(hypothesis_id=H, initial_cash=CASH), decide_on=sessions[10:20])
    assert len(looks.latest) == 10
    assert all(seen <= decided for decided, seen in looks.latest)
