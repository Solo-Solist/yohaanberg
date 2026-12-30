"""Event engine for cash equities (P2-05): spec 08 s9 tests A1, A2, A5, A12, A13, A14
and pitfalls P3, P5, P11, P12, P26."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules, Segment, Side
from bt.costs.model import CostModel
from bt.data.adjust.delisting import Method, TerminalEvent
from bt.data.corpactions.subject import CaType
from bt.eval.event.engine import (
    Book,
    Context,
    DayRecord,
    EventConfig,
    EventEngine,
    MarketData,
    TargetPortfolio,
)
from bt.eval.event.ledger import CashFlow, Ledger
from bt.eval.prices import PriceSet
from bt.eval.registry import InMemoryRegistry
from bt.eval.vector import BacktestError, VectorCosts, Weights, vector_backtest
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.eval.event.engine_fixtures import (
    APRIL,
    BIG,
    CASH,
    IDS,
    PAYOUT,
    D,
    EqualWeight,
    H,
    Scripted,
    flat_bar,
    market,
    parity_world,
    quantities,
    ranged_bar,
    run,
)
from tests.unit.portal.portal_fixtures import at, eq_rows, make_portal, memberships


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def cost_model(rules: MarketRules) -> CostModel:
    return CostModel.from_config(CONFIG_DIR, rules)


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


@pytest.mark.pitfall("P12")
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


@pytest.mark.pitfall("P11")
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


@pytest.mark.pitfall("P27")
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


@pytest.mark.pitfall("P10")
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


@pytest.mark.pitfall("P5")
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


@pytest.mark.pitfall("P3", catches=True)
@pytest.mark.pitfall("P18", catches=True)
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
    with pytest.raises(ValueError, match="needs a limit price"):
        EventConfig(hypothesis_id=H, initial_cash=CASH, exec_style="LIMIT")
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


@pytest.mark.pitfall("P26")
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
@pytest.mark.pitfall("P26")
@pytest.mark.pitfall("P9")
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


def test_an_average_price_that_is_missing_is_what_was_paid_for_the_shares(
    nse: TradingCalendar,
) -> None:
    days, ids = nse.sessions_in_range(*APRIL)[:1], (1, 2, 3, 4)
    raw = pa.table(
        {
            "trade_date": [days[0]] * 4,
            "security_id": ids,
            **dict.fromkeys(("open", "high", "low", "close", "prev_close"), [D("101.50")] * 4),
            "volume": [9900, 9900, 0, 9900],
            "vwap": [D("101.10"), None, None, None],
            "turnover_inr": [D("1000000"), D("1000000"), D("1000"), None],
        }
    )
    one = np.ones((1, 4))
    prices = PriceSet(
        days, ids, one, one > 0, one > 0, adv_inr=one, sigma=one, half_spread=one, y=one[0]
    )
    bars = MarketData.from_tables(raw, prices).bars(days[0])
    assert [bars[i].vwap for i in ids] == [D("101.10"), D("101.01"), None, None]


def test_a_replay_takes_every_decision_on_record(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """A run leaves out a decision that could only fill after its last session. A replay
    takes it: it replaced the open orders when it was made."""
    data = market(nse, {1: ["100"] * 4, 2: ["50"] * 4})
    first, last = quantities(s2=10, s1=20), quantities(s1=5)
    _, strategy = run(nse, rules, cost_model, data, {0: first, 2: last}, delay_days=2)
    assert [ctx.session for ctx in strategy.seen] == list(data.sessions[:2])

    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model)
    seen: list[tuple[TargetPortfolio | None, list[tuple[str, int, dt.date]]]] = []

    def watch(day: DayRecord, book: Book, target: TargetPortfolio | None) -> None:
        seen.append((target, [(o.order_id, o.quantity, o.eligible_from) for o in book.orders]))

    config = EventConfig(hypothesis_id=H, initial_cash=CASH, delay_days=2)
    engine.replay({data.sessions[0]: first, data.sessions[2]: last}, config, watch)
    fifth = nse.shift(data.sessions[3], 1)
    bought = [("20260401-00001", 20, data.sessions[2]), ("20260401-00002", 10, data.sessions[2])]
    sold = [("20260406-00001", 15, fifth), ("20260406-00002", 10, fifth)]
    assert seen == [(first, bought), (None, bought), (last, sold), (None, sold)]


def test_a_decision_sees_the_book_and_the_closes(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100", "101"], 2: ["50", None]})
    engine = EventEngine(data, calendar=nse, rules=rules, cost_model=cost_model)
    ledger = Ledger(CASH)
    ledger.positions = {2: 10, 1: 20}
    ledger.receivables = [CashFlow(data.sessions[1], D("7"), "SALE", 1)]
    config = EventConfig(hypothesis_id=H, initial_cash=CASH)
    seen = engine.context(Book(ledger), data.sessions[1], 123.5, config)
    assert (seen.session, seen.nav, seen.buying_power) == (data.sessions[1], 123.5, CASH + 7)
    assert seen.decision_ts == at(data.sessions[1])
    assert list(seen.positions.items()) == [(1, 20), (2, 10)]  # always in the same order
    assert seen.closes == {1: D("101")}


@pytest.mark.pitfall("P1")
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
