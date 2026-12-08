"""The audits of a finished run (``bt.eval.pitfalls``): a clean run passes, and each
pitfall, put back on purpose, is found. Pitfalls P3, P5, P10, P11, P12, P16, P23, P27."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules
from bt.common.rules.registry import Ruling
from bt.costs.model import CostBreakdown, CostModel
from bt.data.adjust.delisting import Method, TerminalEvent
from bt.eval.event.engine import EventConfig, EventEngine, EventResult, MarketData
from bt.eval.event.fills import FillModel
from bt.eval.pitfalls import (
    PitfallError,
    audit_event_run,
    audit_sessions,
    audit_vector_run,
    execution_lag_sensitivity,
    stale_days,
)
from bt.eval.prices import PriceSet
from bt.eval.vector import BacktestError, VectorCosts, Weights, vector_backtest
from tests.unit.eval.event.engine_fixtures import (
    CASH,
    LIQUID,
    EqualWeight,
    Scripted,
    flat_bar,
    market,
    parity_world,
    quantities,
    ranged_bar,
    run,
)

D = Decimal
H = "H-TEST-0001"
ROTATION = {0: quantities(s1=1000), 3: quantities(s2=2000)}


def rotation(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel, **options: object
) -> tuple[EventResult, MarketData]:
    """Buy 1,000 of security 1 on the second session; on the fifth sell it and buy 2,000
    of security 2. Volume is 1 crore shares a session."""
    data = market(nse, {1: ["100"] * 8, 2: ["50"] * 8})
    result, _ = run(nse, rules, cost_model, data, ROTATION, **options)
    return result, data


# ------------------------------------------------------------------ the clean run


@pytest.mark.pitfall("P3")
@pytest.mark.pitfall("P10")
@pytest.mark.pitfall("P11")
@pytest.mark.pitfall("P12")
@pytest.mark.pitfall("P16")
@pytest.mark.pitfall("P23")
@pytest.mark.pitfall("P27")
def test_a_clean_run_passes_every_audit(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    audit = audit_event_run(result, data, nse, rules=rules)
    assert audit.violations == ()
    assert audit.passed
    audit.raise_if_failed()
    assert [(f.session, f.decided_on) for f in result.fills] == [
        (data.sessions[1], data.sessions[0]),
        (data.sessions[4], data.sessions[3]),
        (data.sessions[4], data.sessions[3]),
    ]
    assert audit.notes["fills"] == 3
    assert audit.notes["participation"]["max"] == pytest.approx(2000 / 10_000_000)
    assert audit.notes["delistings"] == 0
    # The closes never move: from the third session on every bar counts as a stale price.
    assert audit.notes["fills_on_stale_price_days"] == 2
    assert audit.notes["stale_position_days"] == 0


@pytest.mark.pitfall("P3")
@pytest.mark.pitfall("P5")
@pytest.mark.pitfall("P10")
@pytest.mark.pitfall("P11")
@pytest.mark.pitfall("P12")
@pytest.mark.pitfall("P16")
@pytest.mark.pitfall("P23")
@pytest.mark.pitfall("P27")
def test_a_year_and_a_half_of_monthly_rebalancing_passes_every_audit(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Eight securities, 370 sessions, a split, a bonus, a dividend and two index
    changes, with costs on and the 5% participation cap."""
    engine, _, sessions = parity_world(nse, rules, cost_model, dividend=True)
    config = EventConfig(hypothesis_id=H, initial_cash=D("10000000"), exec_style="CLOSE_NEXT")
    result = engine.run(EqualWeight(), config, decide_on=sessions[40:-1:21])
    assert len(result.fills) > 50
    assert result.diagnostics["corporate_actions"] >= 3
    audit = audit_event_run(result, engine._market, nse, rules=rules)
    assert audit.violations == ()
    assert 0 < audit.notes["participation"]["max"] <= 0.05
    assert audit.notes["stale_position_days"] == 0


# ------------------------------------------------------------------ P3


@pytest.mark.pitfall("P3", catches=True)
def test_p3_a_fill_on_its_decision_session_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    first = result.fills[0]
    same_bar = replace(result, fills=[replace(first, session=first.decided_on), *result.fills[1:]])
    audit = audit_event_run(same_bar, data, nse)
    (found,) = audit.of("P3")
    assert found.subject == f"fill {first.order_id} on {first.decided_on}"
    assert "on or before its decision" in found.detail
    with pytest.raises(PitfallError, match=r"pitfall violations \(P3"):
        audit.raise_if_failed()


def panel(days: tuple[dt.date, ...], close: list[float], open_: list[float]) -> PriceSet:
    shape = (len(days), 1)
    closes = np.array(close, dtype=np.float64).reshape(shape)
    return PriceSet(
        sessions=days,
        ids=(1,),
        close=closes,
        can_buy=np.ones(shape, dtype=bool),
        can_sell=np.ones(shape, dtype=bool),
        open=np.array(open_, dtype=np.float64).reshape(shape),
        adv_inr=np.full(shape, 5e8),
        sigma=np.full(shape, 0.02),
        half_spread=np.full(shape, 0.001),
        y=np.ones(1),
    )


@pytest.mark.pitfall("P3", catches=True)
@pytest.mark.pitfall("P16", catches=True)
def test_p3_p16_the_vectorised_run_is_audited_too(
    nse: TradingCalendar, cost_model: CostModel
) -> None:
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))[:4]
    prices = panel(days, [100.0, 110.0, 121.0, 121.0], [100.0, 105.0, 110.0, 121.0])
    decisions = Weights((days[0], days[2]), (1,), np.array([[0.5], [0.0]]))
    costs = VectorCosts(cost_model, capital_inr=1e7)
    clean = vector_backtest(decisions, prices, hypothesis_id=H, exec_px="open", costs=costs)
    assert audit_vector_run(clean, nse).violations == ()

    free = vector_backtest(decisions, prices, hypothesis_id=H, exec_px="open")
    assert [v.pitfall for v in audit_vector_run(free, nse).violations] == ["P16"]
    nothing = np.zeros(len(days))
    unpaid = replace(clean, cost_explicit=nothing, cost_implicit=nothing)
    assert [(v.pitfall, v.subject) for v in audit_vector_run(unpaid, nse).violations] == [
        ("P16", f"day {days[1]}"),
        ("P16", f"day {days[3]}"),
    ]

    same_bar = vector_backtest(
        decisions,
        prices,
        hypothesis_id=H,
        exec_px="close",
        delay_days=0,
        costs=costs,
        diagnostic=True,
    )
    assert [v.pitfall for v in audit_vector_run(same_bar, nse).violations] == ["P3"]


@pytest.mark.pitfall("P3", catches=True)
def test_p3_execution_lag_sensitivity_shows_what_same_bar_execution_is_worth(
    nse: TradingCalendar, cost_model: CostModel
) -> None:
    """The price gaps up 10% at every open and falls back by the close of the next
    session. Deciding at a close and trading at that same close catches each gap; one
    session later the gap is gone. The report puts the two side by side."""
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 30))[:9]
    close = [100.0, 110.0, 100.0, 110.0, 100.0, 110.0, 100.0, 110.0, 100.0]
    prices = panel(days, close, close)
    # In at the low closes (even sessions), out at the high ones.
    in_out = np.array([[0.9 if i % 2 == 0 else 0.0] for i in range(8)])
    decisions = Weights(days[:8], (1,), in_out)
    costs = VectorCosts(cost_model, capital_inr=1e7)
    report = execution_lag_sensitivity(decisions, prices, hypothesis_id=H, costs=costs)
    assert list(report) == ["close_t", "open_t+1", "close_t+1"]  # the panel has no VWAP
    with_vwap = execution_lag_sensitivity(
        decisions, replace(prices, vwap=prices.close), hypothesis_id=H, costs=costs
    )
    assert list(with_vwap) == ["close_t", "open_t+1", "vwap_t+1", "close_t+1"]
    assert with_vwap["vwap_t+1"] < 0
    assert report["close_t"] > 0.25
    assert report["open_t+1"] < 0
    assert report["close_t+1"] < 0


# ------------------------------------------------------------------ P10


@pytest.mark.pitfall("P10", catches=True)
def test_p10_a_fill_on_a_session_without_trades_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """The run filled on the second session; in the data the audit believes, security 1
    did not trade that session."""
    result, _ = rotation(nse, rules, cost_model)
    no_trade = replace(ranged_bar("100", "100"), volume=0)
    truth = market(nse, {1: ["100"] * 8, 2: ["50"] * 8}, bars={(1, 1): no_trade})
    audit = audit_event_run(result, truth, nse)
    (found,) = audit.of("P10")
    assert found.subject == f"fill {result.fills[0].order_id} on {truth.sessions[1]}"
    assert audit.pitfalls == ("P10",)


@pytest.mark.pitfall("P10")
def test_p10_stale_days_are_listed(nse: TradingCalendar) -> None:
    quiet = replace(ranged_bar("21", "20"), volume=0)
    data = market(
        nse,
        {1: ["100", "100", "100", "100", "101", "101"], 2: ["20", "21", "20", "22", "23", "24"]},
        bars={(1, 2): quiet},
    )
    days = data.sessions
    assert stale_days(data) == {
        days[1]: frozenset({2}),  # no trade
        days[2]: frozenset({1}),  # third session at 100
        days[3]: frozenset({1}),
    }
    assert days[1] not in stale_days(market(nse, {1: ["100"] * 6}), unchanged_sessions=4)
    with pytest.raises(ValueError, match="at least 2"):
        stale_days(data, unchanged_sessions=1)


# ------------------------------------------------------------------ P11


@pytest.mark.pitfall("P11", catches=True)
def test_p11_a_purchase_against_a_locked_session_is_found(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Security 1 sits at one price, up 10%, on the second session. The engine buys
    nothing that day. With the lock rule taken out of the fill model it buys, and the
    audit finds the fill."""
    locked = {(1, 1): flat_bar("110", "100")}
    data = market(nse, {1: ["100", "110", "112", "112", "112"]}, bars=locked)
    script = {0: quantities(s1=1000)}
    result, _ = run(nse, rules, cost_model, data, script)
    assert [fill.session for fill in result.fills] == [data.sessions[2]]
    assert audit_event_run(result, data, nse, rules=rules).passed

    monkeypatch.setattr(FillModel, "_capacity_fraction", lambda self, order, bar: 1.0)
    broken, _ = run(nse, rules, cost_model, data, script)
    assert [fill.session for fill in broken.fills] == [data.sessions[1]]
    audit = audit_event_run(broken, data, nse, rules=rules)
    assert audit.pitfalls == ("P11",)
    assert "locked at one price" in audit.of("P11")[0].detail


# ------------------------------------------------------------------ P12


class SettlesEverythingT1:
    """The settlement rule with the phase-in forgotten: T+1 on every date."""

    def settlement_cycle(self, kind: str, day: dt.date, **_: object) -> Ruling[int]:
        return Ruling(1, "BROKEN-FIXTURE", "ASSUMPTION")


@pytest.mark.pitfall("P12", catches=True)
def test_p12_a_purchase_settled_a_day_early_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """A purchase on 2023-01-25, before the last batch moved to T+1, settles T+2 on
    2023-01-30 (2023-01-26 is a holiday). An engine that settles it T+1 releases the
    blocked money on 2023-01-27, one session early."""
    data = market(nse, {1: ["100"] * 7}, (dt.date(2023, 1, 23), dt.date(2023, 2, 10)))
    days = data.sessions
    assert days[2:5] == (dt.date(2023, 1, 25), dt.date(2023, 1, 27), dt.date(2023, 1, 30))
    script = {1: quantities(s1=1000)}
    result, _ = run(nse, rules, cost_model, data, script)
    assert result.days[3].blocked > 0 == result.days[4].blocked
    assert audit_event_run(result, data, nse, rules=rules).passed

    broken = EventEngine(
        data,
        calendar=nse,
        rules=SettlesEverythingT1(),  # type: ignore[arg-type]
        cost_model=cost_model,
    )
    wrong = broken.run(Scripted(data, script), EventConfig(hypothesis_id=H, initial_cash=CASH))
    assert wrong.fills[0].value == result.fills[0].value
    assert wrong.days[3].blocked == 0
    audit = audit_event_run(wrong, data, nse, rules=rules)
    assert audit.pitfalls == ("P12",)
    (found,) = audit.of("P12")
    assert found.subject == "day 2023-01-27"
    assert "purchases not yet settled come to" in found.detail


@pytest.mark.pitfall("P12", catches=True)
def test_p12_sale_proceeds_counted_as_settled_on_the_trade_date_are_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    sale_day = data.sessions[4]
    assert result.days[4].unsettled > 0
    at_once = replace(
        result,
        days=[
            replace(day, unsettled=D(0), free=day.free + day.unsettled)
            if day.session == sale_day
            else day
            for day in result.days
        ],
    )
    audit = audit_event_run(at_once, data, nse, rules=rules)
    assert audit.pitfalls == ("P12",)
    assert audit.of("P12")[0].subject == f"day {sale_day}"


# ------------------------------------------------------------------ P16


@pytest.mark.pitfall("P16", catches=True)
def test_p16_a_run_with_its_costs_switched_off_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    free, data = rotation(nse, rules, cost_model, cost_multiplier=0.0)
    assert all(fill.price == fill.reference_price for fill in free.fills)
    audit = audit_event_run(free, data, nse, rules=rules)
    assert audit.pitfalls == ("P16",)
    details = [v.detail for v in audit.of("P16")]
    assert sum("below the half-spread" in d for d in details) == 3  # every fill
    assert sum(d == "fills and no costs charged" for d in details) == 2  # both fill days


@pytest.mark.pitfall("P16", catches=True)
def test_p16_a_fill_without_explicit_costs_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    untaxed = replace(result, fills=[replace(result.fills[0], costs=CostBreakdown())])
    audit = audit_event_run(untaxed, data, nse)
    assert [v.detail for v in audit.of("P16")] == ["no explicit costs"]


@pytest.mark.pitfall("P16", catches=True)
def test_p16_a_fill_without_a_liquidity_estimate_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    bars = {day: data.bars(day) for day in data.sessions}
    estimates = {day: {2: LIQUID} for day in data.sessions}  # nothing for security 1
    audit = audit_event_run(result, MarketData(data.sessions, bars, estimates), nse)
    assert [v.detail for v in audit.of("P16")] == ["filled without a liquidity estimate"] * 2


# ------------------------------------------------------------------ P23


@pytest.mark.pitfall("P23", catches=True)
def test_p23_the_engine_refuses_data_on_a_closed_day(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """2024-11-20 was a trading holiday (Maharashtra assembly election)."""
    days = [dt.date(2024, 11, 19), dt.date(2024, 11, 20), dt.date(2024, 11, 21)]
    bars = {day: {1: ranged_bar("100", "100")} for day in days}
    estimates = {day: {1: LIQUID} for day in days}
    with pytest.raises(
        BacktestError, match=r"exchange was closed: \[datetime\.date\(2024, 11, 20\)"
    ):
        EventEngine(
            MarketData(days, bars, estimates), calendar=nse, rules=rules, cost_model=cost_model
        )


@pytest.mark.pitfall("P23", catches=True)
def test_p23_a_fill_or_a_panel_on_a_closed_day_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    result, data = rotation(nse, rules, cost_model)
    good_friday = dt.date(2026, 4, 3)
    assert good_friday not in data.sessions
    moved = replace(result, fills=[replace(result.fills[0], session=good_friday)])
    audit = audit_event_run(moved, data, nse, rules=rules)
    assert audit.of("P23")[0].detail == "the exchange was closed that day"
    extra_day = replace(result, days=[*result.days, replace(result.days[-1], session=good_friday)])
    assert [v.subject for v in audit_event_run(extra_day, data, nse).of("P23")] == [
        "day 2026-04-03"
    ]
    weekend = [dt.date(2026, 4, 10), dt.date(2026, 4, 11), dt.date(2026, 4, 13)]
    assert [v.subject for v in audit_sessions(weekend, nse)] == ["day 2026-04-11"]


@pytest.mark.pitfall("P23")
def test_p23_a_special_session_is_a_session_and_its_fills_are_counted(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Tuesday 2025-10-21 was the Diwali Muhurat session; Wednesday was a holiday."""
    data = market(nse, {1: ["100"] * 5}, (dt.date(2025, 10, 17), dt.date(2025, 10, 31)))
    assert data.sessions[1:4] == (
        dt.date(2025, 10, 20),
        dt.date(2025, 10, 21),
        dt.date(2025, 10, 23),
    )
    result, strategy = run(nse, rules, cost_model, data, {1: quantities(s1=100)})
    assert [fill.session for fill in result.fills] == [dt.date(2025, 10, 21)]
    assert all(
        ctx.decision_ts.utcoffset() == dt.timedelta(hours=5, minutes=30) for ctx in strategy.seen
    )
    audit = audit_event_run(result, data, nse, rules=rules)
    assert audit.passed
    assert audit.notes["fills_on_special_sessions"] == 1


# ------------------------------------------------------------------ P27


@pytest.mark.pitfall("P27", catches=True)
def test_p27_fills_above_the_participation_cap_are_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """40,000 shares trade a session. At the 5% cap an order for 5,000 takes three
    sessions; a run allowed 25% takes it in one, 12.5% of the volume."""
    thin = {(i, 1): ranged_bar("100", "100", volume=40_000) for i in range(6)}
    data = market(nse, {1: ["100"] * 6}, bars=thin)
    script = {0: quantities(s1=5000)}
    capped, _ = run(nse, rules, cost_model, data, script)
    audit = audit_event_run(capped, data, nse, rules=rules)
    assert audit.passed
    assert audit.notes["participation"] == {"p50": 0.05, "p90": 0.05, "p99": 0.05, "max": 0.05}

    greedy, _ = run(nse, rules, cost_model, data, script, max_participation=0.25)
    assert [fill.quantity for fill in greedy.fills] == [5000]
    audit = audit_event_run(greedy, data, nse, rules=rules)
    assert audit.pitfalls == ("P27",)
    assert "12.5% of the session volume; the cap is 5.0%" in audit.of("P27")[0].detail
    assert audit_event_run(greedy, data, nse, rules=rules, max_participation=0.25).passed


@pytest.mark.pitfall("P27", catches=True)
def test_p27_a_vectorised_run_with_oversized_trades_is_found(
    nse: TradingCalendar, cost_model: CostModel
) -> None:
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))[:4]
    prices = panel(days, [100.0] * 4, [100.0] * 4)
    decisions = Weights((days[0],), (1,), np.array([[0.9]]))
    small = VectorCosts(cost_model, capital_inr=1e7)  # Rs 90 lakh of Rs 50 crore a day
    large = VectorCosts(cost_model, capital_inr=1e8)  # Rs 9 crore: 18% of a day
    fits = vector_backtest(decisions, prices, hypothesis_id=H, exec_px="open", costs=small)
    assert audit_vector_run(fits, nse).passed
    heavy = vector_backtest(decisions, prices, hypothesis_id=H, exec_px="open", costs=large)
    audit = audit_vector_run(heavy, nse)
    assert audit.pitfalls == ("P27",)
    assert audit.notes["max_participation"] == pytest.approx(0.18)


# ------------------------------------------------------------------ P5


def ending(days: tuple[dt.date, ...], delist_return: str = "-0.55") -> TerminalEvent:
    return TerminalEvent(
        security_id=1,
        kind="PRESUMED",
        method=Method.NO_RECORD,
        exchange="NSE",
        last_trade_date=days[2],
        last_close=D("80"),
        effective_date=days[3],
        delist_return=D(delist_return),
        floor_return=D("-1"),
        cash_per_share=D("36"),
    )


@pytest.mark.pitfall("P5", catches=True)
def test_p5_a_holding_that_outlives_its_security_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """Security 1 trades for the last time on the third session at 80. With its terminal
    value (-55%) the 1,000 shares become Rs 36,000. Without it the book carries them at
    80 to the end of the run: the delisting return is dropped."""
    data = market(nse, {1: ["100", "100", "80", None, None], 2: ["50"] * 5})
    table = {1: ending(data.sessions)}
    script = {0: quantities(s1=1000)}
    paid, _ = run(nse, rules, cost_model, data, script, terminal=table)
    audit = audit_event_run(paid, data, nse, rules=rules, terminal=table, presumed_after_days=1)
    assert audit.passed
    assert (audit.notes["delistings"], audit.notes["delisting_pnl"]) == (1, "-44000.00")
    assert paid.diagnostics["delisting_pnl"] == "-44000.00"
    (payout,) = paid.payouts
    assert (payout.quantity, payout.value_per_share, payout.cash) == (1000, D("36.00"), D("36000"))

    dropped, _ = run(nse, rules, cost_model, data, script)
    assert dropped.days[-1].stale == (1,)
    assert dropped.days[-1].nav > paid.days[-1].nav + 40_000
    audit = audit_event_run(dropped, data, nse, rules=rules, presumed_after_days=1)
    assert audit.pitfalls == ("P5",)
    assert "with no terminal value" in audit.of("P5")[0].detail
    # Inside the presumption window a missing bar is a gap in trading, not yet a delisting.
    patient = audit_event_run(dropped, data, nse, rules=rules)
    assert patient.passed
    assert patient.notes["stale_at_end"] == [1]


@pytest.mark.pitfall("P5", catches=True)
def test_p5_a_payout_that_is_not_the_value_on_record_is_found(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    data = market(nse, {1: ["100", "100", "80", None, None], 2: ["50"] * 5})
    used = {1: ending(data.sessions, "-0.30")}  # the run assumed a mild loss
    result, _ = run(nse, rules, cost_model, data, {0: quantities(s1=1000)}, terminal=used)
    on_record = {1: ending(data.sessions)}
    audit = audit_event_run(result, data, nse, terminal=on_record)
    assert audit.pitfalls == ("P5",)
    assert audit.of("P5")[0].detail == "paid 56.00 a share; the delisting value is 36.00"
    unknown = audit_event_run(result, data, nse, terminal={})
    assert unknown.of("P5")[0].detail == "paid out with no terminal value on record"
