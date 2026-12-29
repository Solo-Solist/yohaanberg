"""Pitfalls that are not about one run's fills: survivorship (P4), the charges regime
(P17), short sales (P18), rebalance timing (P19), outliers (P24), price adjustment
(P26), and the tripwires of pitfalls that wait for data (P7, P8)."""

from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.errors import DataNotAvailable
from bt.common.rules import MarketRules, Segment, Side
from bt.costs.model import CostModel
from bt.eval.pitfalls import (
    audit_rebalance_offsets,
    offset_schedules,
    outlier_sensitivity,
    survivorship_audit,
)
from bt.eval.prices import PriceSet
from bt.eval.vector import BacktestError, VectorCosts, Weights, vector_backtest
from tests.conftest import CONFIG_DIR
from tests.unit.eval.event.engine_fixtures import BIG, IDS, SPLIT, EqualWeight, parity_world
from tests.unit.portal.portal_fixtures import INDEX, at, eq_rows, make_portal

D = Decimal
H = "H-TEST-0001"

# ------------------------------------------------------------------ P4

# In the portal fixture security 4 leaves the index on 2023-10-03 and security 5 on
# 2024-03-28. Here both are delisted some time after they left.
DELISTED = {4: dt.date(2023, 12, 15), 5: dt.date(2024, 6, 3)}
DECISIONS = [dt.date(2023, 3, 1), dt.date(2023, 11, 1), dt.date(2024, 5, 2)]


@pytest.mark.pitfall("P4", catches=True)
def test_p4_universes_built_from_the_survivors_are_found(nse: TradingCalendar) -> None:
    portal = make_portal(nse, eq_rows(nse))
    as_known = {day: portal.at(at(day)).universe(INDEX) for day in DECISIONS}
    # A stock that was delisted later is in the universe before its delisting.
    assert 4 in as_known[DECISIONS[0]]
    assert 4 not in as_known[DECISIONS[1]]
    audit = survivorship_audit(as_known, DELISTED)
    assert audit.passed
    assert audit.later_delisted == {2023: 2, 2024: 0}  # 4 and 5 in 2023; both gone by May 2024
    assert audit.exchange_delistings == 2

    survivors = as_known[DECISIONS[-1]]  # today's members, used for every date
    assert not set(survivors) & set(DELISTED)
    biased = survivorship_audit(dict.fromkeys(DECISIONS, survivors), DELISTED)
    assert biased.later_delisted == {2023: 0, 2024: 0}
    (found,) = biased.violations
    assert found.pitfall == "P4"
    assert "delisted 2 securities after 2023-03-01 and no universe ever held one" in found.detail


@pytest.mark.pitfall("P4")
def test_p4_nothing_to_find_where_the_exchange_delisted_nothing() -> None:
    universes = {dt.date(2024, 1, 1): [1, 2], dt.date(2025, 1, 1): [1, 2]}
    assert survivorship_audit(universes, {}).passed
    # Delistings before the first universe say nothing about it.
    assert survivorship_audit(universes, {9: dt.date(2020, 5, 5)}).passed
    with pytest.raises(ValueError, match="no universe"):
        survivorship_audit({}, {})


# ------------------------------------------------------------------ P17

FUTURES_SALE_STT = {
    dt.date(2024, 9, 30): D("125"),  # 0.0125% of Rs 10,00,000
    dt.date(2024, 10, 1): D("200"),  # 0.02%
    dt.date(2026, 3, 31): D("200"),
    dt.date(2026, 4, 1): D("500"),  # 0.05%
}


def futures_sale_stt(model: CostModel) -> dict[dt.date, Decimal]:
    return {
        day: model.explicit(day, "NSE", Segment.FUT, Side.SELL, D(1_000_000)).stt
        for day in FUTURES_SALE_STT
    }


class RatesOf:
    """The rules registry with one day's charges used for every date: a cost model
    with hard-coded rates."""

    def __init__(self, rules: MarketRules, day: dt.date) -> None:
        self._rules, self._day = rules, day

    def charges_schedule(self, day: dt.date) -> Any:
        return self._rules.charges_schedule(self._day)


@pytest.mark.pitfall("P17", catches=True)
def test_p17_a_cost_model_with_one_regime_for_all_dates_is_found(rules: MarketRules) -> None:
    assert futures_sale_stt(CostModel.from_config(CONFIG_DIR, rules)) == FUTURES_SALE_STT
    for frozen_on in (dt.date(2024, 9, 30), dt.date(2026, 12, 1)):
        fixed = CostModel.from_config(CONFIG_DIR, RatesOf(rules, frozen_on))  # type: ignore[arg-type]
        charged = futures_sale_stt(fixed)
        assert len(set(charged.values())) == 1
        assert charged != FUTURES_SALE_STT


# ------------------------------------------------------------------ P18


def one_stock(days: tuple[dt.date, ...]) -> PriceSet:
    shape = (len(days), 1)
    return PriceSet(
        sessions=days,
        ids=(1,),
        close=np.full(shape, 100.0),
        can_buy=np.ones(shape, dtype=bool),
        can_sell=np.ones(shape, dtype=bool),
        adv_inr=np.full(shape, 5e9),
        sigma=np.full(shape, 0.02),
        half_spread=np.full(shape, 0.001),
        y=np.ones(1),
    )


@pytest.mark.pitfall("P18", catches=True)
def test_p18_a_short_share_position_is_refused_unless_a_short_segment_is_named(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))[:4]
    assert rules.short_allowed_overnight(days[0]).value is False
    short = Weights((days[0],), (1,), np.array([[-0.5]]))
    with pytest.raises(BacktestError, match="negative weights need a short_segment"):
        vector_backtest(
            short,
            one_stock(days),
            hypothesis_id=H,
            exec_px="close",
            costs=VectorCosts(cost_model, capital_inr=1e7),
        )
    as_futures = VectorCosts(cost_model, capital_inr=1e7, short_segment=Segment.FUT)
    run = vector_backtest(
        short, one_stock(days), hypothesis_id=H, exec_px="close", costs=as_futures
    )
    assert run.weights[1, 0] < 0


# ------------------------------------------------------------------ P19


@pytest.mark.pitfall("P19")
def test_p19_every_offset_of_the_cycle_gets_its_schedule(nse: TradingCalendar) -> None:
    days = nse.sessions_in_range(dt.date(2026, 4, 1), dt.date(2026, 4, 30))[:10]
    schedules = offset_schedules(days, 4)
    assert list(schedules) == [0, 1, 2, 3]
    assert schedules[0] == (days[0], days[4], days[8])
    assert schedules[3] == (days[3], days[7])
    assert sorted(day for dates in schedules.values() for day in dates) == list(days)
    with pytest.raises(ValueError, match="at least 1"):
        offset_schedules(days, 0)


@pytest.mark.pitfall("P19", catches=True)
def test_p19_a_strategy_that_works_on_one_rebalance_day_only_is_found() -> None:
    rng = np.random.default_rng(19)
    noise = rng.normal(0.0, 0.01, size=(5, 500))
    robust = {offset: noise[offset] + 0.0010 for offset in range(5)}
    audit = audit_rebalance_offsets(robust)
    assert audit.passed
    assert all(ratio > 0.5 for ratio in audit.sharpe.values())

    lucky = dict(robust)
    lucky[3] = noise[3] - 0.0010  # the same signal, rebalanced three days later, loses
    audit = audit_rebalance_offsets(lucky)
    (found,) = audit.violations
    assert (found.pitfall, found.subject) == ("P19", "offset 3")
    assert audit.sharpe[3] < 0

    excused = audit_rebalance_offsets(lucky, exceptions={3: "Expiry-week offset; see note 7."})
    assert excused.passed
    assert excused.excepted == {3: "Expiry-week offset; see note 7."}
    # An empty reason is not a written exception, and an offset that never traded fails.
    assert not audit_rebalance_offsets(lucky, exceptions={3: "  "}).passed
    idle = audit_rebalance_offsets({0: robust[0], 1: np.zeros(500)})
    assert math.isnan(idle.sharpe[1])
    assert [v.subject for v in idle.violations] == ["offset 1"]
    with pytest.raises(ValueError, match="no offsets"):
        audit_rebalance_offsets({})
    with pytest.raises(ValueError, match="finite series"):
        audit_rebalance_offsets({0: [0.01, math.nan]})


# ------------------------------------------------------------------ P24


@pytest.mark.pitfall("P24", catches=True)
def test_p24_a_result_made_by_a_handful_of_days_is_reported() -> None:
    """200 days. Steady: +0.1% on odd days and -0.05% on even ones. Spiky: 197 days of
    -0.01% and three days of +5%. Removing 1% of the days from each side (two days)
    leaves the first positive and turns the second into a loss."""
    steady = np.where(np.arange(200) % 2 == 1, 0.001, -0.0005)
    report = outlier_sensitivity(steady)
    assert (report.observations, report.removed_each_side) == (200, 2)
    assert report.mean_all == pytest.approx(0.00025)
    assert report.mean_trimmed == pytest.approx(0.00025)
    assert not report.depends_on_extremes
    assert report.top_share_of_gain == pytest.approx(2 * 0.001 / 0.05)

    spiky = np.full(200, -0.0001)
    spiky[[20, 90, 160]] = 0.05
    report = outlier_sensitivity(spiky)
    assert report.mean_all == pytest.approx((3 * 0.05 - 197 * 0.0001) / 200)
    assert report.mean_trimmed == pytest.approx((0.05 - 195 * 0.0001) / 196)
    assert not report.depends_on_extremes  # one spike survives the cut of two a side
    report = outlier_sensitivity(spiky, share=0.02)  # four days a side: all three go
    assert report.mean_trimmed == pytest.approx(-0.0001)
    assert report.depends_on_extremes
    assert report.sharpe_all > 0
    assert math.isnan(report.sharpe_trimmed)  # what is left does not vary
    assert report.top_share_of_gain > 1

    with pytest.raises(ValueError, match=r"between 0 and 0\.5"):
        outlier_sensitivity(steady, share=0.5)
    with pytest.raises(ValueError, match="too few returns"):
        outlier_sensitivity(steady[:3])
    with pytest.raises(ValueError, match="finite series"):
        outlier_sensitivity([0.01, math.inf, 0.0])


# ------------------------------------------------------------------ P26


@pytest.mark.pitfall("P26", catches=True)
def test_p26_unadjusted_prices_without_the_events_break_parity_on_the_ex_date(
    nse: TradingCalendar, rules: MarketRules, cost_model: CostModel
) -> None:
    """The parity test of the engines, with the event engine not told about the 1:5
    split and the bonus: on the ex-date its book loses four fifths of that holding,
    while the adjusted prices of the vectorised run show an ordinary day."""
    engine, prices, sessions = parity_world(
        nse, rules, cost_model, dividend=False, engine_knows_the_actions=False
    )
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
    split_day = sessions.index(SPLIT)
    assert gap[:split_day].max() < 1e-9
    assert gap[split_day] > 0.10  # about a fifth of the book times -80%
    assert gap.max() > 1e-4  # the 1 bp limit of the parity test


# ------------------------------------------------------------------ waiting for data


@pytest.mark.pitfall("P7", tripwire=True)
@pytest.mark.pitfall("P8", tripwire=True)
def test_p7_p8_no_fundamentals_can_be_read_until_they_are_point_in_time(
    nse: TradingCalendar,
) -> None:
    """Fails on the day fundamentals are served: the vintage test (P7) and the
    reporting-lag test (P8) must be written with them."""
    view = make_portal(nse, eq_rows(nse)).at(at(dt.date(2024, 3, 1)))
    with pytest.raises(DataNotAvailable, match="P1-13"):
        view.fundamentals([1], ["revenue"])
