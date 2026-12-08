"""Baseline portfolios (P2-15) and pitfall P22: a benchmark uses the constituents and
the returns known at each date."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.errors import DataNotAvailable, LookaheadError, NaiveDatetimeError
from bt.common.rules import MarketRules
from bt.costs.model import CostModel
from bt.data.corpactions.subject import CaType
from bt.eval import metrics
from bt.eval.baselines import (
    BASELINES,
    BaselinesConfig,
    BenchmarkSeries,
    MomentumConfig,
    benchmark_from_levels,
    compare_with_baselines,
    equal_weight_baseline,
    load_baselines,
    momentum_baseline,
    universe_schedule,
)
from bt.eval.pitfalls import audit_benchmark_universes, audit_vector_run
from bt.eval.prices import BAR_FIELDS, price_set_from_bars
from bt.eval.registry import InMemoryRegistry, load_hypothesis
from bt.eval.vector import VectorCosts, vector_backtest
from tests.conftest import CONFIG_DIR, TEST_REGISTERED_ON
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import INDEX, at, eq_rows, make_portal
from tests.unit.quality.dq_fixtures import eq_row

D = Decimal
SHIPPED = load_baselines(CONFIG_DIR)
SHORT = BaselinesConfig(
    rebalance_every_sessions=21,
    invested=1.0,
    decision_time_ist=dt.time(20, 0),
    momentum=MomentumConfig(lookback_sessions=60, skip_sessions=5, top_share=0.4),
    status="ASSUMPTION",
)
# In the portal fixture the index holds 1..5 until 2023-10-03, then 6 replaces 4, and on
# 2024-03-28 7 replaces 5. Both changes are announced about a month ahead.
BEFORE, BETWEEN, AFTER = dt.date(2023, 6, 1), dt.date(2023, 12, 1), dt.date(2024, 5, 2)


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def cost_model(rules: MarketRules) -> CostModel:
    return CostModel.from_config(CONFIG_DIR, rules)


# ------------------------------------------------------------------ benchmark series


def tri(nse: TradingCalendar) -> BenchmarkSeries:
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))
    levels = dict(zip(days, [100.0, 102.0, 99.96, 99.96, 104.958], strict=True))
    known = {day: at(day, dt.time(18, 30)) for day in days}
    known[days[3]] = at(days[4], dt.time(10, 0))  # that day's level came out a day late
    return benchmark_from_levels("NIFTY500_TR", levels, known, nse)


def test_a_benchmark_series_from_index_levels_by_hand(nse: TradingCalendar) -> None:
    series = tri(nse)
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))
    assert series.sessions == tuple(days[1:])  # the first level has no return
    assert series.returns == pytest.approx([0.02, -0.02, 0.0, 0.05])
    assert series.source == "OFFICIAL_TRI"
    assert series.aligned(days[2:4]) == pytest.approx([-0.02, 0.0])
    with pytest.raises(DataNotAvailable, match="no return for 1 sessions, first 2026-04-06"):
        series.aligned(days[:2])


@pytest.mark.pitfall("P22", catches=True)
def test_p22_a_decision_sees_only_the_benchmark_returns_known_by_then(
    nse: TradingCalendar,
) -> None:
    series = tri(nse)
    days = series.sessions
    seen = series.at(at(days[2]))  # the evening of the session whose level came out late
    assert seen.sessions == days[:2]
    with pytest.raises(DataNotAvailable, match="no return for 1 sessions"):
        seen.aligned(days[:3])
    assert series.at(at(days[3])).sessions == days  # known from the next morning
    with pytest.raises(DataNotAvailable, match="nothing is known"):
        series.at(at(days[0], dt.time(9, 0)))
    # A return stamped as known before its own session is refused outright.
    with pytest.raises(LookaheadError, match="before the session"):
        BenchmarkSeries(
            "X", days[:1], np.array([0.01]), (at(days[0] - dt.timedelta(days=1)),), "OFFICIAL_TRI"
        )
    with pytest.raises(NaiveDatetimeError):
        BenchmarkSeries(
            "X",
            days[:1],
            np.array([0.01]),
            (dt.datetime(2026, 4, 7, 19),),  # noqa: DTZ001 - the naive time is the point
            "OFFICIAL_TRI",
        )


def test_bad_benchmark_inputs_are_refused(nse: TradingCalendar) -> None:
    days = nse.sessions_in_range(dt.date(2026, 4, 6), dt.date(2026, 4, 10))
    known = {day: at(day) for day in days}
    levels = dict.fromkeys(days, 100.0)
    gap = {day: 100.0 for day in days if day != days[2]}
    with pytest.raises(DataNotAvailable, match="first difference on 2026-04-08"):
        benchmark_from_levels("X", gap, known, nse)
    with pytest.raises(ValueError, match="at least two"):
        benchmark_from_levels("X", {days[0]: 100.0}, known, nse)
    with pytest.raises(ValueError, match="must be positive"):
        benchmark_from_levels("X", {**levels, days[1]: 0.0}, known, nse)
    with pytest.raises(ValueError, match="no knowledge time for the level of 2026-04-07"):
        benchmark_from_levels("X", levels, {days[0]: at(days[0])}, nse)
    with pytest.raises(ValueError, match="at least one return"):
        BenchmarkSeries("X", (), np.array([]), (), "OFFICIAL_TRI")
    with pytest.raises(ValueError, match="equally long"):
        BenchmarkSeries("X", tuple(days[:2]), np.array([0.01]), (at(days[0]),), "OFFICIAL_TRI")
    with pytest.raises(ValueError, match="strictly ascending"):
        BenchmarkSeries(
            "X",
            (days[1], days[0]),
            np.array([0.0, 0.0]),
            (at(days[1]), at(days[1])),
            "OFFICIAL_TRI",
        )
    with pytest.raises(ValueError, match="must be finite"):
        BenchmarkSeries("X", tuple(days[:1]), np.array([np.nan]), (at(days[0]),), "OFFICIAL_TRI")


# ------------------------------------------------------------------ equal weight, P22


def test_equal_weight_holds_the_members_known_at_each_decision(nse: TradingCalendar) -> None:
    rows = [
        dict(r, published_at=None)
        for r in eq_rows(nse)
        if not (r["security_id"] == 2 and r["trade_date"] == BETWEEN)
    ]
    portal = make_portal(nse, rows)
    weights, universes = equal_weight_baseline(portal, INDEX, [BEFORE, BETWEEN, AFTER], SHIPPED)
    assert universes == {BEFORE: [1, 2, 3, 4, 5], BETWEEN: [1, 2, 3, 5, 6], AFTER: [1, 2, 3, 6, 7]}
    assert weights.decided_on == (BEFORE, BETWEEN, AFTER)
    assert weights.ids == (1, 2, 3, 4, 5, 6, 7)
    assert weights.values[0].tolist() == [0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0]
    # Security 2 did not trade on the second decision session: four names share the book.
    assert weights.values[1].tolist() == [0.25, 0.0, 0.25, 0.0, 0.25, 0.25, 0.0]
    assert weights.values[2].tolist() == [0.2, 0.2, 0.2, 0.0, 0.0, 0.2, 0.2]


@pytest.mark.pitfall("P22", catches=True)
def test_p22_a_benchmark_built_from_todays_constituents_is_found(nse: TradingCalendar) -> None:
    portal = make_portal(nse, eq_rows(nse))
    decisions = [BEFORE, dt.date(2023, 9, 29), BETWEEN, AFTER]
    as_known = universe_schedule(portal, INDEX, decisions, decision_time=dt.time(20, 0))
    # 2023-09-29: the change of 2023-10-03 is announced and not yet effective.
    assert as_known[dt.date(2023, 9, 29)] == [1, 2, 3, 4, 5]
    assert audit_benchmark_universes(as_known, portal, INDEX) == []

    backfilled = dict.fromkeys(decisions, as_known[AFTER])
    found = audit_benchmark_universes(backfilled, portal, INDEX)
    assert [v.subject for v in found] == [
        f"{INDEX} on {BEFORE}",
        f"{INDEX} on 2023-09-29",
        f"{INDEX} on {BETWEEN}",
    ]
    assert {v.pitfall for v in found} == {"P22"}
    assert "2 names used that were not members as known then [6, 7]" in found[0].detail
    assert "2 members left out [4, 5]" in found[0].detail


# ------------------------------------------------------------------ momentum


def growth_rows(nse: TradingCalendar, split_known: bool = True) -> tuple[list[Any], list[Any]]:
    """Securities 1 to 7 grow at steady daily rates, security 1 the fastest and 7 the
    slowest. Security 1 splits 1:5 on 2023-09-15: its raw price falls by four fifths."""
    split_day = dt.date(2023, 9, 15)
    rates = {1: 0.0030, 2: 0.0020, 3: 0.0010, 4: 0.0005, 5: -0.0005, 6: -0.0010, 7: -0.0020}
    rows = []
    for security_id, rate in rates.items():
        level, previous = 500.0, None
        for day in nse.sessions_in_range(dt.date(2023, 1, 2), dt.date(2024, 6, 28)):
            level *= 1.0 + rate
            raw = level / 5 if security_id == 1 and day >= split_day else level
            close = f"{raw:.2f}"
            rows.append(eq_row(day, security_id, close, previous, volume=1_000_000))
            previous = close
    published = None if split_known else at(dt.date(2024, 1, 15), dt.time(12, 0))
    split = event(1, CaType.SPLIT, split_day, r="0.2", m="5", published_at=published)
    return rows, [split]


def test_momentum_holds_the_best_past_performers_among_the_members(nse: TradingCalendar) -> None:
    rows, actions = growth_rows(nse)
    portal = make_portal(nse, rows, corporate_actions=actions)
    decisions = [BEFORE, dt.date(2023, 11, 1), AFTER]
    weights, universes = momentum_baseline(portal, INDEX, decisions, SHORT, nse)
    assert universes[BEFORE] == [1, 2, 3, 4, 5]
    assert weights.ids == (1, 2)
    # Top 40% of five members is two names; the split 33 sessions before the second
    # decision is inside its window and does not read as a loss.
    assert weights.values.tolist() == [[0.5, 0.5]] * 3
    # With six members (4 left, 6 came in), 40% is 2.4, rounded up to three names.
    wide = SHORT.model_copy(update={"invested": 0.9})
    wider, _ = momentum_baseline(portal, INDEX, [BETWEEN], wide, nse)
    assert (wider.ids, wider.values.tolist()) == ((1, 2), [[0.45, 0.45]])


@pytest.mark.pitfall("P1")
def test_momentum_uses_the_prices_as_they_were_known(nse: TradingCalendar) -> None:
    """The split of security 1 is published four months late. Until then its raw price
    shows a fall of four fifths and it is not among the best performers; afterwards
    the adjusted series shows what it really did."""
    rows, actions = growth_rows(nse, split_known=False)
    portal = make_portal(nse, rows, corporate_actions=actions)
    weights, _ = momentum_baseline(
        portal, INDEX, [dt.date(2023, 11, 1), dt.date(2024, 2, 1)], SHORT, nse
    )
    assert weights.ids == (1, 2, 3)
    assert weights.values.tolist() == [[0.0, 0.5, 0.5], [0.5, 0.5, 0.0]]


def test_a_member_without_the_history_is_not_ranked(nse: TradingCalendar) -> None:
    rows, actions = growth_rows(nse)
    listed_late = dt.date(2023, 5, 2)
    rows = [r for r in rows if not (r["security_id"] == 1 and r["trade_date"] < listed_late)]
    portal = make_portal(nse, rows, corporate_actions=actions)
    weights, _ = momentum_baseline(portal, INDEX, [BEFORE], SHORT, nse)
    assert weights.ids == (2, 3)  # the top two of the four that can be ranked
    with pytest.raises(ValueError, match="shorter than lookback_sessions"):
        momentum_baseline(
            portal,
            INDEX,
            [BEFORE],
            SHORT.model_copy(
                update={
                    "momentum": MomentumConfig(lookback_sessions=5, skip_sessions=5, top_share=0.4)
                }
            ),
            nse,
        )
    nothing = [r for r in rows if r["trade_date"] > dt.date(2024, 1, 1)]
    with pytest.raises(DataNotAvailable, match="no decision has a single name"):
        momentum_baseline(
            make_portal(nse, nothing, corporate_actions=actions),
            INDEX,
            [dt.date(2024, 1, 10)],
            SHORT,
            nse,
        )


# ------------------------------------------------------------------ through the engine


def test_baselines_run_through_the_engine_with_costs_and_fill_the_report_table(
    nse: TradingCalendar,
    rules: MarketRules,
    cost_model: CostModel,
    trial_registry: InMemoryRegistry,
) -> None:
    for number in ("0001", "0002"):
        path = CONFIG_DIR / "hypotheses" / "baselines" / f"H-BASE-{number}.yaml"
        trial_registry.register(load_hypothesis(path), TEST_REGISTERED_ON)
    rows, actions = growth_rows(nse)
    portal = make_portal(nse, rows, corporate_actions=actions)
    sessions = sorted({r["trade_date"] for r in rows})
    ids = list(range(1, 8))
    view = portal.at(at(sessions[-1]))
    fields = [name for name in BAR_FIELDS if name != "vwap"]
    prices = price_set_from_bars(
        view.bars(ids, fields, len(sessions)), sessions, cost_model=cost_model, rules=rules
    )
    decide_on = sessions[70 : -1 : SHORT.rebalance_every_sessions]
    costs = VectorCosts(cost_model, capital_inr=1e7)
    equal, universes = equal_weight_baseline(portal, INDEX, decide_on, SHORT)
    momentum, _ = momentum_baseline(portal, INDEX, decide_on, SHORT, nse)
    assert audit_benchmark_universes(universes, portal, INDEX) == []
    runs = {
        "EQUAL_WEIGHT": vector_backtest(
            equal, prices, hypothesis_id="H-BASE-0001", exec_px="close", costs=costs
        ),
        "MOMENTUM_12_1": vector_backtest(
            momentum, prices, hypothesis_id="H-BASE-0002", exec_px="close", costs=costs
        ),
    }
    for run in runs.values():
        assert run.promotable
        assert audit_vector_run(run, nse).passed
        assert run.trial_id
    assert trial_registry.n_raw("H-BASE-0001") == 2  # one family, two baselines
    # The fastest growers beat the equal-weight book in this market, by construction.
    live = slice(71, None)
    table = compare_with_baselines(
        runs["MOMENTUM_12_1"].returns_net[live],
        {"EQUAL_WEIGHT": runs["EQUAL_WEIGHT"].returns_net[live]},
    )
    (row,) = table
    assert row.name == "EQUAL_WEIGHT"
    assert row.strategy_active_return > 0.2
    assert row.strategy_ir > 1.0
    assert 0 < row.cagr < 0.5
    assert row.max_drawdown >= 0


def test_the_report_table_by_hand() -> None:
    """The strategy is the baseline at twice the size: beta 2, correlation 1, and its
    active return is the baseline itself."""
    baseline = np.array([0.01, -0.02, 0.03, 0.00, -0.01, 0.02])
    (row,) = compare_with_baselines(2 * baseline, {"B": baseline}, periods=12)
    nav = np.cumprod(1 + baseline)
    assert row.cagr == pytest.approx(nav[-1] ** (12 / 6) - 1)
    assert row.volatility == pytest.approx(baseline.std(ddof=1) * np.sqrt(12))
    assert row.sharpe == pytest.approx(metrics.sharpe_annualised(baseline, 12))
    assert row.max_drawdown == pytest.approx(0.02)
    assert row.strategy_active_return == pytest.approx(baseline.mean() * 12)
    assert row.strategy_ir == pytest.approx(row.sharpe)
    assert (row.strategy_beta, row.correlation) == (pytest.approx(2.0), pytest.approx(1.0))
    with pytest.raises(ValueError, match="baseline B has"):
        compare_with_baselines(baseline, {"B": baseline[:3]})


# ------------------------------------------------------------------ catalogue and config


def test_the_catalogue_says_what_exists_and_what_waits() -> None:
    assert [name for name, b in BASELINES.items() if b.built] == ["EQUAL_WEIGHT", "MOMENTUM_12_1"]
    waiting = {name: b.waiting_for for name, b in BASELINES.items() if not b.built}
    assert sorted(waiting) == ["NIFTY500_TR", "NIFTY50_TR", "QUALITY"]
    assert all(waiting.values())
    assert "P1-13" in waiting["QUALITY"]


def test_the_shipped_definitions_are_an_assumption() -> None:
    assert SHIPPED.status == "ASSUMPTION"
    assert SHIPPED.decision_time_ist == dt.time(20, 0)
    assert SHIPPED.rebalance_every_sessions == 21
    assert SHIPPED.momentum == MomentumConfig(
        lookback_sessions=252, skip_sessions=21, top_share=0.20
    )
    for number in ("0001", "0002"):
        path = CONFIG_DIR / "hypotheses" / "baselines" / f"H-BASE-{number}.yaml"
        assert load_hypothesis(path).family == "baselines"
