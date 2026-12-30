"""P3-10: the optimiser acceptance tests of spec 07 s11 (T1 to T6) on synthetic days, the
rounding to shares and lots, and the coefficients handed to the solver."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from pydantic import ValidationError

import bt.portfolio.optimiser as module
from bt.common.rules.models import Segment, Side
from bt.portfolio.config import OptimiserConfig
from bt.portfolio.optimiser import (
    OptimiserError,
    Solution,
    optimise,
    to_lots,
    transfer_coefficient,
)
from bt.portfolio.problem import (
    Constraints,
    Holdings,
    Inputs,
    Relaxed,
    aim_alpha,
    build_constraints,
    capital_used,
)
from tests.unit.portfolio.optimiser_fixtures import (
    CONFIG,
    DAY,
    LONG_ONLY,
    RISK,
    cost_model,
    day,
    free_of_cost,
    lot_sizes,
    with_book,
)

# Cheap enough trading for the limits to bind (see the finding on gamma_trade below).
EAGER = CONFIG.model_copy(update={"gamma_trade": 0.2})


def random_day(seed: int) -> Inputs:
    """An empty, an ordinary or an oversized book; some names banned, some frozen."""
    inputs = day(60, seed)
    if seed % 3:
        inputs = with_book(inputs, seed, 0.02 if seed % 3 == 1 else 0.035)
    rng = np.random.default_rng(seed)
    return replace(inputs, restricted=rng.random(60) < 0.1, frozen=rng.random(60) < 0.05)


# --------------------------------------------------------------------- the optimum (T1)


def unlimited(limits: Constraints, n: int) -> Constraints:
    wide = np.full(n, 100.0)
    return replace(
        limits,
        futures_low=-wide, futures_high=wide, name_low=-wide, name_high=wide, trade_max=wide,
        net_bound=np.full_like(limits.net_bound, 1e3),
        gross_bound=np.full_like(limits.gross_bound, 1e3),
        top_ten=None, daily_volatility=1e3, capital=1e3, turnover=1e3,
    )  # fmt: skip


def test_t1_without_costs_and_limits_it_is_the_closed_form() -> None:
    inputs = free_of_cost(day(50, 1, alpha_scale=2e-4))
    inputs = replace(
        inputs, fno=np.ones(50, dtype=bool), index_weights=np.zeros((50, 1)),
        margin=np.zeros(50),
    )  # fmt: skip
    limits = unlimited(build_constraints(inputs, CONFIG, RISK), 50)
    book, _ = module._solve(inputs, limits, CONFIG)
    assert book is not None
    exact = np.linalg.solve(2 * CONFIG.gamma_risk * inputs.risk.covariance(), inputs.alpha)
    assert np.abs(exact).max() > 0.01
    assert np.abs(book.net - exact).max() < 1e-6


# ------------------------------------------------------------------- limits hold (T2, T4)


@pytest.mark.parametrize("seed", range(24))
def test_t2_limits_hold_after_the_solve_and_after_rounding(seed: int) -> None:
    inputs = random_day(seed)
    solution = optimise(inputs, EAGER, RISK)
    if not solution.reduce_only:
        assert solution.constraints.violations(inputs, solution.book) == {}
    sizes = lot_sizes(inputs, seed)
    rounded = to_lots(solution, inputs, sizes, EAGER)
    assert rounded.violations == {}
    assert np.abs(rounded.book.net).sum() > 0.1
    # whole shares and lots traded, nothing under the minimum unless a cap forces it
    held, book = inputs.current, rounded.book
    shares = (book.cash - held.cash) / sizes.share
    closed = book.cash == 0
    assert np.abs(shares - np.round(shares))[~closed].max(initial=0.0) < 1e-4
    traded = np.abs(book.futures - held.futures) > 1e-12
    whole = book.futures[traded] / sizes.lot[traded]
    assert np.abs(whole - np.round(whole)).max(initial=0.0) < 1e-6
    # T4: a banned future is never larger, and never on the other side
    banned = inputs.restricted
    for b in (solution.book, book):
        assert (np.abs(b.futures) <= np.abs(held.futures) + 1e-8)[banned].all()
        assert (b.futures * held.futures >= -1e-10)[banned].all()
        assert np.abs(b.cash - held.cash)[inputs.frozen].max(initial=0.0) < 1e-8


def test_every_kind_of_violation_is_seen() -> None:
    """The checker the other tests rely on, against a book that breaks everything."""
    inputs = replace(
        day(60, 0), restricted=np.ones(60, dtype=bool), business_group=np.arange(60) % 3
    )
    limits = build_constraints(inputs, CONFIG, RISK)
    book = Holdings(np.full(60, 0.05), np.where(inputs.fno, 0.02, 0.0), np.array([1.0]))
    found = {name.split(":")[0] for name in limits.violations(inputs, book)}
    assert found - {"style"} == {
        "futures", "position", "participation", "net", "beta", "gross", "non_fno_gross",
        "sector_net", "sector_gross", "group_net", "group_gross", "top_ten", "volatility",
        "capital", "turnover",
    }  # fmt: skip
    short = Holdings(np.full(60, -0.01), np.zeros(60), np.zeros(1))
    assert "cash" in limits.violations(inputs, short)


def test_limits_come_from_the_risk_file() -> None:
    inputs = day(60, 0)
    limits = build_constraints(inputs, CONFIG, RISK)
    bound = dict(zip(limits.net_names, limits.net_bound, strict=True))
    assert (bound["net"], bound["beta"], bound["sector_net:0"]) == (0.05, 0.05, 0.04)
    assert bound["style:MOMENTUM"] == 0.15
    assert limits.daily_volatility == pytest.approx(1.2 * 0.08 / np.sqrt(252))
    assert limits.name_high == pytest.approx(np.minimum(0.03, 0.3 * inputs.adv))
    assert limits.name_low == pytest.approx(-np.minimum(0.02, 0.3 * inputs.adv))
    assert (limits.futures_high[~inputs.fno] == 0).all()


def test_an_oversized_position_must_shrink_as_fast_as_it_can() -> None:
    inputs = day(60, 0)
    cash = np.zeros(60)
    cash[0] = 0.05
    inputs = replace(
        inputs, adv=np.full(60, 0.12), alpha=np.where(np.arange(60) == 0, 0.05, 0.0),
        current=Holdings(cash, np.zeros(60), np.array([-0.05])),
    )  # fmt: skip
    book = optimise(inputs, CONFIG, RISK).book
    assert book.net[0] == pytest.approx(0.05 - 0.9 * 0.012, abs=1e-6)


def test_no_long_futures_when_configured() -> None:
    config = CONFIG.model_copy(update={"shorts_only_via_futures": True, "gamma_trade": 0.5})
    assert optimise(day(60, 2), config, RISK).book.futures.max() < 1e-7


# ------------------------------------------------------------------------ behaviour (T3)


def test_t3_infinite_costs_mean_no_trade() -> None:
    settled = optimise(day(60, 4), EAGER, RISK).book
    inputs = replace(day(60, 4), current=settled)
    limits = build_constraints(inputs, CONFIG, RISK)
    assert np.abs(settled.net).sum() > 0.1
    assert limits.violations(inputs, inputs.current) == {}
    book = optimise(inputs, CONFIG.model_copy(update={"gamma_trade": 1e5}), RISK).book
    assert np.abs(book.cash - inputs.current.cash).max() < 1e-7
    assert np.abs(book.futures - inputs.current.futures).max() < 1e-7
    assert np.abs(book.index - inputs.current.index).max() < 1e-7


def test_t3_over_the_risk_cap_and_without_alpha_it_only_takes_risk_off() -> None:
    inputs = with_book(day(60, 1), 1, 0.02)
    inputs = replace(inputs, alpha=np.zeros(60))
    inputs = replace(
        inputs,
        current=replace(inputs.current, index=inputs.current.index - 0.8),
    )
    before = inputs.current
    solution = optimise(inputs, CONFIG, RISK)

    def variance(book: Holdings) -> float:
        return float(inputs.risk.variance(book.net + inputs.index_weights @ book.index))

    cap = build_constraints(inputs, CONFIG, RISK).daily_volatility
    assert variance(before) > cap**2
    assert variance(solution.book) <= cap**2 * (1 + 1e-5)


def test_more_risk_aversion_and_dearer_trading_make_smaller_books() -> None:
    inputs = day(60, 5)

    def gross(**changes: float) -> float:
        config = CONFIG.model_copy(update=changes)
        return float(np.abs(optimise(inputs, config, RISK).book.net).sum())

    assert gross(gamma_trade=0.2) > gross(gamma_trade=1.0) > gross(gamma_trade=3.0)
    calm, tense = gross(gamma_trade=0.2, gamma_risk=5), gross(gamma_trade=0.2, gamma_risk=500)
    assert calm > tense


def test_at_a_realistic_ic_the_default_trade_multiplier_leaves_the_book_empty() -> None:
    """Finding (ADR 0053): six times the cost of a trade against one day of alpha."""
    inputs = day(120, 3, alpha_scale=1.0)
    score = np.clip(inputs.alpha, -3, 3)
    inputs = replace(inputs, alpha=0.05 * np.sqrt(inputs.risk.specific_variance) * score)

    def gross(gamma_trade: float) -> float:
        config = CONFIG.model_copy(update={"gamma_trade": gamma_trade})
        return float(np.abs(optimise(inputs, config, RISK).book.net).sum())

    assert CONFIG.gamma_trade == 6
    assert gross(6) < 1e-3
    assert gross(0.1) > 0.15


# ----------------------------------------------------------------- the ladder (T6), solvers


def contradictory(seed: int = 0) -> Inputs:
    """A one-sided book far over its net limit, too illiquid to repair in a day."""
    inputs = day(60, seed)
    cash = np.where(np.arange(60) < 40, 0.02, 0.0)
    return replace(
        inputs, adv=np.full(60, 0.07), fno=np.zeros(60, dtype=bool),
        current=Holdings(cash, np.zeros(60), np.zeros(1)),
    )  # fmt: skip


def test_t6_the_ladder_is_climbed_in_order_and_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: list[tuple[str, str]] = []
    monkeypatch.setattr(
        module.log, "warning", lambda _event, **kw: logged.append((kw["step"], kw["outcome"]))
    )
    inputs = replace(contradictory(), restricted=np.ones(60, dtype=bool))
    solution = optimise(inputs, CONFIG, RISK)
    assert [step.name for step in solution.steps] == [
        "as_configured", "turnover", "style", "sector_net", "reduce_risk_only",
    ]  # fmt: skip
    assert logged == [
        ("turnover", "infeasible"), ("style", "infeasible"), ("sector_net", "infeasible"),
        ("reduce_risk_only", "optimal"),
    ]  # fmt: skip
    assert solution.reduce_only
    held, book = inputs.current, solution.book
    assert (book.cash <= held.cash + 1e-8).all()
    assert np.abs(book.cash - held.cash).max() <= 0.007 + 1e-8
    assert capital_used(inputs, book) <= 0.9 + 1e-8
    assert inputs.risk.variance(book.net + inputs.index_weights @ book.index) < (
        inputs.risk.variance(held.net)
    )
    sizes = lot_sizes(inputs)
    assert to_lots(solution, inputs, sizes, CONFIG).violations == {}


def test_t6_only_turnover_style_and_sector_net_are_ever_loosened() -> None:
    inputs = replace(random_day(1), business_group=np.arange(60) % 7)
    tight = build_constraints(inputs, CONFIG, RISK)
    loose = build_constraints(inputs, CONFIG, RISK, Relaxed(2.0, 1.5, 1.5))
    changed = {
        name.split(":")[0]
        for name, a, b in zip(tight.net_names, tight.net_bound, loose.net_bound, strict=True)
        if a != b
    }
    assert changed == {"style", "sector_net"}
    assert loose.turnover == 2 * tight.turnover
    for field in (
        "cash_low", "cash_high", "futures_low", "futures_high", "name_low", "name_high",
        "trade_max", "gross_bound", "top_ten", "capital", "daily_volatility",
    ):  # fmt: skip
        assert np.array_equal(getattr(tight, field), getattr(loose, field)), field
    # what is loosened stays within the hard limits of the risk file
    limits, r = RISK.limits, CONFIG.relaxation
    assert limits.style_exposure_abs_std.soft * r.style <= limits.style_exposure_abs_std.hard
    assert limits.sector_net_abs.soft * r.sector_net <= limits.sector_net_abs.hard + 1e-12


def test_turnover_alone_is_loosened_when_that_is_enough() -> None:
    # 5.4% in one sector, 4% allowed: 1.4% to sell with 1% of turnover.
    cash = np.where(np.isin(np.arange(60), (0, 8, 16)), 0.018, 0.0)
    inputs = replace(
        day(60, 0), adv=np.full(60, 5.0), alpha=np.zeros(60), index_weights=np.zeros((60, 1)),
        current=Holdings(cash, np.zeros(60), np.zeros(1)),
    )  # fmt: skip
    solution = optimise(inputs, CONFIG.model_copy(update={"turnover_max": 0.01}), RISK)
    assert [(s.name, s.outcome) for s in solution.steps] == [
        ("as_configured", "infeasible"), ("turnover", "optimal"),
    ]  # fmt: skip


def test_nothing_left_to_do_is_an_error() -> None:
    inputs = contradictory()
    stuck = replace(inputs, current=replace(inputs.current, cash=np.full(60, 0.03)))
    with pytest.raises(OptimiserError, match="not even taking risk off"):
        optimise(stuck, CONFIG, RISK)


def test_t5_a_full_universe_solves_in_time_and_the_second_solver_agrees() -> None:
    inputs = day(700, 1, sectors=40)
    assert len(inputs.risk.factors) == 44
    start = time.perf_counter()
    first = optimise(inputs, CONFIG, RISK)
    assert time.perf_counter() - start < 10
    assert first.steps[0].solver == "CLARABEL"
    small = day(60, 6)
    config = CONFIG.model_copy(update={"gamma_trade": 1.0})
    a = optimise(small, config, RISK)
    b = optimise(small, config.model_copy(update={"solvers": ("SCS",)}), RISK)
    assert b.steps[0].solver == "SCS"
    assert np.abs(a.book.net - b.book.net).max() < 1e-4


def test_a_failed_solver_hands_over_to_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    real = module.cp.Problem.solve

    def broken(self: object, *, solver: str, **settings: float) -> object:
        if solver == "CLARABEL":
            raise module.cp.SolverError("down")
        return real(self, solver=solver, **settings)

    monkeypatch.setattr(module.cp.Problem, "solve", broken)
    assert optimise(day(40, 6), CONFIG, RISK).steps[0].solver == "SCS"
    with pytest.raises(OptimiserError, match="CLARABEL: down"):
        optimise(day(40, 6), CONFIG.model_copy(update={"solvers": ("CLARABEL",)}), RISK)


# -------------------------------------------------------------------------- long-only


def long_only_day(seed: int) -> Inputs:
    inputs = day(80, seed)
    weights = inputs.index_weights[:, 0]
    return replace(
        inputs, benchmark=weights, adv=np.maximum(inputs.adv, 1.0),
        current=Holdings(weights * 0.98, np.zeros(80), np.zeros(1)),
    )  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_long_only_stays_near_the_benchmark(seed: int) -> None:
    inputs = long_only_day(seed)
    config = CONFIG.model_copy(update={"gamma_trade": 0.5})
    solution = optimise(inputs, config, LONG_ONLY)
    assert solution.constraints.violations(inputs, solution.book) == {}
    book, weights = solution.book, inputs.index_weights[:, 0]
    active = book.net + weights * book.index[0] - weights
    assert np.abs(book.net - weights).max() <= 0.02 + 1e-6
    assert np.abs(book.futures).max() < 1e-7
    assert book.index[0] <= 1e-7
    assert float(inputs.risk.volatility(active, annual=True)) <= 0.08 + 1e-6
    assert float(inputs.alpha @ active) > 0
    assert to_lots(solution, inputs, lot_sizes(inputs), config).violations == {}


def test_what_may_only_be_sold_is_never_bought() -> None:
    """Not even when the book is too far below the benchmark in it."""
    inputs = long_only_day(0)
    weights = inputs.index_weights[:, 0]
    largest = int(weights.argmax())
    assert weights[largest] > 0.04
    alpha = np.where(np.arange(80) == largest, 0.01, inputs.alpha)
    for now in (0.0, 0.01):
        cash = np.where(np.arange(80) == largest, now, 0.98 * weights)
        today = replace(inputs, alpha=alpha, current=replace(inputs.current, cash=cash))
        assert optimise(today, EAGER, LONG_ONLY).book.cash[largest] > weights[largest] - 0.021
        closed = replace(today, sell_only=np.arange(80) == largest)
        solution = optimise(closed, EAGER, LONG_ONLY)
        assert solution.constraints.violations(closed, solution.book) == {}
        assert solution.book.cash[largest] <= now + 1e-7
        rounded = to_lots(solution, closed, lot_sizes(closed), EAGER)
        assert rounded.violations == {}
        assert rounded.book.cash[largest] <= now
    # What is not too far below the benchmark may go.
    row = int(np.flatnonzero(weights < 0.015)[0])
    mine = np.arange(80) == row
    today = replace(inputs, alpha=np.where(mine, -0.05, inputs.alpha), sell_only=mine)
    assert optimise(today, EAGER, LONG_ONLY).book.cash[row] < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_long_only_book_in_cash_goes_towards_the_benchmark(seed: int) -> None:
    """The limits for a whole book cannot be met in one day, and in cash there is nothing to
    take off: the least risk is where the benchmark is."""
    inputs = long_only_day(seed)
    weights = inputs.index_weights[:, 0]
    held, adv = np.where(np.arange(80) < 5, weights + 0.03, 0.0), inputs.adv.copy()
    # Of the first one there is less trading than its weight in the benchmark would need.
    limits, most = LONG_ONLY.limits, 0.9 * weights[0]
    held[0] = 1.01 * weights[0]
    adv[0] = most / limits.days_to_liquidate_name.soft / limits.liquidation.adv_participation
    today = replace(inputs, current=replace(inputs.current, cash=held), adv=adv)
    solution = optimise(today, EAGER, LONG_ONLY)
    assert solution.reduce_only
    book = solution.book.cash
    assert book[0] <= most + 1e-7
    assert (book[1:5] < weights[1:5] + 0.019).all()  # further than the cap of 2% asks for
    assert (book[1:5] >= weights[1:5] - 1e-7).all()
    assert (book[5:] <= weights[5:] + 1e-7).all()
    assert book[5:].sum() > 0.8 * weights[5:].sum()
    before, after = (inputs.risk.volatility(cash - weights) for cash in (held, book))
    assert after < 0.5 * before


def test_long_only_needs_a_benchmark() -> None:
    with pytest.raises(ValueError, match="benchmark"):
        optimise(day(20, 0), CONFIG, LONG_ONLY)


# ----------------------------------------------------------------------- inputs and costs


def test_costs_are_those_of_the_cost_model() -> None:
    inputs = day(60, 0)
    costs, model = inputs.costs, cost_model()
    rate = float(model.explicit_rate(DAY, "NSE", Segment.EQ_DELIVERY, Side.BUY))
    assert costs.cash.buy[0] == pytest.approx(rate + 3e-4)
    # The impact of one trade, as the cost model prices it on its own.
    trade, sigma = 0.01, np.sqrt(np.diag(inputs.risk.covariance()))[5]
    own = model.implicit(participation=trade / inputs.adv[5], sigma=sigma, half_spread=0.0)
    assert costs.cash.impact[5] * trade**costs.exponent == pytest.approx(trade * own.impact)
    # Spec 07 s3.2: carrying a stock future costs 0.3 to 0.4 bp a day.
    assert 0.3e-4 < costs.hold_futures[0] < 0.4e-4


def test_aim_alpha() -> None:
    # IC 0.05, volatility 2% a day, score 1, 21 sessions
    expected = np.array([0.05 * 0.02 * np.sqrt(21), np.nan])
    out = aim_alpha(expected, 21, half_life=21, trading_rate=0.2)
    assert out == pytest.approx([0.05 * 0.02 / (1 + np.log(2) / 21 * 0.2), 0.0])


def test_transfer_coefficient() -> None:
    inputs = day(40, 0)
    ideal = np.linalg.solve(inputs.risk.covariance(), inputs.alpha)
    assert transfer_coefficient(inputs.alpha, inputs.risk, 3 * ideal) == pytest.approx(1.0)
    assert np.isnan(transfer_coefficient(inputs.alpha, inputs.risk, np.zeros(40)))


def test_inputs_are_checked() -> None:
    inputs = day(20, 0)
    for change, message in (
        ({"alpha": np.zeros(3)}, "alpha needs one entry"),
        ({"beta": np.full(20, np.nan)}, "finite"),
        ({"current": Holdings(np.full(20, -0.01), np.zeros(20), np.zeros(1))}, "short"),
        ({"adv": np.full(20, -1.0)}, "adv"),
        ({"sell_only": np.zeros(3, dtype=bool)}, "sell_only needs one entry"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(inputs, **change)  # type: ignore[arg-type]


def test_a_position_too_small_for_a_lot_stays_out() -> None:
    inputs = replace(day(60, 2), index_weights=np.zeros((60, 1)))
    solution = optimise(inputs, CONFIG.model_copy(update={"gamma_trade": 1.0}), RISK)
    sizes = replace(lot_sizes(inputs), lot=np.full(60, 0.06), index_lot=np.array([0.06]))
    rounded = to_lots(solution, inputs, sizes, CONFIG)
    assert rounded.violations == {}
    assert np.abs(rounded.book.futures).max() == 0.0


@pytest.mark.parametrize(
    ("held", "target", "low", "high", "volume", "expected"),
    [
        (0.0205, 0.0200, 0.00, 0.02, 1.00, 0.0105),  # over by a hair: a sale of the smallest size
        (0.0195, 0.0200, 0.02, 0.06, 1.00, 0.0295),
        (0.0150, 0.0180, 0.00, 0.06, 1.00, 0.0150),  # nothing asks for a small trade
        (0.0500, 0.0205, 0.00, 0.02, 1.00, 0.0200),  # a large one: only as much more as needed
        (0.0100, 0.0305, 0.00, 0.0295, 1.00, 0.0295),  # a purchase is cut, not turned round
        (0.0205, 0.0200, 0.00, 0.02, 0.004, 0.0165),  # no more than the volume allows
        (0.0205, 0.0200, 0.00, 0.02, 0.00, 0.0205),
        (0.0060, 0.0050, 0.00, 0.005, 1.00, 0.0000),  # no more than there is
    ],
)
def test_a_trade_that_a_limit_asks_for_is_worth_a_ticket(
    held: float, target: float, low: float, high: float, volume: float, expected: float
) -> None:
    """Shares of 0.05% of NAV, and trades from 1% on."""
    inputs = cast(Inputs, SimpleNamespace(current=SimpleNamespace(cash=np.array([held]))))
    limits = cast(
        Constraints,
        SimpleNamespace(
            name_low=np.array([low]), name_high=np.array([high]), trade_max=np.array([volume])
        ),
    )
    out, still = module._whole_shares(
        np.array([target]), np.zeros(1), inputs, limits, np.array([0.0005]), 0.01
    )
    assert out == pytest.approx([expected], abs=1e-9)
    assert still.tolist() == [held == expected]


def test_a_book_that_cannot_keep_its_limits_says_so() -> None:
    inputs = replace(with_book(day(60, 1), 1), frozen=np.ones(60, dtype=bool))
    limits = replace(build_constraints(inputs, CONFIG, RISK), turnover=0.0, capital=0.01)
    broken = Solution(inputs.current, (), limits, False)
    assert "capital" in to_lots(broken, inputs, lot_sizes(inputs), CONFIG).violations


def test_participation_and_solvers_are_bounded_by_the_schema() -> None:
    raw = CONFIG.model_dump()
    for key, value in (("participation_max", 0.2), ("solvers", ()), ("forced_share", 1.5)):
        with pytest.raises(ValidationError):
            OptimiserConfig.model_validate({**raw, key: value})
