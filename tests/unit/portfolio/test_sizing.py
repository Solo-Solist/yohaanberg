"""P3-11: the drawdown multipliers of the acceptance, volatility scale and Kelly ceiling,
what the exposure does to a book in the optimiser, and capital between sleeves."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from bt.common.config import RiskConfig
from bt.portfolio.optimiser import optimise, to_lots
from bt.portfolio.problem import Holdings, Inputs, build_constraints
from bt.portfolio.sizing import (
    Exposure,
    allocate,
    constant_correlation,
    drawdown_multiplier,
    kelly_share,
    risk_budget_weights,
    size_book,
)
from bt.risk.covariance import decay
from tests.unit.portfolio.optimiser_fixtures import (
    CONFIG,
    LONG_ONLY,
    RISK,
    day,
    free_of_cost,
    lot_sizes,
    with_book,
)

SIZING = RISK.sizing
FLAT = np.ones(5)  # a NAV without a drawdown
GOOD = 1.5  # a Sharpe ratio for which the Kelly ceiling is far away


def book_multiplier(nav: list[float]) -> list[float]:
    values = drawdown_multiplier(
        np.array(nav), SIZING.drawdown_floor_fraction_of_hwm, SIZING.drawdown_lowest_multiplier
    )
    return [round(v, 12) for v in values.tolist()]


# ------------------------------------------------------------------- drawdown and Kelly


def test_fixture_nav_paths_give_the_multipliers() -> None:
    """Acceptance (build plan P3-11): 0.75, 0.5 and 0.25 at drawdowns of 5, 10 and 15%."""
    assert book_multiplier([100, 95, 90, 85]) == [1.0, 0.75, 0.5, 0.25]
    # measured from the highest NAV so far, and back up with the NAV
    assert book_multiplier([50, 100, 200, 190, 180, 170, 180, 190, 200, 210]) == [
        1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.5, 0.75, 1.0, 1.0,
    ]  # fmt: skip
    assert book_multiplier([100, 80, 60]) == [1.0, 0.25, 0.25]
    # a sleeve has its floor at 85%, and each column has its own peak
    sleeves = np.array([[1.0, 1.0], [0.925, 1.2], [0.97, 1.11]])
    got = drawdown_multiplier(sleeves, SIZING.sleeves.drawdown_floor_fraction_of_hwm, 0.25)
    np.testing.assert_allclose(got, [[1, 1], [0.5, 1], [0.8, 0.5]])
    with pytest.raises(ValueError, match="positive"):
        book_multiplier([1.0, 0.0])


def test_kelly_ceiling() -> None:
    share = [kelly_share(sharpe, 0.08, 0.30) for sharpe in (1.5, 0.2, 0.1, 0.0, -1.0)]
    assert share == pytest.approx([1.0, 0.75, 0.375, 0.0, 0.0])  # 45%, 6%, 3%, nothing


# ---------------------------------------------------------------------- volatility scale


def sized(
    model: float, realised: float, *, exposure: float = 1.0, previous: Exposure | None = None,
    nav: np.ndarray = FLAT, sharpe: float = GOOD, risk: RiskConfig = RISK,
) -> Exposure:  # fmt: skip
    """The exposure for a book with these volatilities at full size, held at
    ``exposure`` times that size. A name outside the book has no returns."""
    inputs = day(60, 0)
    weights = np.random.default_rng(1).standard_normal(60)
    weights[0] = 0
    weights *= model / float(inputs.risk.volatility(weights, annual=True))
    series = np.random.default_rng(2).standard_normal(63)
    series *= realised / np.sqrt(252) / series.std(ddof=1)
    recent = np.vstack([np.full((5, 60), 9.9), np.outer(series, weights / (weights @ weights))])
    recent[:, 0] = np.nan
    return size_book(exposure * weights, inputs.risk, recent, nav, sharpe, previous, risk)


def test_volatility_scale() -> None:
    assert sized(0.08, 0.05).scale == pytest.approx(1.0)
    assert sized(0.16, 0.05).scale == pytest.approx(0.5)  # a calm past does not count
    assert sized(0.08, 0.24).scale == pytest.approx(0.5)  # (8% + 24%) / 2
    assert sized(0.04, 0.04).scale == 1.0  # never above full size
    assert sized(0.80, 0.80).scale == 0.25
    # a fifth of the way per day
    before = Exposure(1.0, 1.0, 1.0)
    assert sized(0.16, 0.16, previous=before).scale == pytest.approx(0.8 + 0.2 * 0.5)
    # long-only: active risk against the 6% target
    assert sized(0.12, 0.05, risk=LONG_ONLY).scale == pytest.approx(0.5)
    # no position, and names without a return
    model, unknown = day(60, 0).risk, np.full((63, 60), np.nan)
    assert size_book(np.zeros(60), model, unknown, FLAT, GOOD, None, RISK).total == 1.0
    assert 0.25 < size_book(np.full(60, 0.02), model, unknown, FLAT, GOOD, None, RISK).scale < 1
    with pytest.raises(ValueError, match="63 are needed"):
        size_book(np.zeros(60), model, unknown[1:], FLAT, GOOD, None, RISK)


def test_the_scale_does_not_undo_the_drawdown_cut() -> None:
    """A book with 12% volatility at full size: on target after the scale, on half the
    target in a 10% drawdown, although the smaller book looks calm."""
    state: Exposure | None = None
    totals = []
    for step in range(80):
        nav = np.array([1.0, 1.0 if step < 40 else 0.9])
        now = 1.0 if state is None else state.total
        state = sized(0.12, 0.12, exposure=now, previous=state, nav=nav)
        totals.append(state.total)
    assert 0.12 * totals[39] == pytest.approx(0.08, abs=1e-4)
    assert 0.12 * totals[-1] == pytest.approx(0.04, abs=1e-4)
    assert sized(0.08, 0.08, nav=np.array([1.0, 0.8, 0.95])).drawdown == pytest.approx(0.75)
    # and the Kelly ceiling on top
    weak = sized(0.12, 0.12, exposure=totals[-1], previous=state, nav=nav, sharpe=0.2)
    assert weak.total == pytest.approx(totals[-1] * 0.75)


# --------------------------------------------------------------- the book in the optimiser


def test_every_limit_on_the_size_shrinks_and_nothing_else() -> None:
    inputs = replace(day(60, 0), business_group=np.arange(60) % 4)
    full = build_constraints(inputs, CONFIG, RISK)
    half = build_constraints(replace(inputs, exposure=0.5), CONFIG, RISK)
    for name in ("name_low", "name_high", "net_bound", "gross_bound", "top_ten"):
        np.testing.assert_allclose(getattr(half, name), 0.5 * np.array(getattr(full, name)))
    assert half.daily_volatility == pytest.approx(0.5 * full.daily_volatility)
    for name in ("turnover", "capital", "trade_max"):
        np.testing.assert_array_equal(getattr(half, name), getattr(full, name))
    with pytest.raises(ValueError, match="between 0 and 1"):
        replace(inputs, exposure=1.5)


def test_without_costs_half_the_exposure_is_half_the_book() -> None:
    inputs = free_of_cost(day(60, 3))
    inputs = replace(inputs, adv=np.maximum(inputs.adv, 1.0))
    config = CONFIG.model_copy(update={"turnover_max": 5.0})
    full, half = (optimise(replace(inputs, exposure=e), config, RISK).book for e in (1.0, 0.5))
    assert np.abs(full.net).sum() > 0.5
    np.testing.assert_allclose(half.net, 0.5 * full.net, atol=2e-5)


def look_through(inputs: Inputs, book: Holdings) -> np.ndarray:
    return book.net + inputs.index_weights @ book.index


def test_a_drawdown_makes_the_book_smaller() -> None:
    """The whole loop with trading costs: 10% lost over ten days, then no recovery. Every
    day keeps its limits, and the book ends near half its risk. With only the gross limit
    and the risk cap scaled, as the spec has it, this book would not shrink at all."""
    rng = np.random.default_rng(4)
    inputs = with_book(day(60, 0), 0)
    config = CONFIG.model_copy(update={"gamma_trade": 0.1})
    recent = rng.multivariate_normal(np.zeros(60), inputs.risk.covariance(), 63)
    nav, state, volatility = [1.0], None, []
    for step in range(30):
        weights = look_through(inputs, inputs.current)
        state = size_book(weights, inputs.risk, recent, np.array(nav), GOOD, state, RISK)
        inputs = replace(inputs, exposure=state.total)
        solution = optimise(inputs, config, RISK)
        assert solution.constraints.violations(inputs, solution.book) == {}
        inputs = replace(inputs, current=solution.book)
        volatility.append(float(inputs.risk.volatility(look_through(inputs, solution.book))))
        if 10 <= step < 20:
            nav.append(nav[-1] - 0.01)
    assert state is not None
    assert (state.scale, state.drawdown) == (pytest.approx(1.0), pytest.approx(0.5))
    assert 0.45 < volatility[-1] / volatility[10] < 0.65


def test_no_exposure_closes_the_book() -> None:
    inputs = replace(with_book(day(60, 1), 1), exposure=0.0)
    for _ in range(12):
        solution = optimise(inputs, CONFIG, RISK)
        before, after = inputs.current, solution.book
        assert (np.abs(after.net) <= np.abs(before.net) + 1e-7).all()
        inputs = replace(inputs, current=after)
    assert (
        np.abs(inputs.current.net).sum() < 0.05 * np.abs(with_book(day(60, 1), 1).current.net).sum()
    )


@pytest.mark.parametrize("exposure", [0.5, 0.0625])
def test_a_long_only_book_moves_towards_its_benchmark(exposure: float) -> None:
    inputs = day(80, 1)
    weights = inputs.index_weights[:, 0]
    inputs = replace(
        inputs, benchmark=weights, adv=np.maximum(inputs.adv, 1.0), exposure=exposure,
        current=Holdings(weights * 0.98, np.zeros(80), np.zeros(1)),
    )  # fmt: skip
    config = CONFIG.model_copy(update={"gamma_trade": 0.5})
    solution = optimise(inputs, config, LONG_ONLY)
    assert not solution.relaxed
    assert solution.constraints.violations(inputs, solution.book) == {}
    assert np.abs(solution.book.net - weights).max() <= 0.02 * exposure + 1e-6
    # at the lowest exposure whole shares can miss a limit by a hair, which is reported
    left = to_lots(solution, inputs, lot_sizes(inputs), config).violations
    assert max(left.values(), default=0.0) < (5e-5 if exposure < 0.1 else 1e-9)


# ------------------------------------------------------------------------------- sleeves


def test_constant_correlation_shrinkage_against_loops() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((60, 4)) @ rng.standard_normal((4, 4)) * [0.01, 0.02, 0.005, 0.01]
    got, intensity = constant_correlation(x, 30)
    w = decay(60, 30)
    y = x - w @ x
    s = np.array([[(w * y[:, i] * y[:, j]).sum() for j in range(4)] for i in range(4)])
    pairs = list(itertools.permutations(range(4), 2))
    r = np.mean([s[i, j] / np.sqrt(s[i, i] * s[j, j]) for i, j in pairs])
    f = np.array(
        [
            [s[i, i] if i == j else r * np.sqrt(s[i, i] * s[j, j]) for j in range(4)]
            for i in range(4)
        ]
    )
    pi = sum((w * (y[:, i] * y[:, j] - s[i, j]) ** 2).sum() for i in range(4) for j in range(4))
    rho = sum((w * (y[:, i] ** 2 - s[i, i]) ** 2).sum() for i in range(4))
    for i, j in pairs:
        covariance = y[:, i] * y[:, j] - s[i, j]
        a = (w * (y[:, i] ** 2 - s[i, i]) * covariance).sum()
        b = (w * (y[:, j] ** 2 - s[j, j]) * covariance).sum()
        rho += r / 2 * (np.sqrt(s[j, j] / s[i, i]) * a + np.sqrt(s[i, i] / s[j, j]) * b)
    want = (pi - rho) / ((f - s) ** 2).sum() * (w**2).sum()
    assert 0 < want < 1
    assert intensity == pytest.approx(want)
    np.testing.assert_allclose(got, want * f + (1 - want) * s)


def test_shrinkage_is_strong_when_the_target_is_true_and_weak_when_it_is_not() -> None:
    rng = np.random.default_rng(6)
    same = rng.standard_normal((250, 6)) + rng.standard_normal((250, 1))
    pairs = np.repeat(rng.standard_normal((250, 3)), 2, axis=1) + 0.3 * rng.standard_normal(
        (250, 6)
    )
    assert constant_correlation(same, 126)[1] > 0.6
    assert constant_correlation(pairs, 126)[1] < 0.1
    alone, none = constant_correlation(same[:, :1], 126)
    assert (alone.shape, none) == ((1, 1), 0.0)
    with pytest.raises(ValueError, match="complete"):
        constant_correlation(np.array([[0.1, np.nan], [0.2, 0.1]]), 126)


def test_risk_budget_weights() -> None:
    two = np.array([[0.04, 0.012], [0.012, 0.01]])  # 20% and 10% volatility
    np.testing.assert_allclose(risk_budget_weights(two, np.array([0.5, 0.5])), [1 / 3, 2 / 3])
    rng = np.random.default_rng(7)
    for k in (3, 6):
        root = rng.standard_normal((k, 2 * k))
        s = root @ root.T
        budgets = rng.dirichlet(np.ones(k) * 3)
        w = risk_budget_weights(s, budgets)
        assert w.sum() == pytest.approx(1)
        assert (w > 0).all()
        np.testing.assert_allclose(w * (s @ w) / (w @ s @ w), budgets, atol=1e-9)
    for bad in ([0.5, 0.6], [1.0, 0.0]):
        with pytest.raises(ValueError, match="sum to 1"):
            risk_budget_weights(two, np.array(bad))


def test_allocate() -> None:
    def ending(*drawdowns: float) -> np.ndarray:
        """Daily returns of three sleeves that end this far under their peaks. Every
        move is undone the next day, so that no large last step is needed."""
        noise = np.random.default_rng(8).standard_normal((200, 3))
        out = np.stack([noise, -noise], axis=1).reshape(400, 3) * [0.004, 0.008, 0.016]
        nav = np.cumprod(1 + out[:-1], axis=0)
        out[-1] = (1 - np.array(drawdowns)) * nav.max(axis=0) / nav[-1] - 1
        return out

    returns, equal = ending(0, 0, 0), np.full(3, 1 / 3)
    free = allocate(returns, equal, None, SIZING.sleeves, 0.25)
    np.testing.assert_allclose(free.capital, free.weights)
    # with little correlation, near one over the volatility: 4, 2 and 1 sevenths
    np.testing.assert_allclose(free.weights, [4 / 7, 2 / 7, 1 / 7], atol=0.04)
    wild = returns.copy()
    wild[: -SIZING.sleeves.window_sessions, 0] *= 5  # over a year ago
    again = allocate(wild, equal, None, SIZING.sleeves, 0.25)
    np.testing.assert_allclose(again.weights, free.weights)
    # at most 25 points a month, all sleeves the same share of the way
    now = np.array([0.0, 0.1, 0.9])
    step = allocate(returns, equal, now, SIZING.sleeves, 0.25)
    change, wanted = step.weights - now, free.weights - now
    assert np.abs(change).max() == pytest.approx(0.25)
    np.testing.assert_allclose(change * np.abs(wanted).max(), wanted * 0.25, atol=1e-12)
    # a sleeve 7.5% under its peak keeps half its capital, the others keep theirs
    got = allocate(ending(0, 0.075, 0), equal, None, SIZING.sleeves, 0.25)
    np.testing.assert_allclose(got.capital / got.weights, [1.0, 0.5, 1.0])
    assert got.weights.sum() == pytest.approx(1)
    # a loss from the first day on counts from the capital the sleeve began with
    losing = np.zeros((300, 3))
    losing[0], losing[1:] = -0.075, returns[1:300] / 1000
    capital = allocate(losing, equal, None, SIZING.sleeves, 0.25)
    np.testing.assert_allclose(capital.capital / capital.weights, 0.5, atol=0.002)
    with pytest.raises(ValueError, match="252 are needed"):
        allocate(returns[:200], equal, None, SIZING.sleeves, 0.25)
