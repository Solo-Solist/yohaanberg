"""P3-12: VaR and expected shortfall by filtered historical simulation, and the backtest."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from bt.common.errors import ConfigError
from bt.risk.factor_returns import FactorReturns, factor_returns
from bt.risk.model import Snapshot, snapshots
from bt.risk.scenario_config import load_scenarios
from bt.risk.var import (
    Scenarios,
    backtest_var,
    cornish_fisher,
    ewma_volatility,
    filter_history,
    scenarios,
    tail,
    value_at_risk,
)
from tests.conftest import CONFIG_DIR
from tests.unit.risk.risk_fixtures import World, late, make_world
from tests.unit.risk.test_challenger import FAST

VAR = load_scenarios(CONFIG_DIR).var
SHORT = VAR.model_copy(update={"window_sessions": 300, "stressed_windows": (), "min_sessions": 50})


def days(count: int, first: dt.date = dt.date(2015, 1, 1)) -> list[dt.date]:
    return [first + dt.timedelta(days=i) for i in range(count)]


def snapshot_of(world: World, row: int, specific: np.ndarray | None = None) -> Snapshot:
    """A forecast for all names of the world without running the risk model."""
    n = world.exposures.returns.shape[1]
    sector, style = world.exposures.sector[row], world.exposures.style[row]
    sd = np.array([0.01, *[0.005] * 6, *[0.003] * 3])
    return Snapshot(
        row, np.arange(n), tuple(range(n)),
        ("COUNTRY", *(f"SECTOR_{i}" for i in range(6)), "A", "B", "C"),
        np.column_stack([np.ones(n), np.eye(6)[sector], style]), np.diag(sd**2),
        np.full(n, 0.02**2) if specific is None else specific, 1.0, 1.0,
    )  # fmt: skip


# --------------------------------------------------------------------------- the sample


def test_volatility_expected_from_earlier_days_only() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((60, 2))
    x[7, 0] = np.nan
    got = ewma_volatility(x, 0.9, 5)
    assert got.shape == (61, 2)
    for k in range(2):
        variance, seen = 0.0, 0
        for t in range(60):
            expected = math.sqrt(variance) if seen >= 5 else math.nan
            np.testing.assert_allclose(got[t, k], expected)
            if math.isfinite(x[t, k]):
                seen += 1
                variance += max(1 / seen, 0.1) * (x[t, k] ** 2 - variance)
        np.testing.assert_allclose(got[60, k], math.sqrt(variance))


def test_the_sample_is_the_window_and_the_stressed_days_before_today() -> None:
    world, dates = make_world(700, 0.0), days(700)
    window = {"start": dates[100], "end": dates[139]}
    later = {"start": dates[650], "end": dates[660]}
    overlap = {"start": dates[590], "end": dates[600]}
    config = SHORT.model_copy(
        update={"window_sessions": 60, "stressed_windows": tuple(
            type(VAR.stressed_windows[0])(**w) for w in (window, overlap, later)
        )}
    )  # fmt: skip
    history = filter_history(world.returns, dates, config)
    got = scenarios(history, world.exposures, snapshot_of(world, 620), config)
    # rows 100 to 139, then 561 to 620; the overlap counts once, the later one is unknown
    rows = np.concatenate([np.arange(100, 140), np.arange(561, 621)])
    np.testing.assert_array_equal(got.plain_factor[:, 0], world.returns.country[rows])
    assert got.run.tolist() == [0] * 40 + [1] * 60
    # five-day sums stay within each of the two stretches
    report = value_at_risk(got, snapshot_of(world, 620), np.ones(200) / 200, config)
    assert report.sessions == 100
    alone = replace(got, run=np.zeros(100, dtype=int))
    assert value_at_risk(
        alone, snapshot_of(world, 620), np.ones(200) / 200, config
    ).long_var != pytest.approx(report.long_var, rel=1e-6)
    with pytest.raises(ValueError, match="50 are needed"):
        scenarios(history, world.exposures, snapshot_of(world, 60), config)
    with pytest.raises(ValueError, match="699 dates"):
        filter_history(world.returns, dates[1:], config)


@pytest.mark.pitfall("P1")
def test_later_days_change_nothing() -> None:
    world, dates = make_world(420, 0.35), days(420)
    weights = np.random.default_rng(2).standard_normal(200) / 100

    def report(rows: int) -> object:
        r = world.returns
        cut = FactorReturns(*(getattr(r, f)[:rows] for f in r.__dataclass_fields__))
        snap = snapshot_of(world, 399)
        sample = scenarios(filter_history(cut, dates[:rows], SHORT), world.exposures, snap, SHORT)
        return value_at_risk(sample, snap, weights, SHORT)

    assert report(420) == report(400)


def test_factors_move_with_today_and_names_with_the_model() -> None:
    world, dates = make_world(500, 0.7), days(500)
    rng = np.random.default_rng(3)
    snap = snapshot_of(world, 450, rng.uniform(0.01, 0.03, 200) ** 2)
    history = filter_history(world.returns, dates, SHORT)
    got = scenarios(history, world.exposures, snap, SHORT)
    r, z = world.returns.country, ewma_volatility(world.returns.country[:, None], 0.94, 20)[:, 0]
    np.testing.assert_allclose(got.factor[:, 0], (r[:500] / z[:500])[151:451] * z[451])
    moves = world.returns.columns(slice(151, 451), np.arange(6))
    np.testing.assert_array_equal(got.plain_factor, moves)
    # the specific shocks keep their shape and get the specific risk of the model
    np.testing.assert_allclose((got.specific**2).mean(axis=0), snap.specific_variance)
    own = (
        world.returns.specific[151:451, 5]
        / ewma_volatility(world.returns.specific[:, 5:6], 0.94, 20)[151:451, 0]
    )
    assert np.corrcoef(got.specific[:, 5], own)[0, 1] == pytest.approx(1)


def test_a_new_listing_keeps_its_risk() -> None:
    """It has returns for 30 days only. The other days get the shocks of other names."""
    world, dates = make_world(500, 0.0), days(500)
    specific = world.returns.specific.copy()
    specific[:470, 7] = np.nan
    snap = snapshot_of(world, 499)
    young = filter_history(replace(world.returns, specific=specific), dates, SHORT)
    book = np.zeros(200)
    book[7] = 0.05
    old = filter_history(world.returns, dates, SHORT)
    a, b = (
        value_at_risk(scenarios(h, world.exposures, snap, SHORT), snap, book, SHORT)
        for h in (young, old)
    )
    assert a.var == pytest.approx(b.var, rel=0.15)
    assert a.plain_var == pytest.approx(b.plain_var, rel=0.25)
    # names with a history are left as they are
    np.testing.assert_array_equal(
        np.delete(young.specific_shock, 7, axis=1), np.delete(old.specific_shock, 7, axis=1)
    )


def test_an_industry_that_comes_late_or_was_away() -> None:
    """Two industries got their first shares on day 600, two had none for two years before it, and
    one gets its first one today. All of them move like an industry, and not like nothing or like
    a thousand."""
    world, dates = make_world(900, 0.0), days(900)
    estimation, sector = world.exposures.estimation.copy(), world.exposures.sector[0]
    estimation[:600, sector >= 4] = False
    estimation[100:600, (sector == 2) | (sector == 3)] = False
    returns = factor_returns(replace(world.exposures, estimation=estimation), 5.0)
    assert not returns.group[1:600, 4:6].any()
    assert not returns.group[101:600, 2:4].any()

    config, snap = SHORT.model_copy(update={"window_sessions": 500}), snapshot_of(world, 899)
    history = filter_history(returns, dates, config)
    whole = filter_history(world.returns, dates, config)
    got, always = (scenarios(one, world.exposures, snap, config) for one in (history, whole))
    assert np.isfinite(got.factor).all()
    np.testing.assert_allclose(got.factor.std(axis=0), always.factor.std(axis=0), rtol=0.15)
    known, late = [1, 2, 3, 4, 8, 9], history.factor_volatility  # four industries, their two groups
    own = ewma_volatility(returns.group[601:, 4:6], config.decay, config.min_observations)
    np.testing.assert_allclose(late[621:, 5:7], own[20:])
    np.testing.assert_array_equal(late[620, 5:7], np.full(2, np.median(late[620, known])))
    book = np.where(sector == 4, 1.0, 0.0) / (sector == 4).sum()
    a, b = (value_at_risk(one, snap, book, config).var for one in (got, always))
    assert a == pytest.approx(b, rel=0.1)

    estimation[:899, sector >= 4] = False
    returns = factor_returns(replace(world.exposures, estimation=estimation), 5.0)
    new = filter_history(returns, dates, config).factor_volatility[900]
    assert new[5] == new[6] == np.median(new[known])


def test_a_market_of_one_industry() -> None:
    """It is the market, and moves by nothing against it."""
    world = late(make_world(600, 0.0), 600, 1, 2, 3, 4, 5)
    snap = next(snapshots(world.exposures, world.returns, FAST, first=599))
    assert snap.factors == ("COUNTRY", "SECTOR_0", "A", "B", "C")
    sample = scenarios(
        filter_history(world.returns, days(600), SHORT), world.exposures, snap, SHORT
    )
    assert not sample.factor[:, 1].any()
    book = np.full(len(snap.names), 1 / len(snap.names))
    expected = float(snap.volatility(book)) * stats.norm.ppf(0.99)
    assert value_at_risk(sample, snap, book, SHORT).var == pytest.approx(expected, rel=0.25)


# ------------------------------------------------------------------------------ measures


def test_every_pairing_counts_once() -> None:
    rng = np.random.default_rng(4)
    for ties in (False, True):
        a, b = rng.standard_normal(37), rng.standard_t(3, 23)
        if ties:
            a, b = np.round(a), np.round(b)
        for share in (0.01, 0.025, 0.3):
            pairs = np.sort((a[:, None] + b).ravel())
            wanted = share * len(pairs)
            whole = math.ceil(wanted - 1e-9)
            quantile = pairs[whole - 1]
            mean = (pairs[: whole - 1].sum() + (wanted - whole + 1) * quantile) / wanted
            got = tail(a, b, share)
            assert got == pytest.approx((-quantile, -mean), abs=1e-9)
    assert tail(np.arange(100.0), np.zeros(1), 0.05) == pytest.approx((-4, -2))


def sample_of(factor: np.ndarray, specific: np.ndarray) -> Scenarios:
    run = np.zeros(len(factor), dtype=int)
    return Scenarios(factor, specific, factor * 0.5, specific * 0.5, run)


def one_factor(names: int) -> Snapshot:
    return Snapshot(
        0, np.arange(names), tuple(range(names)), ("COUNTRY",), np.ones((names, 1)),
        np.array([[0.01**2]]), np.full(names, 0.02**2), 1.0, 1.0,
    )  # fmt: skip


def test_normal_shocks_give_the_normal_answers() -> None:
    grid = stats.norm.ppf((np.arange(4000) + 0.5) / 4000)
    rng = np.random.default_rng(5)
    sample = sample_of(0.01 * rng.permutation(grid)[:, None], 0.02 * rng.permutation(grid)[:, None])
    got = value_at_risk(sample, one_factor(1), np.ones(1), VAR)
    sigma = math.hypot(0.01, 0.02)
    assert got.var == pytest.approx(2.326 * sigma, rel=0.01)
    assert got.cvar == pytest.approx(2.338 * sigma, rel=0.01)
    assert got.long_var == pytest.approx(math.sqrt(5) * 2.326 * sigma, rel=0.06)
    assert got.long_cvar == pytest.approx(math.sqrt(5) * 2.338 * sigma, rel=0.06)
    assert got.plain_var == pytest.approx(got.var / 2, rel=0.08)  # built half as wide
    assert got.plain_cvar == pytest.approx(got.cvar / 2, rel=0.08)
    assert got.parametric_var == pytest.approx(2.326 * sigma, rel=0.01)


def test_cornish_fisher() -> None:
    assert cornish_fisher(-2.326, 0.0, 0.0) == -2.326
    # a gamma distribution: skew 2 / sqrt(k), excess kurtosis 6 / k
    for k in (30, 100):
        law = stats.gamma(k)
        want = (law.ppf(0.01) - law.mean()) / law.std()
        got = cornish_fisher(stats.norm.ppf(0.01), 2 / math.sqrt(k), 6 / k)
        assert got == pytest.approx(want, abs=0.01)
    assert math.isnan(cornish_fisher(-2.326, 0.0, 9.0))  # falls around the middle
    assert math.isnan(cornish_fisher(-2.326, 2.5, 1.0))


# ------------------------------------------------------------------------------ backtest


def hits(sessions: int, where: list[int]) -> tuple[np.ndarray, np.ndarray]:
    returns = np.zeros(sessions)
    returns[where] = -0.02
    return returns, np.full(sessions, 0.013)


def test_the_two_tests_against_their_formulas() -> None:
    spread = [10, 60, 61, 130, 200, 201, 202, 240]
    got = backtest_var(*hits(250, spread), VAR)
    n, x = 250, 8
    kupiec = -2 * math.log((0.99 ** (n - x) * 0.01**x) / ((1 - x / n) ** (n - x) * (x / n) ** x))
    assert got.kupiec_p == pytest.approx(stats.chi2.sf(kupiec, 1))
    n01, n11, n10 = 5, 3, 5
    n00 = 249 - n01 - n11 - n10
    p0, p1, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / 249
    top = (1 - p) ** (n00 + n10) * p ** (n01 + n11)
    each = (1 - p0) ** n00 * p0**n01 * (1 - p1) ** n10 * p1**n11
    independence = -2 * math.log(top / each)
    assert got.independence_p == pytest.approx(stats.chi2.sf(independence, 1))
    assert got.coverage_p == pytest.approx(stats.chi2.sf(kupiec + independence, 2))
    assert (got.sessions, got.exceptions) == (250, 8)
    # none at all is too few: 2 x 250 x ln(1 / 0.99) = 5.03
    none = backtest_var(*hits(250, []), VAR)
    assert none.kupiec_p == pytest.approx(stats.chi2.sf(5.0252, 1), abs=1e-5)
    assert none.independence_p == 1.0
    # a loss equal to the VaR is not an exception
    assert backtest_var(np.full(250, -0.013), np.full(250, 0.013), VAR).exceptions == 0
    with pytest.raises(ValueError, match="finite"):
        backtest_var(np.array([0.0, np.nan]), np.ones(2), VAR)
    with pytest.raises(ValueError, match="same length"):
        backtest_var(np.zeros(3), np.ones(2), VAR)


@pytest.mark.parametrize(
    ("count", "light"), [(0, "green"), (4, "green"), (5, "amber"), (9, "amber"), (10, "red")]
)
def test_the_light_counts_the_last_250_sessions(count: int, light: str) -> None:
    old = list(range(0, 200, 10))
    recent = [500 + 20 * i for i in range(count)]
    got = backtest_var(*hits(750, old + recent), VAR)
    assert (got.light, got.exceptions) == (light, 20 + count)


def test_t15_three_years_of_a_book_when_volatility_swings() -> None:
    """Volatility moves between a third and three times its middle. The filtered VaR is
    exceeded as often as it says, in calm and in turbulent times; without the filter only
    in turbulent ones."""
    sessions, names = 1280, 40
    rng = np.random.default_rng(6)
    level = np.exp(1.1 * np.sin(np.arange(sessions) / 60))[:, None]
    shock = [rng.standard_t(6, (sessions, k)) / math.sqrt(1.5) for k in (3, names)]
    factor, own = 0.006 * level * shock[0], 0.015 * level * shock[1]
    world = make_world(2, 0.0)
    exposures = replace(
        world.exposures, styles=("A", "B"), group=np.zeros((sessions, names), dtype=np.int64)
    )
    nothing = np.zeros(sessions)
    returns = FactorReturns(
        factor[:, 0], np.zeros((sessions, 1)) + 1e-9 * shock[0][:, :1], factor[:, 1:],
        factor[:, 1:], own, nothing, nothing, np.ones((sessions, 1), dtype=bool),
    )  # fmt: skip
    config = SHORT.model_copy(update={"window_sessions": 500})
    history = filter_history(returns, days(sessions), config)
    x = np.column_stack([np.ones(names), np.zeros(names), rng.standard_normal((names, 2))])
    books = rng.standard_normal((3, names)) / names
    books[1] += 0.5 / names
    fast = ewma_volatility(own, 0.94, 20)
    rows = np.arange(sessions - 751, sessions - 1)
    measured = np.empty((len(rows), len(books), 2))
    for i, row in enumerate(rows):
        snap = Snapshot(
            int(row), np.arange(names), tuple(range(names)), ("COUNTRY", "SECTOR_0", "A", "B"),
            x, np.eye(4) * 1e-4, fast[row + 1] ** 2, 1.0, 1.0,
        )  # fmt: skip
        sample = scenarios(history, exposures, snap, config)
        for j, book in enumerate(books):
            report = value_at_risk(sample, snap, book, config)
            measured[i, j] = report.var, report.plain_var
    moves = np.column_stack([factor[:, 0], np.zeros(sessions), factor[:, 1:]])
    realised = (moves[rows + 1] @ x.T + own[rows + 1]) @ books.T
    for j in range(len(books)):
        got = backtest_var(realised[:, j], measured[:, j, 0], VAR)
        assert got.sessions == 750
        assert got.kupiec_p > 0.05
        assert got.independence_p > 0.05
    # share of the exceptions that fall into the turbulent half of the days
    wild = level[rows + 1, 0] > np.median(level[rows + 1, 0])
    exceptions = realised[:, :, None] < -measured
    share = exceptions[wild].sum(axis=(0, 1)) / exceptions.sum(axis=(0, 1))
    assert 0.35 < share[0] < 0.65
    assert share[1] == 1.0


# -------------------------------------------------------------------------------- config


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("start: 2008-01-01, end: 2009-03-31", "start: 2009-04-01, end: 2009-03-31", "start"),
        ("amber_above: 4", "amber_above: 9", "amber_above"),
        ("{id: S2,", "{id: S1,", "unique"),
        ("index_move: -0.10", "index_move: 0.10", "index_move"),
    ],
)
def test_wrong_settings_are_refused(tmp_path, old: str, new: str, message: str) -> None:  # type: ignore[no-untyped-def]
    text = (CONFIG_DIR / "scenarios.yaml").read_text()
    assert old in text
    (tmp_path / "scenarios.yaml").write_text(text.replace(old, new))
    with pytest.raises(ConfigError, match=message):
        load_scenarios(tmp_path)
