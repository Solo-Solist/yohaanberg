"""Risk model BT-IND1 (P3-08): the regression and its constraint, exposures against their
definitions, the covariance adjustments, specific risk, no use of later data, and the
acceptance: bias statistics of test portfolios within the band out of sample."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.eval.pitfalls import audit_causal_features
from bt.factors.price_volume import NO_SECTOR, PricePanel
from bt.risk import covariance as cv
from bt.risk import exposures as ex
from bt.risk import validation as va
from bt.risk.factor_returns import FactorReturns, factor_returns, fit_day
from bt.risk.model import Snapshot, snapshots
from bt.risk.model_config import RiskModelConfig, load_risk_model
from tests.conftest import CONFIG_DIR
from tests.unit.signals.member_fixtures import weekdays

SPEC = load_risk_model(CONFIG_DIR)
FAST = SPEC.model_copy(
    update={"eigenfactor": SPEC.eigenfactor.model_copy(update={"simulations": 50})}
)
COV = SPEC.covariance["short"]


# -------------------------------------------------------------------------------- config


def test_config_is_the_spec() -> None:
    assert (COV.volatility_half_life, COV.correlation_half_life, COV.vra_half_life) == (84, 504, 42)
    assert (COV.volatility_lags, COV.correlation_lags) == (5, 2)
    long = SPEC.covariance["long"]
    assert (long.volatility_half_life, long.vra_half_life) == (252, 168)
    assert SPEC.eigenfactor.simulations == 1000
    u = SPEC.universe
    assert (u.min_history_sessions, u.min_price, u.min_adv_inr) == (120, 10.0, 5e6)
    assert (u.estimation_names, u.min_traded_share) == (500, 0.9)
    assert [s.name for s in SPEC.active_styles] == [
        "BETA",
        "SIZE",
        "NLSIZE",
        "MOMENTUM",
        "STREV",
        "RESVOL",
        "LIQUIDITY",
    ]
    assert [s.name for s in SPEC.styles if s.candidate] == ["FII", "INR", "CRUDE"]
    base = SPEC.model_dump()
    first, *rest = base["styles"]
    for styles, message in (
        ((*rest, first), "not listed before"),
        ((first, *base["styles"]), "listed twice"),
        ((first,), "SIZE"),
        (({**first, "descriptors": {"BETA": 0.5}}, *rest), "sum to 1"),
    ):
        with pytest.raises(ValidationError, match=message):
            RiskModelConfig.model_validate({**base, "styles": tuple(styles)})


# ---------------------------------------------------------------------------- regression


def test_regression_is_constrained_least_squares() -> None:
    rng = np.random.default_rng(0)
    n = 200
    group = rng.integers(0, 6, n) * 2
    style = rng.standard_normal((n, 3))
    cap = np.exp(rng.normal(10, 1.5, n))
    returns = rng.normal(0, 0.02, n)
    got = fit_day(returns, group, style, cap)
    # the same problem by Lagrange multipliers
    code = group // 2
    x = np.column_stack([np.ones(n), np.eye(6)[code], style])
    w = np.sqrt(cap)
    limit = np.zeros((1, 10))
    limit[0, 1:7] = np.bincount(code, weights=cap) / cap.sum()
    system = np.block([[x.T @ (x * w[:, None]), limit.T], [limit, np.zeros((1, 1))]])
    solved = np.linalg.solve(system, np.append(x.T @ (w * returns), 0.0))[:10]
    np.testing.assert_allclose(
        np.concatenate([[got.country], got.industry, got.style]), solved, atol=1e-10
    )
    assert abs(got.industry_cap @ got.industry) < 1e-15
    # factor-mimicking portfolios: their return is the factor return, and each style's
    # has exposure 1 to itself and 0 to everything else
    np.testing.assert_allclose(got.mimicking @ returns, solved, atol=1e-12)
    np.testing.assert_allclose(got.mimicking[7:] @ x, np.eye(10)[7:], atol=1e-10)
    with pytest.raises(ValueError, match="cannot carry"):
        fit_day(returns[:5], group[:5], style[:5], cap[:5])


def test_industry_merge() -> None:
    rules = SPEC.universe
    sector = np.repeat([0, 1, 2, 3], [20, 5, 12, 9])
    cap = np.ones(46)
    cap[25] = 1e6  # sector 2 is one giant: effective number near 1
    got = ex.merge_industries(sector, cap, np.array([0, 0, 1, 1, 2]), rules)
    # 0 and 3 stand alone; 1 is too small, 2 too concentrated, 4 is empty
    assert got.tolist() == [0, 5, 6, 3, 7]


# ----------------------------------------------------------------------------- exposures


class Market:
    """Prices of 160 names driven by the market, six sectors and own noise."""

    ROWS, NAMES = 620, 160

    def __init__(self) -> None:
        rng = np.random.default_rng(1)
        t, n = self.ROWS, self.NAMES
        days = weekdays(t + 1, dt.date(2015, 1, 1))
        sector = np.arange(n) % 6
        beta = rng.uniform(0.6, 1.4, n)
        sd = rng.uniform(0.010, 0.025, n)
        market = rng.normal(0.0004, 0.01, t)
        self.sector_returns = rng.normal(0, 0.006, (t, 6))
        returns = (
            market[:, None] * beta
            + self.sector_returns[:, sector]
            + sd * rng.standard_normal((t, n))
        )
        close = 200 * np.cumprod(1 + returns, axis=0)
        close[:250, 0] = np.nan  # lists on row 250
        close[400:404, 1] = np.nan  # four days without a trade
        shares = np.exp(rng.normal(17, 1.0, n))
        mcap = np.where(np.isfinite(close), close, 200.0) * shares
        codes = np.tile(sector, (t, 1))
        codes[:, 5] = NO_SECTOR
        self.panel = PricePanel(
            tuple(days[:t]),
            tuple(range(1, n + 1)),
            close,
            mcap * rng.uniform(0.01, 0.1, (t, n)),
            np.full((t, n), 50.0),
            mcap,
            codes,
            np.isfinite(close),
            market,
            market,
            np.full(t, 0.0002),
            days[t],
        )
        raw = close.copy()
        raw[:, 2] = 5.0  # a penny stock
        self.inputs = ex.RiskInputs(self.panel, raw, np.array([0, 0, 1, 1, 2, 2]))


@pytest.fixture(scope="module")
def market() -> Market:
    return Market()


@pytest.fixture(scope="module")
def exposures(market: Market) -> ex.Exposures:
    return ex.build_exposures(market.inputs, SPEC)


def test_universes(market: Market, exposures: ex.Exposures) -> None:
    assert not exposures.coverage[:120].any()
    assert not exposures.coverage[:, 2].any()  # below Rs 10
    assert not exposures.coverage[:370, 0].any()
    assert exposures.coverage[371:, 0].all()
    assert exposures.estimation.sum(axis=1).max() == market.NAMES - 1
    few = SPEC.model_copy(
        update={"universe": SPEC.universe.model_copy(update={"estimation_names": 40})}
    )
    excluded = np.zeros(market.panel.close.shape, dtype=bool)
    biggest = int(market.panel.mcap[500, 3:].argmax()) + 3
    excluded[:, biggest] = True
    returns = exposures.returns
    cover, estimation = ex.universes(
        replace(market.inputs, excluded=excluded), returns, few.universe
    )
    assert estimation[500].sum() == 40
    assert cover[500, biggest]
    assert not estimation[500, biggest]
    inside = market.panel.mcap[500, estimation[500]]
    outside = market.panel.mcap[500, cover[500] & ~estimation[500] & ~excluded[500]]
    assert inside.min() > outside.max()


def test_descriptors_by_definition(market: Market, exposures: ex.Exposures) -> None:
    panel, returns = market.panel, exposures.returns
    index = ex.market_return(returns, panel.mcap, exposures.estimation)
    got = ex.price_descriptors(panel, returns, index, 0.4)
    t, i = 600, 7
    year = slice(t - 251, t + 1)
    y, x = returns[year, i], index[year]
    w = 0.5 ** (np.arange(251, -1, -1) / 63)
    my, mx = np.average(y, weights=w), np.average(x, weights=w)
    beta = np.average((x - mx) * (y - my), weights=w) / np.average((x - mx) ** 2, weights=w)
    assert got["BETA"][t, i] == pytest.approx(beta)
    residual = y - my - beta * (x - mx)
    assert got["HSIGMA"][t, i] == pytest.approx(math.sqrt(np.average(residual**2, weights=w)))
    log = np.log1p(returns[:, i])
    w = 0.5 ** (np.arange(230, -1, -1) / 126)
    assert got["RSTR"][t, i] == pytest.approx(w @ log[t - 250 : t - 19])
    assert got["STREV"][t, i] == pytest.approx(log[t - 20 : t + 1].sum())
    sums = [log[t - 21 * k + 1 : t + 1].sum() for k in range(1, 13)]
    assert got["CMRA"][t, i] == pytest.approx(max(sums) - min(sums))
    turnover = panel.traded_value[:, i] / panel.mcap[:, i]
    assert got["STOQ"][t, i] == pytest.approx(math.log(turnover[t - 62 : t + 1].sum() / 3))
    assert np.isnan(got["BETA"][300, 0])  # 50 sessions of history


def test_style_exposures(market: Market, exposures: ex.Exposures) -> None:
    t = 600
    inside, cap = exposures.estimation[t], exposures.cap[t]
    style = exposures.style[t, inside]
    np.testing.assert_allclose(np.average(style, axis=0, weights=cap[inside]), 0, atol=1e-12)
    np.testing.assert_allclose(style.std(axis=0), 1)
    column = {name: k for k, name in enumerate(exposures.styles)}

    def product(a: str, b: str) -> float:
        return float(np.average(style[:, column[a]] * style[:, column[b]], weights=cap[inside]))

    # clipping after the orthogonalisation leaves a trace
    assert abs(product("NLSIZE", "SIZE")) < 0.05
    assert abs(product("RESVOL", "BETA")) < 0.05
    assert abs(product("LIQUIDITY", "SIZE")) < 0.05
    assert np.isnan(exposures.style[t, 2]).all()  # not covered
    assert np.isfinite(exposures.style[exposures.modelled]).all()
    # the name without a sector stands in a group of its own macro-sector: no estimation
    # name but itself is there
    assert exposures.group[t, 5] == exposures.sectors + 3
    absent = SPEC.model_copy(
        update={
            "styles": tuple(
                s.model_copy(update={"pending": False}) if s.name == "VALUE" else s
                for s in SPEC.styles
            )
        }
    )
    with pytest.raises(ValueError, match="BTOP"):
        ex.build_exposures(market.inputs, absent)


def test_missing_descriptor_is_filled_and_errors_removed() -> None:
    rng = np.random.default_rng(2)
    n = 300  # one value of n names cannot be more than sqrt(n - 1) sd out
    cap = np.exp(rng.normal(10, 1, n))
    names = np.ones(n, dtype=bool)
    config = SPEC.model_copy(
        update={
            "styles": (
                SPEC.styles[1],
                SPEC.styles[7].model_copy(update={"pending": False}),
            )
        }
    )
    size = np.log(cap)
    value = -0.8 * (size - size.mean()) / size.std() + 0.05 * rng.standard_normal(n)
    broken = value.copy()
    broken[3] = np.nan
    broken[4] = 1e6
    raw = {"LNCAP": size, "BTOP": broken}
    got = ex.style_exposures_of_day(raw, names, names, np.arange(n) % 2, cap, config)
    clean = ex.style_exposures_of_day(
        {"LNCAP": size, "BTOP": value}, names, names, np.arange(n) % 2, cap, config
    )
    np.testing.assert_allclose(got[:, 1], clean[:, 1], atol=0.25)


@pytest.mark.pitfall("P1")
def test_p1_the_model_does_not_need_later_days(market: Market) -> None:
    """T13: a past date rebuilt from the data as it stood gives the same exposures and
    forecasts bit for bit."""
    weights = np.random.default_rng(3).standard_normal(market.NAMES)
    fast = FAST.model_copy(
        update={"eigenfactor": FAST.eigenfactor.model_copy(update={"simulations": 5})}
    )

    def compute(n: int) -> dict[str, np.ndarray]:
        exposures = ex.build_exposures(market.inputs.first(n), fast)
        returns = factor_returns(exposures, 5.0)
        risk = np.full(n, np.nan)
        for s in snapshots(exposures, returns, fast):
            risk[s.row] = s.variance(weights[s.names])
        return {"style": exposures.style, "country": returns.country, "risk": risk}

    full = compute(market.ROWS)
    assert np.isfinite(full["risk"]).sum() > 200
    assert audit_causal_features(compute, market.ROWS, samples=2, shortest=450) == []


def test_factor_returns_of_the_market(market: Market, exposures: ex.Exposures) -> None:
    got = factor_returns(exposures, 5.0)
    valid = np.isfinite(got.country)
    assert np.flatnonzero(valid)[0] in (120, 121)
    assert np.abs(got.constraint[valid]).max() < 1e-10  # T10
    index = ex.market_return(exposures.returns, market.panel.mcap, exposures.estimation)
    assert np.corrcoef(got.country[valid], index[valid])[0, 1] > 0.98
    relative = market.sector_returns - market.sector_returns.mean(axis=1, keepdims=True)
    for s in range(6):
        assert np.corrcoef(got.group[valid, s], relative[valid, s])[0, 1] > 0.7
    assert np.isfinite(got.group[valid]).all()
    # specific returns and factors add up to the raw return
    t, before = 500, 499
    names = np.isfinite(got.specific[t])
    rebuilt = (
        got.country[t]
        + got.group[t, exposures.group[before, names]]
        + exposures.style[before, names] @ got.style[t]
        + got.specific[t, names]
    )
    np.testing.assert_allclose(rebuilt, exposures.returns[t, names], atol=1e-12)


# ---------------------------------------------------------------------------- covariance


def test_newey_west_against_a_loop() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((60, 3))
    w = 0.5 ** (np.arange(59, -1, -1) / 20)
    w /= w.sum()
    z = x - w @ x
    expected = np.zeros((3, 3))
    for t in range(60):
        expected += w[t] * np.outer(z[t], z[t])
        for lag in (1, 2):
            if t >= lag:
                cross = w[t] * np.outer(z[t - lag], z[t])
                expected += (1 - lag / 3) * (cross + cross.T)
    np.testing.assert_allclose(cv.newey_west_covariance(x, 20, 2), expected)


def test_covariance_splits_volatility_and_correlation() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1000, 4)) @ np.diag([1.0, 2.0, 3.0, 4.0])
    x[:, 1] += x[:, 0]
    x[800:] *= 2  # the short half-life sees the change, the correlation does not care
    got = cv.raw_covariance(x, COV)
    np.testing.assert_allclose(got, got.T)
    fast = np.sqrt(np.diagonal(cv.newey_west_covariance(x, 84, 5)))
    np.testing.assert_allclose(np.sqrt(np.diagonal(got)), fast)
    assert got[0, 1] / (fast[0] * fast[1]) == pytest.approx(1 / math.sqrt(5), abs=0.1)


def test_eigenfactor_adjustment_removes_the_bias() -> None:
    """The smallest eigenfactors of an estimated covariance look safer than they are. On
    fresh samples from a known covariance the adjustment moves their bias towards 1."""
    rng = np.random.default_rng(6)
    k, days = 20, 500
    root = rng.standard_normal((k, k)) * 0.3 + np.diag(np.linspace(1, 3, k))
    truth = root @ root.T
    eigenfactor = SPEC.eigenfactor.model_copy(update={"simulations": 200})
    plain = COV.model_copy(update={"volatility_lags": 0, "correlation_lags": 0})
    before, after = [], []
    for trial in range(12):
        estimate = cv.raw_covariance(rng.standard_normal((days, k)) @ root.T, plain)
        bias = cv.eigen_bias(estimate, days, plain, eigenfactor, trial)
        assert bias[0] > 1.05
        assert bias[0] > bias[-1]
        adjusted = cv.adjust_eigenfactors(estimate, bias, 1.0)
        values, vectors = cv.eigen(estimate)
        real = np.diagonal(vectors.T @ truth @ vectors)
        before.append(real[:5] / values[:5])
        after.append(real[:5] / np.diagonal(vectors.T @ adjusted @ vectors)[:5])
    assert np.mean(before) > 1.2
    assert abs(np.mean(after) - 1) < 0.5 * abs(np.mean(before) - 1)
    np.testing.assert_allclose(
        cv.adjust_eigenfactors(truth, np.full(k, 1.3), 0.0), truth, rtol=1e-8
    )


def test_regime_multiplier() -> None:
    assert cv.regime_multiplier(np.full(41, 4.0), 42, 42) == 1.0
    assert cv.regime_multiplier(np.full(42, 4.0), 42, 42) == pytest.approx(4.0)
    turned = np.concatenate([np.full(400, 1.0), np.full(42, 3.0)])
    assert cv.regime_multiplier(turned, 42, 42) == pytest.approx(2.0, abs=0.01)


# ------------------------------------------------------------------------- specific risk


def test_shrinkage_to_the_size_group() -> None:
    """T12: a name at the mean of its group does not move, intensities lie in [0, 1]."""
    rng = np.random.default_rng(7)
    cap = np.exp(rng.normal(10, 1, 200))
    sigma = rng.uniform(0.01, 0.04, 200)
    group = np.argsort(np.argsort(cap)) // 20
    own = np.flatnonzero(group == 4)
    others = own[1:]
    sigma[own[0]] = np.average(sigma[others], weights=cap[others])
    got = cv.shrink_to_size_group(sigma, cap, 10, 0.1)
    assert got.volatility[own[0]] == pytest.approx(sigma[own[0]], rel=1e-12)
    assert ((got.intensity >= 0) & (got.intensity <= 1)).all()
    mean = np.average(sigma[own], weights=cap[own])
    away = np.abs(sigma[own] - mean)
    v = 0.1 * away / (sigma[own].std() + 0.1 * away)
    np.testing.assert_allclose(got.volatility[own], v * mean + (1 - v) * sigma[own])
    flat = cv.shrink_to_size_group(np.full(30, 0.02), cap[:30], 10, 0.1)
    np.testing.assert_allclose(flat.volatility, 0.02)


def test_quartiles() -> None:
    u = np.random.default_rng(14).standard_normal((101, 6))
    u[:37, 2] = np.nan
    u[::3, 4] = np.nan
    got = cv._quartiles(u, np.isfinite(u).sum(axis=0))
    np.testing.assert_allclose(np.array(got), np.nanpercentile(u, [25, 75], axis=0))


def test_specific_risk_of_short_and_long_histories() -> None:
    rng = np.random.default_rng(8)
    n = 300
    cap = np.exp(rng.normal(10, 1, n))
    trait = rng.standard_normal(n)
    truth = 0.02 * np.exp(0.4 * trait)
    u = truth * rng.standard_normal((800, n))
    u[:770, 0] = np.nan  # 30 returns: the structural model alone
    u[:, 1] = np.nan  # none at all
    u[770:, 0] *= 3  # what they say is not believed
    design = np.column_stack([np.ones(n), trait])
    own, count, ratio = cv.specific_volatility(u, 84, SPEC.specific)
    assert count[:3].tolist() == [30, 0, 800]
    np.testing.assert_allclose(ratio[2:], 1, atol=0.15)
    assert np.isnan(own[1])
    weight = cv.blend_weight(
        np.array([60, 120, 180, 800, 800]), np.array([1, 1, 1, 0.9, 2.0]), SPEC.specific
    )
    np.testing.assert_allclose(weight, [0, 0.5, 1, 1, math.exp(-1)])
    got = cv.specific_risk(u, design, cap, 84, SPEC.specific)
    np.testing.assert_allclose(got[:2], truth[:2], rtol=0.25)
    assert np.abs(got[2:] / truth[2:] - 1).mean() < 0.12
    # serial correlation raises the forecast
    smooth = u[1:, 2:] + 0.4 * u[:-1, 2:]
    raised, _, _ = cv.specific_volatility(smooth, 84, SPEC.specific)
    plain, _, _ = cv.specific_volatility(smooth, 84, SPEC.specific.model_copy(update={"lags": 0}))
    expected = math.sqrt(1 + 2 * 5 / 6 * 0.4 / 1.16)
    assert np.median(raised / plain) == pytest.approx(expected, abs=0.05)


# ---------------------------------------------------------------- acceptance: bias statistics


@dataclass(frozen=True)
class World:
    """200 names, 6 industries, 3 slowly moving styles, fat-tailed returns whose
    volatility can swing."""

    exposures: ex.Exposures
    returns: FactorReturns


def make_world(sessions: int, swing: float) -> World:
    """``swing``: how far the log volatility moves up and down."""
    rng = np.random.default_rng(9)
    t, n, k = sessions, 200, 3
    sector = np.arange(n) % 6
    cap = np.tile(np.exp(rng.normal(10, 1.0, n)), (t, 1))
    style = np.empty((t, n, k))
    style[0] = rng.standard_normal((n, k))
    keep = 0.998
    for row in range(1, t):
        style[row] = keep * style[row - 1] + math.sqrt(1 - keep**2) * rng.standard_normal((n, k))
    level = np.exp(swing * np.sin(np.arange(t) / 90))[:, None]

    def shock(*shape: int) -> np.ndarray:
        return rng.standard_t(8, shape) / math.sqrt(8 / 6)

    own = rng.uniform(0.012, 0.028, n)
    returns = np.full((t, n), np.nan)
    country = 0.010 * level * shock(t, 1)
    industry = 0.005 * level * shock(t, 6)
    payoff = 0.003 * level * shock(t, k)
    returns[1:] = (
        country[1:]
        + industry[1:, sector]
        + (style[:-1] * payoff[1:, None, :]).sum(axis=2)
        + own * (level * shock(t, n))[1:]
    )
    yes = np.ones((t, n), dtype=bool)
    macro = np.array([0, 0, 1, 1, 2, 2, 3])
    exposures = ex.Exposures(
        tuple(range(n)),
        ("A", "B", "C"),
        style,
        np.tile(sector, (t, 1)),
        macro,
        np.tile(sector, (t, 1)),
        np.tile(np.array([0, 1, 2, 3, 4, 5, 10]), (t, 1)),
        cap,
        returns,
        yes,
        yes,
    )
    return World(exposures, factor_returns(exposures, 5.0))


@pytest.fixture(scope="module")
def world() -> World:
    return make_world(1100, 0.35)


@pytest.fixture(scope="module")
def forecasts(world: World) -> list[Snapshot]:
    return list(snapshots(world.exposures, world.returns, FAST, first=340))[:-1]


def bias_of_books(world: World, forecasts: list[Snapshot]) -> dict[str, va.BiasReport]:
    """100 random long-short portfolios; the minimum-variance portfolio; the factor
    returns against the factor volatilities; and the factor-mimicking portfolios against
    their full forecast."""
    fixed = va.random_long_short(100, 200, np.random.default_rng(10))
    realised: dict[str, list[np.ndarray]] = {}
    predicted: dict[str, list[np.ndarray]] = {}
    for s in forecasts:
        returns = world.exposures.returns[s.row + 1]
        day = fit_day(
            returns,
            world.exposures.group[s.row],
            world.exposures.style[s.row],
            world.exposures.cap[s.row],
        )
        for name, books in (
            ("random", fixed),
            ("minimum variance", va.minimum_variance(s)[None]),
            ("mimicking", day.mimicking),
        ):
            realised.setdefault(name, []).append(books @ returns)
            predicted.setdefault(name, []).append(s.volatility(books))
        realised.setdefault("factors", []).append(day.mimicking @ returns)
        predicted.setdefault("factors", []).append(np.sqrt(np.diagonal(s.factor_covariance)))
    return {
        name: va.bias_report(np.array(r), np.array(predicted[name]), SPEC.validation)
        for name, r in realised.items()
    }


def test_t11_bias_statistics_are_in_the_band(world: World, forecasts: list[Snapshot]) -> None:
    """Acceptance (spec 07 T11): three years out of sample, while volatility doubles and
    falls back."""
    assert len(forecasts) >= 756
    got = bias_of_books(world, forecasts)
    assert got["random"].band == (0.91, 1.09)
    assert got["random"].share_in_band >= 0.80
    assert got["factors"].share_in_band >= 0.80
    assert got["minimum variance"].share_in_band == 1.0
    # a finding, not a wish: the variance of an estimated factor return already holds the
    # specific noise of its portfolio, and the full forecast adds it again (ADR 0051)
    assert got["mimicking"].whole.mean() < got["factors"].whole.mean() - 0.05


def test_rolling_bias_with_steady_volatility() -> None:
    """Spec 07 s5.8 asks for the band over rolling 12 months too. With steady volatility
    it holds; when volatility swings as in ``world`` it does not (ADR 0051)."""
    calm = make_world(900, 0.0)
    made = list(snapshots(calm.exposures, calm.returns, FAST, first=340))[:-1]
    got = bias_of_books(calm, made)
    for name in ("random", "factors"):
        assert got[name].share_in_band >= 0.80
        assert got[name].rolling_share_in_band >= 0.80


def test_the_regime_adjustment_helps_when_volatility_moves(
    world: World, forecasts: list[Snapshot]
) -> None:
    weights = va.random_long_short(100, 200, np.random.default_rng(11))
    r = np.array([weights @ world.exposures.returns[s.row + 1] for s in forecasts])
    with_vra = np.array([s.volatility(weights) for s in forecasts])
    without = np.array(
        [
            replace(
                s,
                factor_covariance=s.factor_covariance / s.factor_multiplier,
                specific_variance=s.specific_variance / s.specific_multiplier,
            ).volatility(weights)
            for s in forecasts
        ]
    )
    flat = np.full(r.shape, r.std(axis=0))
    loss = [va.q_statistic(r, v).mean() for v in (with_vra, without, flat)]
    assert loss[0] < loss[1] < loss[2]
    multipliers = [s.specific_multiplier for s in forecasts]
    assert min(multipliers) < 0.95
    assert max(multipliers) > 1.05


def test_snapshot(world: World, forecasts: list[Snapshot]) -> None:
    s = forecasts[100]
    assert s.factors[:2] == ("COUNTRY", "SECTOR_0")
    assert s.factors[-3:] == ("A", "B", "C")
    w = np.random.default_rng(12).standard_normal(200)
    assert s.variance(w) == pytest.approx(w @ s.covariance() @ w)
    assert s.volatility(w, annual=True) == pytest.approx(math.sqrt(252) * s.volatility(w))
    assert np.linalg.eigvalsh(s.covariance()).min() > 0
    event = s.with_events([3, 4], SPEC.specific.event_multiple)
    ratio = np.sqrt(event.specific_variance / s.specific_variance)
    np.testing.assert_allclose(ratio[[2, 3, 4, 5]], [1, 1.5, 1.5, 1])
    hole = replace(world.returns, country=world.returns.country.copy())
    hole.country[500] = np.nan
    with pytest.raises(ValueError, match="row 500"):
        next(snapshots(world.exposures, hole, FAST, first=600))
    long = next(snapshots(world.exposures, world.returns, FAST, horizon="long"))
    assert long.row == 252  # 252 factor returns, the first on row 1


# ---------------------------------------------------------------------------- validation


def test_validation_measures() -> None:
    rng = np.random.default_rng(13)
    sigma = np.full((5000, 2), 0.01)
    r = rng.normal(0, 0.01, (5000, 2)) * [1.0, 1.5]
    np.testing.assert_allclose(va.bias_statistic(r, sigma), [1, 1.5], atol=0.04)
    assert va.q_statistic(r[:, :1], sigma[:, :1])[0] < va.q_statistic(r[:, :1], 2 * sigma[:, :1])[0]
    with pytest.raises(ValueError, match="needs 252"):
        va.bias_report(r[:100], sigma[:100], SPEC.validation)
    books = va.random_long_short(5, 50, rng)
    np.testing.assert_allclose(books.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(np.abs(books).sum(axis=1), 2)

    a = rng.standard_normal((300, 3))
    style = np.stack([a, a + [0.0, 0.5, 5.0] * rng.standard_normal((300, 3))])
    stability = va.exposure_stability(style, [0, 1])
    assert stability[0] == pytest.approx(1)
    assert stability[1] > 0.8 > 0.4 > stability[2]
    b = np.column_stack([a[:, 0], a[:, 1], a[:, 0] + 0.3 * a[:, 2]])
    vif = va.variance_inflation(b)
    assert vif[1] < 1.1
    assert vif[0] > 5
    t = np.full(1260, 2.0)
    assert va.keep_candidate(t, 0.9, SPEC.validation)
    assert not va.keep_candidate(t, 0.7, SPEC.validation)
    assert not va.keep_candidate(t / 2, 0.9, SPEC.validation)
    assert not va.keep_candidate(t[:500], 0.9, SPEC.validation)
