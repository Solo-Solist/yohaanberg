"""PCA challenger (P3-09): the components against a direct calculation, names with gaps,
no use of later data, and the acceptance: a risk that no factor describes sets off both
alarms, and nothing else does. The shrinkage benchmark and the ranking of the models."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.risk import exposures as ex
from bt.risk import validation as va
from bt.risk.challenger import Challenger, challenger, missing_factors, volatility_alarm
from bt.risk.covariance import decay
from bt.risk.factor_returns import factor_returns
from bt.risk.model import Snapshot, snapshots
from bt.risk.model_config import ChallengerConfig, load_risk_model
from bt.risk.shrinkage import nonlinear_shrinkage
from tests.conftest import CONFIG_DIR
from tests.unit.risk.risk_fixtures import World, late, make_world

SPEC = load_risk_model(CONFIG_DIR)
FAST = SPEC.model_copy(
    update={"eigenfactor": SPEC.eigenfactor.model_copy(update={"simulations": 20})}
)
PCA = SPEC.challenger
LAST = 559  # of a world with 560 sessions
SINCE = 440  # first session of the hidden shock


def both(exposures: ex.Exposures, row: int) -> tuple[Snapshot, Challenger]:
    returns = factor_returns(exposures, 5.0)
    base = next(snapshots(exposures, returns, FAST, first=row))
    return base, challenger(exposures, returns, base, FAST)


def test_config_is_the_spec() -> None:
    assert (PCA.window_sessions, PCA.half_life, PCA.factors) == (504, 126, 20)
    assert (PCA.alarm_ratio, PCA.alarm_sessions) == (1.25, 3)
    assert (PCA.alarm_risk_share, PCA.alarm_correlation) == (0.20, 0.50)
    values = PCA.model_dump()
    ChallengerConfig.model_validate({**values, "alarm_ratio": 1.1, "alarm_sessions": 1})
    for name, value in (
        ("alarm_ratio", 1.3),
        ("alarm_sessions", 4),
        ("alarm_risk_share", 0.3),
        ("alarm_correlation", 0.4),
    ):
        with pytest.raises(ValidationError, match=name):
            ChallengerConfig.model_validate({**values, name: value})


# --------------------------------------------------------------------------------- model


def test_components_are_those_of_the_correlation_matrix() -> None:
    world = make_world(LAST + 1, 0.0)
    base, model = both(world.exposures, LAST)
    s = model.snapshot
    assert s.factors[:3] == ("COUNTRY", "PC1", "PC2")
    assert s.exposures.shape == (200, 21)
    assert (s.row, s.ids) == (base.row, base.ids)
    np.testing.assert_array_equal(s.exposures[:, 0], 1)

    rows = slice(LAST - 503, LAST + 1)
    y = world.exposures.returns[rows] - world.returns.country[rows, None]
    w = decay(504, 126)
    sd = np.sqrt(w @ y**2)
    values, vectors = np.linalg.eigh((y / sd).T @ np.diag(w) @ (y / sd))
    largest = (vectors[:, -20:] * values[-20:]) @ vectors[:, -20:].T
    loadings = s.exposures[:, 1:] / sd[:, None]
    np.testing.assert_allclose(loadings @ loadings.T, largest, atol=1e-10)
    # the components are ordered by size and uncorrelated
    assert (np.diff((loadings**2).sum(axis=0)) < 0).all()
    spread = np.sqrt(np.diagonal(s.factor_covariance))[1:]
    correlation = s.factor_covariance[1:, 1:] / np.outer(spread, spread)
    np.testing.assert_allclose(correlation, np.eye(20), atol=0.02)
    # and each stock is as volatile as BT-IND1 says
    ratio = s.volatility(np.eye(200)) / base.volatility(np.eye(200))
    assert np.median(ratio) == pytest.approx(1, abs=0.02)
    assert ((ratio > 0.8) & (ratio < 1.2)).all()


def test_names_with_gaps() -> None:
    """7 copies 8 but lists 150 sessions before the end; 9 is outside the estimation
    universe; 10 has only 40 returns and 11 none."""
    world = make_world(LAST + 1, 0.0)
    returns = world.exposures.returns.copy()
    returns[:, 7] = returns[:, 8]
    returns[: LAST - 149, 7] = np.nan
    returns[: LAST - 39, 10] = np.nan
    returns[:, 11] = np.nan
    estimation = world.exposures.estimation.copy()
    estimation[:, [7, 9, 10, 11]] = False
    base, model = both(replace(world.exposures, returns=returns, estimation=estimation), LAST)
    s = model.snapshot
    loadings = s.exposures[:, 1:]
    size = np.sqrt((loadings**2).sum(axis=1))
    short, full = loadings[7], loadings[8]
    # treating the missing days as days without a move would give a slope of 0.6
    assert short @ full / size[8] ** 2 == pytest.approx(1, abs=0.25)
    assert size[9] > 0.5 * np.median(size)
    assert size[11] == 0
    assert np.isfinite(s.covariance()).all()
    assert (s.specific_variance > 0).all()
    ratio = s.volatility(np.eye(200)) / base.volatility(np.eye(200))
    assert ((ratio > 0.6) & (ratio < 1.6)).all()

    estimation[:, 20:] = False
    with pytest.raises(ValueError, match="16 names cannot carry 20 components"):
        challenger(replace(world.exposures, estimation=estimation), world.returns, base, FAST)


def test_an_industry_that_is_new_today() -> None:
    """It has made nothing so far, so nothing resembles it."""
    base, model = both(late(make_world(LAST + 1, 0.0), LAST, 4, 5).exposures, LAST)
    assert {"SECTOR_4", "SECTOR_5"} < {*base.factors}
    assert np.isfinite(model.correlation).all()
    assert not {"SECTOR_4", "SECTOR_5"} & {*model.closest}


@pytest.mark.pitfall("P1")
def test_p1_the_challenger_does_not_need_later_days() -> None:
    world = make_world(480, 0.35, hidden=0.015, since=300)
    e = world.exposures
    cut = 420
    past = ex.Exposures(
        e.ids,
        e.styles,
        e.style[:cut],
        e.sector[:cut],
        e.macro_of,
        e.group[:cut],
        e.group_of_sector[:cut],
        e.cap[:cut],
        e.returns[:cut],
        e.coverage[:cut],
        e.estimation[:cut],
    )
    got, want = (both(x, cut - 1)[1] for x in (e, past))
    np.testing.assert_array_equal(got.snapshot.covariance(), want.snapshot.covariance())
    np.testing.assert_array_equal(got.correlation, want.correlation)
    np.testing.assert_array_equal(got.explained, want.explained)
    assert got.closest == want.closest


# -------------------------------------------------------------------------------- alarms


def test_volatility_alarm_needs_three_sessions_in_a_row() -> None:
    model = np.full(9, 0.01)
    ratio = np.array([1.3, 1.3, 1.2, 1.3, 1.3, 1.3, 1.3, 1.25, 1.3])
    got = volatility_alarm(ratio * model, model, PCA)
    assert got.tolist() == [False] * 5 + [True, True, False, False]
    assert not volatility_alarm(ratio[:2] * model[:2], model[:2], PCA).any()
    several = volatility_alarm(np.outer(ratio, [1, 0.5]), np.ones((9, 2)), PCA)
    assert several.sum(axis=0).tolist() == [2, 0]


@pytest.fixture(scope="module")
def hidden() -> World:
    """From row 440 on, 20 names of all industries share a shock of 1.5% a day, while
    the volatility of everything moves up and down."""
    return make_world(LAST + 1, 0.35, hidden=0.015, since=SINCE)


@pytest.fixture(scope="module")
def pairs(hidden: World) -> list[tuple[Snapshot, Challenger]]:
    e, r = hidden.exposures, hidden.returns
    return [(b, challenger(e, r, b, FAST)) for b in snapshots(e, r, FAST, first=SINCE - 40)]


def test_alarm_fixture_triggers(hidden: World, pairs: list[tuple[Snapshot, Challenger]]) -> None:
    """Acceptance (build plan P3-09)."""
    group = set(hidden.hidden.tolist())
    book = np.full(200, -1 / 200)
    book[hidden.hidden[:15]] += 1 / 15
    seen = np.array([m.snapshot.volatility(book) for _, m in pairs])
    known = np.array([b.volatility(book) for b, _ in pairs])
    alarm = volatility_alarm(seen, known, PCA)
    tickets = [missing_factors(m, book, PCA) for _, m in pairs]
    assert not alarm[:40].any()
    assert not any(tickets[:40])
    assert alarm[80:].all()  # two months after the shock began, and from then on
    assert (seen / known)[-1] > 1.4
    raised = [t for day in tickets[40:] for t in day]
    assert len(raised) >= 30
    for ticket in raised:
        assert ticket.risk_share > 0.2
        assert ticket.correlation < 0.5
    assert np.mean([len(group & set(t.ids)) for t in raised]) > 4.5  # of five
    assert "of the book's variance; closest known factor" in str(raised[-1])


def test_what_a_component_resembles(
    pairs: list[tuple[Snapshot, Challenger]], hidden: World
) -> None:
    """Closest factor, correlation and explained share against a direct calculation; the
    sign of a component means nothing, so neither may that of the correlation."""
    base, model = pairs[-1]
    rows = slice(LAST - 503, LAST + 1)
    w = decay(504, 126)
    y = hidden.exposures.returns[rows] - hidden.returns.country[rows, None]
    sd = np.sqrt(w @ y**2)
    vectors = np.linalg.eigh((y / sd).T @ np.diag(w) @ (y / sd))[1][:, ::-1]
    r = hidden.returns
    known = np.column_stack([r.country[rows], r.group[rows, :6], r.style[rows]])
    negative = 0
    for k in range(20):
        component = (y / sd) @ vectors[:, k]
        joint = np.cov(np.column_stack([component, known]).T, aweights=w)
        spread = np.sqrt(np.diagonal(joint))
        correlation = joint[0, 1:] / spread[0] / spread[1:]
        j = int(np.abs(correlation).argmax())
        negative += correlation[j] < 0
        assert model.closest[k] == base.factors[j]
        assert model.correlation[k] == pytest.approx(abs(correlation[j]))
        slope = np.linalg.solve(joint[1:, 1:], joint[1:, 0])
        assert model.explained[k] == pytest.approx(slope @ joint[1:, 0] / joint[0, 0])
    assert 3 < negative < 17


def test_other_books_stay_quiet(pairs: list[tuple[Snapshot, Challenger]]) -> None:
    """Books that do not hold the group, while volatility doubles: the shared regime
    adjustment keeps the ratio near 1."""
    books = va.random_long_short(40, 200, np.random.default_rng(3))
    long_only = np.random.default_rng(4).dirichlet(np.ones(200), 40)
    for weights in (books, long_only):
        seen = np.array([m.snapshot.volatility(weights) for _, m in pairs])
        known = np.array([b.volatility(weights) for b, _ in pairs])
        assert 0.95 < np.median(seen / known) < 1.05
        assert not volatility_alarm(seen, known, PCA).any()
    days = [bool(missing_factors(m, w, PCA)) for _, m in pairs[::8] for w in books]
    assert np.mean(days) < 0.02


# ------------------------------------------------------------------------ the benchmark


@pytest.mark.parametrize(("names", "days"), [(200, 601), (300, 151)])
def test_nonlinear_shrinkage_gets_most_of_what_can_be_got(names: int, days: int) -> None:
    """Improvement over the sample covariance as a share of the improvement with the best
    eigenvalues for the same eigenvectors; the paper reports about 97% for the first."""
    truth = np.repeat([1.0, 3.0, 10.0], [names // 5, 2 * names // 5, 2 * names // 5])
    x = np.random.default_rng(5).standard_normal((days, names)) * np.sqrt(truth)
    sample = np.cov(x.T)
    vectors = np.linalg.eigh(sample)[1]
    best = (vectors * (vectors**2 * truth[:, None]).sum(axis=0)) @ vectors.T

    def loss(estimate: np.ndarray) -> float:
        return float(((estimate - np.diag(truth)) ** 2).sum())

    got = nonlinear_shrinkage(x)
    np.testing.assert_allclose(got, got.T, atol=1e-12)
    assert np.linalg.eigvalsh(got)[0] > 0.5
    assert (loss(sample) - loss(got)) / (loss(sample) - loss(best)) > 0.95


def test_nonlinear_shrinkage_refuses_what_it_cannot_do() -> None:
    x = np.random.default_rng(6).standard_normal((101, 100))
    for names in (92, 100):
        with pytest.raises(ValueError, match="longer or a shorter window"):
            nonlinear_shrinkage(x[:, :names])
    x[3, 0] = np.nan
    with pytest.raises(ValueError, match="complete histories"):
        nonlinear_shrinkage(x[:, :20])


def test_rank_models() -> None:
    r = np.random.default_rng(7).normal(0, 0.01, 400)
    right, high, low = np.full(400, 0.01), np.full(400, 0.02), np.full(400, 0.007)
    late = np.where(np.arange(400) < 274, 0.05, 0.01)  # wrong only before the six months
    got = va.rank_models(r, {"high": high, "low": low, "right": right}, SPEC.validation)
    assert list(got) == ["right", "low", "high"]
    assert va.rank_models(r, {"late": late}, SPEC.validation)["late"] == got["right"]
    with pytest.raises(ValueError, match="needs 126"):
        va.rank_models(r[:100], {"right": right[:100]}, SPEC.validation)


def test_the_models_beat_the_benchmark(hidden: World) -> None:
    """Spec 07 s5.7: realised volatility of the minimum-variance portfolio of each
    model, rebalanced every 21 sessions."""
    e, r = hidden.exposures, hidden.returns
    realised: dict[str, list[np.ndarray]] = {}
    for base in snapshots(e, r, FAST, first=505):
        if (base.row - 505) % 21 or base.row + 21 > LAST:
            continue
        history = e.returns[base.row - 503 : base.row + 1]
        covariances = {
            "BT-IND1": base.covariance(),
            "PCA": challenger(e, r, base, FAST).snapshot.covariance(),
            "shrinkage": nonlinear_shrinkage(history),
            "sample": np.cov(history.T),
        }
        after = e.returns[base.row + 1 : base.row + 22]
        for name, covariance in covariances.items():
            realised.setdefault(name, []).append(after @ va.minimum_variance(covariance))
    volatility = {name: float(np.std(np.concatenate(x))) for name, x in realised.items()}
    assert max(volatility["BT-IND1"], volatility["PCA"]) < volatility["shrinkage"]
    assert volatility["shrinkage"] < volatility["sample"]
