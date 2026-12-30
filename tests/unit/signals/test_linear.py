"""Linear baseline (P3-02): every step of spec 04 s4.4 against the formula written out
by hand, the refit as a whole on a synthetic market with known factor payoffs, what a
refit may know (pitfall P20), and the acceptance: reproducible weights and the IR
decomposition printed."""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.eval.validation import cv
from bt.factors.config import Family, LinearConfig, load_factors
from bt.factors.preprocess import FactorSpec, LeakageError, check_fit, rank_gauss
from bt.factors.price_volume import PRICE_VOLUME, FactorDef, Tier
from bt.factors.stage_a import rank_ic_series
from bt.signals import linear
from bt.signals.linear import ICHistory, Samples
from bt.signals.targets import Targets, month_end_schedule
from tests.conftest import CONFIG_DIR

NAN = float("nan")
FACTORS = load_factors(CONFIG_DIR)
CONFIG: LinearConfig = FACTORS.linear
H = CONFIG.horizon_sessions

# The synthetic market: label = sum of payoff x score + noise. Family, tier, payoff.
MARKET: dict[str, tuple[Family, Tier, float]] = {
    "MOM_A": ("momentum", "CORE", 0.10),
    "MOM_B": ("momentum", "CORE", 0.06),  # correlated with MOM_A
    "MOM_C": ("momentum", "CAND", 0.03),
    "MOM_NEG": ("momentum", "CAND", -0.04),  # a candidate may keep a negative weight
    "QUAL_A": ("quality", "CORE", 0.07),
    "QUAL_B": ("quality", "CORE", 0.04),
    "VAL_A": ("value", "CORE", 0.06),
    "VAL_NEG": ("value", "CORE", -0.05),  # strong sign, pays the wrong way: weight 0
    "BETA_BAB": ("low_risk", "CORE", -0.06),  # strong sign by name: weight 0
    "VOL_A": ("low_risk", "CORE", 0.08),
    "RISK_NEG": ("low_risk", "CORE", -0.06),  # low risk is not a strong-sign family
    "OTH_A": ("others", "CAND", 0.04),
    "OTH_NEG": ("others", "CAND", -0.07),
    "OTH_ZERO": ("others", "CAND", 0.00),
}
PAYOFF = {name: payoff for name, (_, _, payoff) in MARKET.items()}
CATALOGUE = {
    name: FactorDef(f"T{i:02d}", FactorSpec(name, 1), "UNVERIFIED", "test factor", family, tier)
    for i, (name, (family, tier, _)) in enumerate(MARKET.items())
}
ROWS, NAMES = 1500, 150


def weekdays(count: int, start: dt.date = dt.date(2015, 1, 1)) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


class World:
    """Scores, labels and what Stage A would have measured, for ``rows`` sessions."""

    def __init__(self, rows: int = ROWS, seed: int = 21) -> None:
        rng = np.random.default_rng(seed)
        self.sessions = weekdays(ROWS)[:rows]
        draws = {name: rng.standard_normal((ROWS, NAMES)) for name in PAYOFF}
        draws["MOM_B"] = 0.7 * draws["MOM_A"] + math.sqrt(0.51) * draws["MOM_B"]
        noise = rng.standard_normal((ROWS, NAMES))
        self.scores = {name: panel[:rows].copy() for name, panel in draws.items()}
        self.scored = np.ones((rows, NAMES), dtype=bool)
        self.scored[:, 0] = False  # one name is never scored
        raw = sum(PAYOFF[name] * draws[name] for name in PAYOFF) + noise
        raw = raw[:rows].copy()
        raw[max(0, rows - 1 - H) :] = NAN  # no label yet
        ranked = np.full(raw.shape, NAN)
        for t in range(rows):
            if np.isfinite(raw[t]).any():
                ranked[t] = rank_gauss(np.where(self.scored[t], raw[t], NAN))
        self.targets = Targets(H, 1, raw, raw, ranked, np.zeros(raw.shape, dtype=bool))
        daily = {
            name: rank_ic_series(panel, raw, self.scored, 30) for name, panel in self.scores.items()
        }
        self.history = linear.monthly_ic_history(daily, self.sessions, H)
        rows_, weights = month_end_schedule(self.sessions, H, FACTORS.targets)
        self.sample_rows, self.sample_weights = rows_.tolist(), weights.tolist()

    def samples(self, known_by: int) -> Samples:
        return linear.stack_samples(
            self.scores,
            self.scored,
            self.targets,
            self.sessions,
            self.sample_rows,
            self.sample_weights,
            known_by=known_by,
        )

    def fit(self, row: int, **kwargs: object) -> linear.LinearFit:
        return linear.fit_linear(
            self.history,
            self.samples(row),
            CATALOGUE,
            CONFIG,
            as_of=self.sessions[row],
            **kwargs,  # type: ignore[arg-type]
        )


@pytest.fixture(scope="module")
def world() -> World:
    return World()


@pytest.fixture(scope="module")
def fit(world: World) -> linear.LinearFit:
    return world.fit(ROWS - 1)


# -------------------------------------------------------------------------------- config


def test_config_is_the_spec() -> None:
    assert CONFIG.prior_ic == {
        "momentum": 0.03,
        "quality": 0.025,
        "low_risk": 0.025,
        "value": 0.02,
        "sue": 0.025,
        "insider": 0.015,
        "others": 0.01,
    }
    assert (CONFIG.ic_half_life_months, CONFIG.tau_floor) == (36, 0.01)
    assert (CONFIG.max_family_share, CONFIG.max_factor_share) == (0.35, 0.15)
    assert (CONFIG.ridge_alphas[0], CONFIG.ridge_alphas[-1]) == (0.01, 1000.0)
    assert (CONFIG.ic_weight_share, CONFIG.smoothing_keep) == (0.5, 0.8)
    base = CONFIG.model_dump()
    for change in (
        {"max_family_share": 0.4},  # a cap can be lowered, not raised
        {"max_factor_share": 0.2},
        {"prior_ic": {"momentum": 0.03}},
        {"ridge_alphas": (1.0, 0.1)},
        {"max_factor_share": 0.15, "max_family_share": 0.1},
    ):
        with pytest.raises(ValidationError):
            LinearConfig.model_validate({**base, **change})
    LinearConfig.model_validate({**base, "max_family_share": 0.3, "max_factor_share": 0.1})


def test_catalogue_names_family_and_tier() -> None:
    assert {d.family for d in PRICE_VOLUME.values()} == {"momentum", "low_risk", "others"}
    assert PRICE_VOLUME["BETA_BAB"].family == "low_risk"
    assert [n for n, d in PRICE_VOLUME.items() if d.tier == "CORE"] == [
        "MOM_12_1",
        "MOM_6_1",
        "NMS",
        "RESMOM",
        "HIGH52",
        "VOL_252",
        "BETA_BAB",
        "IVOL_63",
        "JALPHA_252",
    ]


# ---------------------------------------------------------------------------- IC history


def test_monthly_ic_history_and_what_is_known_when() -> None:
    days = weekdays(120, dt.date(2024, 1, 1))
    daily = {"B": np.arange(120.0), "A": -np.arange(120.0)}
    history = linear.monthly_ic_history(daily, days, 21)
    ends = [t for t in range(119) if days[t + 1].month != days[t].month]
    kept = [t for t in ends if t + 22 < 120]
    assert history.factors == ("A", "B")
    assert history.decided_on == tuple(days[t] for t in kept)
    assert history.known_on == tuple(days[t + 22] for t in kept)
    assert history.ic[:, 1].tolist() == [float(t) for t in kept]
    assert len(kept) == len(ends) - 1  # the last month end has no finished label
    # an IC exists from the close that completes its label
    first_known = history.known_on[0]
    assert len(history.as_of(first_known - dt.timedelta(days=1)).decided_on) == 0
    assert history.as_of(first_known).decided_on == (days[kept[0]],)
    assert history.ordered(["B"]).ic[:, 0].tolist() == history.ic[:, 1].tolist()
    with pytest.raises(ValueError, match="no IC history"):
        history.ordered(["C"])
    with pytest.raises(ValueError, match="one value per session"):
        linear.monthly_ic_history({"A": np.zeros(5)}, days, 21)
    one, two = dt.date(2024, 1, 31), dt.date(2024, 2, 29)
    with pytest.raises(ValueError, match="only after"):
        ICHistory(("A",), (one,), (one,), np.zeros((1, 1)))
    with pytest.raises(ValueError, match="rising"):
        ICHistory(("A",), (two, one), (two + dt.timedelta(1), two), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="one row per observation"):
        ICHistory(("A",), (one,), (two,), np.zeros((2, 1)))


# -------------------------------------------------------------------------------- step 2


def test_shrinkage_by_hand() -> None:
    rng = np.random.default_rng(4)
    months = 40
    ic = rng.normal(0.02, 0.05, (months, 4))
    ic[:7, 1] = NAN  # a factor with a shorter history
    ic[20, 2] = NAN
    start = dt.date(2020, 1, 31)
    decided = tuple(start + dt.timedelta(days=30 * i) for i in range(months))
    known = tuple(day + dt.timedelta(days=32) for day in decided)
    history = ICHistory(("a", "b", "c", "d"), decided, known, ic)
    families = ("momentum", "momentum", "momentum", "value")
    got = linear.shrink_ic(history, families, CONFIG)  # type: ignore[arg-type]

    means = []
    for k in range(4):
        column = [(i, v) for i, v in enumerate(ic[:, k]) if not math.isnan(v)]
        weights = [0.5 ** ((months - 1 - i) / 36) for i, _ in column]
        values = [v for _, v in column]
        estimate = sum(w * v for w, v in zip(weights, values, strict=True)) / sum(weights)
        mean = sum(values) / len(values)
        means.append(mean)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        assert got.months[k] == len(values)
        assert got.estimate[k] == pytest.approx(estimate)
        assert got.variance[k] == pytest.approx(variance)
    across = np.var(means[:3], ddof=1)
    assert across < 0.01**2  # so the floor binds
    assert got.tau2.tolist() == [0.01**2] * 4  # a family of one takes the floor too
    for k in range(4):
        kappa = 1 / (1 + got.variance[k] / (got.months[k] * got.tau2[k]))
        prior = 0.03 if k < 3 else 0.02
        assert got.kappa[k] == pytest.approx(kappa)
        assert got.prior[k] == prior
        assert got.posterior[k] == pytest.approx(prior + kappa * (got.estimate[k] - prior))
        low, high = sorted((prior, got.estimate[k]))
        assert low <= got.posterior[k] <= high

    # a family whose factors differ: its own spread replaces the floor
    wide = ic.copy()
    wide[:, 0] += 0.08
    got = linear.shrink_ic(replace(history, ic=wide), families, CONFIG)  # type: ignore[arg-type]
    spread = float(np.var([means[0] + 0.08, means[1], means[2]], ddof=1))
    assert got.tau2[:3].tolist() == pytest.approx([spread] * 3)
    assert got.tau2[3] == 0.01**2
    # more history or less noise: more weight on the data
    assert got.kappa[0] > got.kappa[1]
    with pytest.raises(ValueError, match="two monthly ICs"):
        linear.shrink_ic(replace(history, ic=np.full(ic.shape, NAN)), families, CONFIG)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one family per factor"):
        linear.shrink_ic(history, families[:2], CONFIG)  # type: ignore[arg-type]


# -------------------------------------------------------------------------------- step 3


def test_ledoit_wolf_is_the_paper() -> None:
    """Ledoit and Wolf (2004), section 3: norm^2 = trace(A A') / p."""
    rng = np.random.default_rng(8)
    n, p = 30, 6
    x = rng.standard_normal((n, p)) @ rng.standard_normal((p, p)) * 0.02 + 0.01
    got, shrinkage = linear.ledoit_wolf(x)

    centred = x - x.mean(axis=0)
    sample = centred.T @ centred / n
    m = np.trace(sample) / p
    d2 = np.trace((sample - m * np.eye(p)) @ (sample - m * np.eye(p)).T) / p
    b_bar2 = 0.0
    for row in centred:
        gap = np.outer(row, row) - sample
        b_bar2 += np.trace(gap @ gap.T) / p
    b_bar2 /= n**2
    b2 = min(b_bar2, d2)
    np.testing.assert_allclose(got, b2 / d2 * m * np.eye(p) + (d2 - b2) / d2 * sample)
    assert shrinkage == pytest.approx(b2 / d2)
    assert 0 < shrinkage < 1
    # better conditioned than the sample covariance, same mean variance
    assert np.linalg.cond(got) < np.linalg.cond(sample)
    assert np.trace(got) == pytest.approx(np.trace(sample))
    # few observations of unrelated series: nearly all identity
    _, high = linear.ledoit_wolf(rng.standard_normal((8, 6)))
    _, lower = linear.ledoit_wolf(rng.standard_normal((4000, 6)) * np.arange(1, 7))
    assert high > 0.5 > lower
    same, none = linear.ledoit_wolf(np.ones((5, 3)))
    assert (same == 0).all()
    assert none == 0.0
    with pytest.raises(ValueError, match="two complete observations"):
        linear.ledoit_wolf(x[:1])
    with pytest.raises(ValueError, match="two complete observations"):
        linear.ledoit_wolf(np.where(x > 0.05, NAN, x))


FAMILIES_9 = ("m", "m", "m", "r", "r", "r", "o", "o", "o")


def test_caps() -> None:
    # nothing binds: unchanged
    even = np.full(9, 1.0)
    shares, met = linear.cap_shares(even, FAMILIES_9, 0.15, 0.35)
    assert met
    np.testing.assert_allclose(shares, 1 / 9)
    # one factor too large: it stops at 15% and the others keep their proportions
    size = np.array([6.0, 1.0, 1.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.5])
    shares, met = linear.cap_shares(size, FAMILIES_9, 0.15, 0.35)
    assert met
    assert shares.sum() == pytest.approx(1.0)
    assert shares[0] == pytest.approx(0.15)
    rest = shares[1:] / size[1:]
    np.testing.assert_allclose(rest, rest[0])
    # a family too large with no factor above its cap: the family stops at 35%
    size = np.array([3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    shares, met = linear.cap_shares(size, FAMILIES_9, 0.15, 0.35)
    assert met
    assert shares[:3].sum() == pytest.approx(0.35)
    np.testing.assert_allclose(shares[:3], 0.35 / 3)
    np.testing.assert_allclose(shares[3:], 0.65 / 6)
    # both at once, with a zero weight that stays zero
    size = np.array([9.0, 4.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.5])
    shares, met = linear.cap_shares(size, FAMILIES_9, 0.15, 0.35)
    assert met
    assert shares[2] == 0.0
    assert shares.max() <= 0.15 + 1e-12
    assert shares[:3].sum() <= 0.35 + 1e-12
    assert shares.sum() == pytest.approx(1.0)


def test_caps_on_random_weights() -> None:
    rng = np.random.default_rng(12)
    families = [f"f{i % 4}" for i in range(14)]
    for _ in range(200):
        size = rng.exponential(1.0, 14) * (rng.random(14) < 0.85)
        if (size > 0).sum() < 2:
            continue
        shares, met = linear.cap_shares(size, families, 0.15, 0.35)
        assert shares.sum() == pytest.approx(1.0)
        assert ((shares > 0) == (size > 0)).all()
        totals = {f: shares[[g == f for g in families]].sum() for f in set(families)}
        if not met:
            continue
        assert shares.max() <= 0.15 + 1e-9
        assert max(totals.values()) <= 0.35 + 1e-9
        # factors below their cap in families below theirs share one multiplier, and no
        # capped factor has a smaller one
        free = [
            i
            for i in range(14)
            if size[i] > 0 and shares[i] < 0.15 - 1e-9 and totals[families[i]] < 0.35 - 1e-9
        ]
        if free:
            ratio = shares[free] / size[free]
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-8)
            held = [i for i in range(14) if size[i] > 0 and i not in free]
            assert all(shares[i] / size[i] <= ratio[0] * (1 + 1e-8) for i in held)


def test_caps_that_cannot_hold_are_reported() -> None:
    # five factors carry weight: 5 x 15% is less than the whole
    size = np.array([5.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    shares, met = linear.cap_shares(size, FAMILIES_9, 0.15, 0.35)
    assert not met
    np.testing.assert_allclose(shares[size > 0], 0.2)
    # two families: 2 x 35% is less than the whole
    shares, met = linear.cap_shares(np.ones(8), ["a"] * 4 + ["b"] * 4, 0.15, 0.35)
    assert not met
    np.testing.assert_allclose(shares, 1 / 8)
    with pytest.raises(ValueError, match="not all zero"):
        linear.cap_shares(np.zeros(3), ["a", "b", "c"], 0.15, 0.35)
    with pytest.raises(ValueError, match="not negative"):
        linear.cap_shares(np.array([1.0, -1.0]), ["a", "b"], 0.15, 0.35)


def test_caps_leave_little_room_with_the_three_families_of_today() -> None:
    """The price and volume library has three families: 3 x 35% is 105%, so each family
    ends between 30% and 35% whatever the ICs say. The caps start to choose once the
    quality, value and earnings families exist."""
    names = list(PRICE_VOLUME)
    families = [PRICE_VOLUME[name].family for name in names]
    rng = np.random.default_rng(1)
    for _ in range(50):
        shares, met = linear.cap_shares(rng.exponential(1.0, len(names)), families, 0.15, 0.35)
        assert met
        for family in ("momentum", "low_risk", "others"):
            total = shares[[f == family for f in families]].sum()
            assert 0.30 - 1e-9 <= total <= 0.35 + 1e-9


def test_max_icir_weights_sign_rule_and_caps(fit: linear.LinearFit) -> None:
    raw = np.linalg.solve(fit.covariance, fit.shrunk.posterior)
    np.testing.assert_allclose(fit.ic.raw, raw)
    by_name = dict(zip(fit.factors, fit.ic.weights.tolist(), strict=True))
    raw_by_name = dict(zip(fit.factors, raw.tolist(), strict=True))
    # strong-sign factors that pay the wrong way get no weight (two families by rule,
    # BAB by name); a candidate or a low-risk factor keeps a negative one
    assert raw_by_name["BETA_BAB"] < 0
    assert raw_by_name["VAL_NEG"] < 0
    assert fit.ic.zeroed == ("BETA_BAB", "VAL_NEG")
    assert by_name["BETA_BAB"] == by_name["VAL_NEG"] == 0.0
    for name in ("MOM_NEG", "RISK_NEG", "OTH_NEG"):
        assert by_name[name] < 0
    for name in ("MOM_A", "QUAL_A", "VAL_A", "VOL_A", "OTH_A"):
        assert by_name[name] > 0
    assert np.abs(fit.ic.weights).sum() == pytest.approx(1.0)
    assert fit.ic.caps_met
    assert np.abs(fit.ic.weights).max() <= 0.15 + 1e-12
    for family in set(fit.families):
        members = [f == family for f in fit.families]
        assert np.abs(fit.ic.weights[members]).sum() <= 0.35 + 1e-12
    # all weights gone: an error, not a zero composite
    strong = [True] * len(fit.factors)
    flipped = replace(fit.shrunk, posterior=-np.abs(fit.shrunk.posterior))
    with pytest.raises(ValueError, match="no factor is left"):
        linear.ic_weights(flipped, np.eye(len(fit.factors)), fit.families, strong, CONFIG)


# -------------------------------------------------------------------------------- step 5


def test_stack_samples(world: World) -> None:
    known_by = 400
    samples = world.samples(known_by)
    assert samples.factors == tuple(sorted(PAYOFF))
    rows = [r for r in world.sample_rows if r + 1 + H <= known_by]
    assert sorted(set(samples.t0.tolist())) == rows
    assert (samples.t1 == samples.t0 + 1 + H).all()
    assert samples.t1.max() <= known_by
    assert len(samples.y) == len(rows) * (NAMES - 1)  # the unscored name is not a sample
    assert samples.first == world.sessions[rows[0]]
    assert samples.last_known == world.sessions[rows[-1] + 1 + H]
    assert set(samples.weight.tolist()) == {0.25}
    row = rows[3]
    on_row = samples.t0 == row
    column = samples.factors.index("VOL_A")
    np.testing.assert_array_equal(samples.x[on_row, column], world.scores["VOL_A"][row, 1:])
    np.testing.assert_array_equal(samples.y[on_row], world.targets.ranked[row, 1:])
    # a missing score is the average, 0
    holed = {name: panel.copy() for name, panel in world.scores.items()}
    holed["VOL_A"][row, 5] = NAN
    again = linear.stack_samples(
        holed,
        world.scored,
        world.targets,
        world.sessions,
        world.sample_rows,
        world.sample_weights,
        known_by=known_by,
    )
    assert again.x[again.t0 == row, column][4] == 0.0
    assert np.isfinite(again.x).all()
    with pytest.raises(ValueError, match="no sample has a finished label"):
        world.samples(10)
    with pytest.raises(ValueError, match="one weight per sampled row"):
        linear.stack_samples(
            world.scores, world.scored, world.targets, world.sessions, [1, 2], [1.0], known_by=9
        )


def test_ridge_coefficients() -> None:
    rng = np.random.default_rng(6)
    x = rng.standard_normal((500, 4))
    y = x @ np.array([0.5, -0.2, 0.0, 0.1]) + rng.standard_normal(500)
    weight = rng.uniform(0.2, 2.0, 500)
    for alpha in (0.01, 1.0, 100.0):
        got = linear.ridge_coefficients(x, y, weight, alpha)
        # the same problem as least squares on rows scaled by sqrt(weight share), with
        # sqrt(alpha) x identity rows added
        root = np.sqrt(weight / weight.sum())
        design = np.vstack([x * root[:, None], math.sqrt(alpha) * np.eye(4)])
        answer = np.concatenate([y * root, np.zeros(4)])
        np.testing.assert_allclose(got, np.linalg.lstsq(design, answer, rcond=None)[0])
        np.testing.assert_allclose(got, linear.ridge_coefficients(x, y, weight * 7.0, alpha))
    small = linear.ridge_coefficients(x, y, weight, 1e-12)
    np.testing.assert_allclose(
        small, np.linalg.lstsq(x * np.sqrt(weight)[:, None], y * np.sqrt(weight), rcond=None)[0]
    )
    assert np.abs(linear.ridge_coefficients(x, y, weight, 1000.0)).max() < 0.001


def test_ridge_penalty_is_chosen_on_purged_folds(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = world.samples(ROWS - 1)
    checked: list[int] = []
    real = cv.check_no_leak

    def spy(split: cv.Split, t0: np.ndarray, t1: np.ndarray, embargo: int = 0) -> None:
        real(split, t0, t1, embargo=embargo)
        assert (t1 == t0 + 1 + H).all()  # the true label interval, skip day included
        assert embargo >= H
        checked.append(len(split.train))

    monkeypatch.setattr(cv, "check_no_leak", spy)
    got = linear.tune_ridge(samples, CONFIG)
    assert len(checked) == CONFIG.ridge_folds
    assert got.folds == CONFIG.ridge_folds
    assert got.embargo == cv.default_embargo(H, int(samples.t0.max() - samples.t0.min()) + 1)
    assert [a for a, _ in got.validation] == list(CONFIG.ridge_alphas)
    best = max(score for _, score in got.validation)
    assert dict(got.validation)[got.alpha] == pytest.approx(best)
    assert best > 0.05  # the factors do predict the label out of fold
    np.testing.assert_array_equal(
        got.coefficients,
        linear.ridge_coefficients(samples.x, samples.y, samples.weight, got.alpha),
    )
    # the fitted directions are the true ones
    by_name = dict(zip(samples.factors, got.coefficients.tolist(), strict=True))
    assert by_name["MOM_A"] > by_name["OTH_A"] > 0 > by_name["BETA_BAB"]
    assert by_name["OTH_NEG"] < 0


def test_ridge_tie_takes_the_larger_penalty() -> None:
    rng = np.random.default_rng(2)
    t0 = np.repeat(np.arange(0, 600, 5), 20).astype(np.int64)
    x = rng.standard_normal((len(t0), 1))
    samples = Samples(
        ("A",),
        x,
        x[:, 0].copy(),  # the label is the score: every penalty ranks perfectly
        np.ones(len(t0)),
        t0,
        t0 + 1 + H,
        dt.date(2020, 1, 1),
        dt.date(2022, 6, 1),
    )
    got = linear.tune_ridge(samples, CONFIG)
    assert [score for _, score in got.validation] == pytest.approx([1.0] * 6)
    assert got.alpha == 1000.0


# ------------------------------------------------------------------------- steps 4 and 6


def test_smoothing() -> None:
    new = {"B": 0.5, "A": -0.5}
    assert linear.smooth_weights(None, new, 0.8) == {"A": -0.5, "B": 0.5}
    previous = {"A": 0.5, "C": 0.5}
    got = linear.smooth_weights(previous, new, 0.8)
    assert got == pytest.approx({"A": 0.8 * 0.5 + 0.2 * -0.5, "B": 0.2 * 0.5, "C": 0.8 * 0.5})
    assert list(got) == ["A", "B", "C"]


def test_composite() -> None:
    rng = np.random.default_rng(9)
    scores = {"A": rng.standard_normal((3, 8)), "B": rng.standard_normal((3, 8))}
    scores["B"][1, 2] = NAN
    scored = np.ones((3, 8), dtype=bool)
    scored[1, 7] = False
    scored[2] = False
    weights = {"A": 0.7, "B": -0.3, "C": 0.0}
    got = linear.composite(scores, weights, scored)
    total = 0.7 * scores["A"][1] - 0.3 * np.nan_to_num(scores["B"][1])
    np.testing.assert_allclose(got[1], rank_gauss(np.where(scored[1], total, NAN)), equal_nan=True)
    assert np.isnan(got[1, 7])
    assert np.isfinite(got[1, 2])  # a missing score counts as 0, the name is still ranked
    assert np.isnan(got[2]).all()
    order = np.argsort(0.7 * scores["A"][0] - 0.3 * scores["B"][0])
    assert (np.diff(got[0][order]) > 0).all()
    with pytest.raises(ValueError, match="no scores for weighted factors"):
        linear.composite(scores, {"A": 0.5, "D": 0.5}, scored)


# ------------------------------------------------------------------------------ a refit


def test_refit_end_to_end(world: World, fit: linear.LinearFit) -> None:
    assert fit.as_of == world.sessions[-1]
    assert fit.factors == tuple(sorted(PAYOFF))
    assert fit.excluded == ()
    assert fit.families == tuple(CATALOGUE[name].family for name in fit.factors)
    assert fit.covariance_months == len(world.history.decided_on) >= 60
    assert 0 <= fit.covariance_shrinkage <= 1
    # the IC estimates are near the true payoffs (the label has unit noise)
    estimate = dict(zip(fit.factors, fit.shrunk.estimate.tolist(), strict=True))
    for name, payoff in PAYOFF.items():
        if name in ("MOM_A", "MOM_B"):
            continue  # correlated: each one's IC holds part of the other's payoff
        assert estimate[name] == pytest.approx(payoff, abs=0.04)
    # production target: the average of the two sets of weights, each at gross 1, held
    # to the sign rule and the caps again
    ridge = fit.ridge.coefficients / np.abs(fit.ridge.coefficients).sum()
    blend = 0.5 * fit.ic.weights + 0.5 * ridge
    by_name = dict(zip(fit.factors, blend.tolist(), strict=True))
    assert by_name["BETA_BAB"] < 0  # the ridge half brings the wrong-way weights back
    assert by_name["VAL_NEG"] < 0
    assert fit.target_zeroed == ("BETA_BAB", "VAL_NEG")
    kept = np.array([0.0 if n in fit.target_zeroed else w for n, w in by_name.items()])
    shares, met = linear.cap_shares(np.abs(kept), fit.families, 0.15, 0.35)
    assert met
    assert fit.target_caps_met
    assert list(fit.target) == list(fit.factors)
    np.testing.assert_allclose(list(fit.target.values()), np.sign(kept) * shares)
    assert fit.target["BETA_BAB"] == fit.target["VAL_NEG"] == 0.0
    assert sum(abs(w) for w in fit.target.values()) == pytest.approx(1.0)
    assert max(abs(w) for w in fit.target.values()) <= 0.15 + 1e-12
    assert fit.weights == fit.target  # a first refit has nothing to smooth against
    assert fit.target["MOM_A"] > 0 > fit.target["OTH_NEG"]
    # the two estimates agree on the direction
    cosine = float(fit.ic.weights @ ridge / np.linalg.norm(fit.ic.weights) / np.linalg.norm(ridge))
    assert cosine > 0.7
    # the composite ranks the label
    row = ROWS - 200
    score = linear.composite(world.scores, fit.weights, world.scored)
    ic = rank_ic_series(score[:row], world.targets.residual[:row], world.scored[:row], 30)
    assert np.nanmean(ic) > 0.12
    # second refit: smoothed against the first
    again = world.fit(ROWS - 1, previous=dict.fromkeys(fit.factors, 0.05))
    for name in fit.factors:
        assert again.weights[name] == pytest.approx(0.8 * 0.05 + 0.2 * fit.target[name])
    assert again.target == fit.target


def test_weights_are_reproducible(world: World, fit: linear.LinearFit) -> None:
    """Acceptance: the same inputs give the same weights, bit for bit, in any order."""
    assert world.fit(ROWS - 1).digest == fit.digest
    assert World().fit(ROWS - 1).digest == fit.digest
    # factors offered in another order
    names = list(PAYOFF)[::-1]
    samples = world.samples(ROWS - 1)
    shuffled = linear.fit_linear(
        world.history.ordered(names),
        samples.columns(names),
        CATALOGUE,
        CONFIG,
        as_of=world.sessions[-1],
    )
    assert shuffled.weights == fit.weights
    assert shuffled.digest == fit.digest
    assert len(fit.digest) == 64
    # the record is plain data and names everything that led to the weights
    record = json.loads(json.dumps(fit.to_dict()))
    assert record["weights"] == fit.weights
    assert record["ridge"]["alpha"] == fit.ridge.alpha
    assert record["ic_weights"]["zeroed"] == ["BETA_BAB", "VAL_NEG"]
    assert record["target_zeroed"] == ["BETA_BAB", "VAL_NEG"]
    assert record["target_caps_met"] is True
    assert record["covariance"]["months"] == fit.covariance_months
    assert set(record["ic"]) == {
        "months",
        "estimate",
        "variance",
        "tau2",
        "kappa",
        "prior",
        "posterior",
    }
    # another input, another digest
    assert world.fit(ROWS - 30).digest != fit.digest


@pytest.mark.pitfall("P20")
def test_p20_a_refit_knows_nothing_later_than_its_date(world: World) -> None:
    """The refit of a date from the full data equals the refit from data that ends on
    that date: no IC and no label from later enters it."""
    row = 900
    full = world.fit(row)
    short = World(rows=row + 1)
    cut = short.fit(row)
    assert cut.as_of == full.as_of == world.sessions[row]
    assert cut.digest == full.digest
    check_fit(full.record, train_end=full.as_of)
    assert full.record.fit_end <= full.as_of
    assert full.record.rows == len(world.samples(row).y)
    # ICs of month ends whose label was not finished are not in it
    assert full.covariance_months == len(world.history.as_of(full.as_of).decided_on)
    assert full.covariance_months < len(world.history.decided_on)


@pytest.mark.pitfall("P20", catches=True)
def test_p20_a_refit_with_an_unfinished_label_is_refused(world: World) -> None:
    samples = world.samples(ROWS - 1)
    early = world.sessions[900]
    with pytest.raises(LeakageError, match="after the refit date"):
        linear.fit_linear(world.history, samples, CATALOGUE, CONFIG, as_of=early)


def test_short_histories(world: World) -> None:
    samples = world.samples(ROWS - 1)
    as_of = world.sessions[-1]
    # a factor with too few ICs is left out and named
    ic = world.history.ic.copy()
    column = world.history.factors.index("OTH_ZERO")
    ic[: len(ic) - CONFIG.min_months + 1, column] = NAN
    got = linear.fit_linear(replace(world.history, ic=ic), samples, CATALOGUE, CONFIG, as_of=as_of)
    assert got.excluded == ("OTH_ZERO",)
    assert "OTH_ZERO" not in got.factors
    assert "OTH_ZERO" not in got.weights
    assert len(got.ridge.coefficients) == len(MARKET) - 1
    # Two factors with too few months in common for the covariance: the one with the shorter
    # history waits. A new factor with a gap must not stop the refit of all the others.
    ic = world.history.ic.copy()
    ic[: len(ic) - CONFIG.min_months, 0] = NAN
    ic[-3, 1] = NAN
    got = linear.fit_linear(replace(world.history, ic=ic), samples, CATALOGUE, CONFIG, as_of=as_of)
    assert got.excluded == (world.history.factors[0],)
    assert got.covariance_months == len(ic) - 1
    assert (np.isfinite(ic).sum(axis=0) >= CONFIG.min_months).all()
    ic[-3, 1] = 0.01
    got = linear.fit_linear(replace(world.history, ic=ic), samples, CATALOGUE, CONFIG, as_of=as_of)
    assert (got.excluded, got.covariance_months) == ((), CONFIG.min_months)
    with pytest.raises(ValueError, match="no factor has"):
        linear.fit_linear(
            world.history, world.samples(300), CATALOGUE, CONFIG, as_of=world.sessions[300]
        )
    with pytest.raises(ValueError, match="not in the catalogue"):
        linear.fit_linear(
            world.history,
            replace(samples, factors=("X", *samples.factors[1:])),
            CATALOGUE,
            CONFIG,
            as_of=as_of,
        )


# --------------------------------------------------------------------- IR decomposition


def test_fundamental_law_and_effective_bets() -> None:
    # the spec's example: 0.45 x 0.05 x sqrt(80 x 12) = 0.70
    assert linear.fundamental_law(0.05, 80, 12, 0.45) == pytest.approx(0.6971, abs=1e-4)
    with pytest.raises(ValueError, match="TC lies in"):
        linear.fundamental_law(0.05, 80, 12, 1.2)
    assert linear.effective_bets(np.eye(50)) == pytest.approx(50.0)
    assert linear.effective_bets(np.ones((50, 50))) == pytest.approx(1.0)
    half = np.full((10, 10), 0.5) + 0.5 * np.eye(10)
    values = np.linalg.eigvalsh(half)
    assert linear.effective_bets(half) == pytest.approx(values.sum() ** 2 / (values**2).sum())
    assert 1 < linear.effective_bets(half) < 10
    with pytest.raises(ValueError, match="square"):
        linear.effective_bets(np.ones((2, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        linear.effective_bets(np.array([[1.0, 0.2], [0.5, 1.0]]))


def test_ir_decomposition_is_printed(fit: linear.LinearFit) -> None:
    """Acceptance: the decomposition, in numbers and as the printed text."""
    got = linear.decompose(fit, CONFIG, composite_ic=0.05)
    weights = np.array([fit.weights[name] for name in fit.factors])
    weighted = float(weights @ fit.shrunk.posterior)
    volatility = math.sqrt(float(weights @ fit.covariance @ weights))
    assert got.weighted_ic == pytest.approx(weighted)
    assert got.ic_volatility == pytest.approx(volatility)
    assert got.icir_monthly == pytest.approx(weighted / volatility)
    assert got.icir_annual == pytest.approx(weighted / volatility * math.sqrt(12))
    assert sum(c.share for c in got.factors) == pytest.approx(1.0)
    assert sum(w for _, w, _ in got.families) == pytest.approx(1.0)
    assert sum(s for _, _, s in got.families) == pytest.approx(1.0)
    first = got.factors[0]
    assert first.name == fit.factors[0]
    assert first.part == pytest.approx(first.weight * first.posterior_ic)
    assert (got.bets, got.bets_measured) == (80.0, False)
    assert got.information_ratio == pytest.approx(0.45 * 0.05 * math.sqrt(960))
    text = got.text()
    assert f"refit of {fit.as_of}" in text
    for name in fit.factors:
        assert name in text
    assert "Fundamental law: IR = TC x IC x sqrt(BR)" in text
    assert "80 bets x 12 rebalances = 960 (planning value, not measured)" in text
    assert "IR   before costs             0.70" in text
    assert "expected ICIR" in text
    measured = linear.decompose(fit, CONFIG, composite_ic=0.04, bets=64.0)
    assert measured.bets_measured
    assert "64 bets x 12 rebalances = 768 (measured)" in measured.text()
    assert measured.information_ratio == pytest.approx(0.45 * 0.04 * math.sqrt(768))


# ----------------------------------------------------------------------- monthly refits


def test_monthly_refits_and_the_walk_forward_composite(world: World) -> None:
    first = dt.date(2019, 6, 1)
    fits = linear.refit_monthly(
        world.history,
        world.scores,
        world.scored,
        world.targets,
        world.sessions,
        CATALOGUE,
        CONFIG,
        sample_rows=world.sample_rows,
        sample_weights=world.sample_weights,
        first_refit=first,
    )
    ends = [world.sessions[int(t)] for t in linear.month_end_rows(world.sessions)]
    assert [f.as_of for f in fits] == [day for day in ends if day >= first]
    assert len(fits) >= 12
    assert fits[0].weights == fits[0].target
    for before, after in itertools.pairwise(fits):
        check_fit(after.record, train_end=after.as_of)
        expected = linear.smooth_weights(before.weights, after.target, 0.8)
        assert after.weights == expected
        assert after.record.rows > before.record.rows
    # each session takes the weights of the latest refit made on or before it
    score = linear.walk_forward_composite(fits, world.scores, world.scored, world.sessions)
    days = list(world.sessions)
    start = days.index(fits[0].as_of)
    assert np.isnan(score[:start]).all()
    assert np.isfinite(score[start:, 1:]).all()
    assert np.isnan(score[:, 0]).all()
    third = days.index(fits[2].as_of)
    for row, used in (
        (start, fits[0]),
        (third - 1, fits[1]),
        (third, fits[2]),
        (ROWS - 1, fits[-1]),
    ):
        one = linear.composite(
            {n: p[row : row + 1] for n, p in world.scores.items()},
            used.weights,
            world.scored[row : row + 1],
        )
        np.testing.assert_array_equal(score[row], one[0])
    # out of sample the composite ranks the label
    ic = rank_ic_series(score, world.targets.residual, world.scored, 30)
    assert np.nanmean(ic[start:]) > 0.12
