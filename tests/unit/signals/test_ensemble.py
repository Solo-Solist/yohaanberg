"""Stage D (P3-05): member filter, admission, blend, partial neutralisation with bounded
style exposures, horizon blend, smoothing, the crowding guard, and the whole path."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.common.calendars import TradingCalendar
from bt.common.config import load_config
from bt.eval.pitfalls import audit_causal_features
from bt.factors.preprocess import CrossSection, neutralise, rank_gauss
from bt.signals import ensemble as ens
from bt.signals.config import EnsembleConfig, load_ensemble
from bt.signals.linear import ICHistory
from bt.signals.members import Promotion
from tests.conftest import CONFIG_DIR
from tests.unit.signals.member_fixtures import weekdays

SPEC = load_ensemble(CONFIG_DIR)
NEUTRAL = SPEC.neutralisation
ML = ("gbdt_rank", "gbdt_regression", "mlp")


def promoted(enabled: bool = True) -> Promotion:
    return Promotion(enabled, 1000, 0.8, 0.5, 0.3, 0.01, 0.1, () if enabled else ("no",))


ALL_ON = {name: promoted() for name in ML}


def section(day: dt.date, names: int, rng: np.random.Generator, sectors: int = 6) -> CrossSection:
    code = np.arange(names) % sectors
    return CrossSection(
        day,
        tuple(range(1, names + 1)),
        np.ones(names, dtype=bool),
        tuple(f"S{c}" for c in code),
        tuple(f"M{c // 2}" for c in code),
        rng.normal(10, 1.5, names),
        rng.normal(1, 0.3, names),
        np.zeros(names, dtype=bool),
    )


def history(
    table: dict[str, float | list[float]], months: int = 30, start: int = 2015
) -> ICHistory:
    names = tuple(sorted(table))
    decided = [dt.date(start + m // 12, m % 12 + 1, 25) for m in range(months)]
    ic = np.column_stack([np.broadcast_to(np.array(table[n], dtype=float), months) for n in names])
    return ICHistory(
        names, tuple(decided), tuple(d + dt.timedelta(days=32) for d in decided), ic.copy()
    )


# -------------------------------------------------------------------------------- config


def test_config_is_the_spec() -> None:
    f = SPEC.member_filter
    assert (f.trailing_months, f.min_share_of_median) == (24, 0.5)
    assert (NEUTRAL.sector_strength, NEUTRAL.style_strength) == (1.0, 0.5)
    assert NEUTRAL.styles == ("MOM_12_1", "VOL_252", "BP")
    assert SPEC.blend_shrinkage == 0.5
    g = SPEC.crowding_guard
    assert (g.window_sessions, g.cap_percentile, g.basket_size) == (15, 90.0, 30)
    assert len(set(SPEC.families.values())) == 4
    base = SPEC.model_dump()
    with pytest.raises(ValidationError, match="baseline is not a member"):
        EnsembleConfig.model_validate({**base, "baseline": "other"})
    with pytest.raises(ValidationError, match="not in styles"):
        EnsembleConfig.model_validate(
            {**base, "neutralisation": {**base["neutralisation"], "pending_styles": ("X",)}}
        )
    with pytest.raises(ValidationError, match="longer than"):
        EnsembleConfig.model_validate(
            {**base, "member_filter": {**base["member_filter"], "min_months": 25}}
        )


# ------------------------------------------------------------------------- member filter


def test_filter_drops_below_half_the_median() -> None:
    h = history({"linear": 0.040, "gbdt_rank": 0.050, "gbdt_regression": 0.021, "mlp": 0.014})
    got = ens.filter_members(h, dt.date(2020, 1, 1), SPEC.member_filter)
    assert got.median == pytest.approx(0.0305)
    assert got.dropped == ("mlp",)  # 0.014 < 0.01525; 0.021 stays
    assert got.kept == ("gbdt_rank", "gbdt_regression", "linear")
    assert got.not_judged == ()


def test_filter_uses_the_last_24_known_months() -> None:
    # good for 6 months, then useless for 24
    turned = [0.5] * 6 + [0.0] * 24
    h = history({"linear": 0.04, "gbdt_rank": 0.04, "mlp": turned})
    assert ens.filter_members(h, dt.date(2020, 1, 1), SPEC.member_filter).dropped == ("mlp",)
    # a label finished after the decision date is not used: at 10 known months nobody is judged
    early = ens.filter_members(h, h.known_on[9], SPEC.member_filter)
    assert early.dropped == ()
    assert early.not_judged == ("gbdt_rank", "linear", "mlp")
    assert math.isnan(early.median)


def test_filter_with_a_bad_median_drops_nobody() -> None:
    h = history({"linear": -0.02, "gbdt_rank": -0.03, "mlp": 0.01})
    got = ens.filter_members(h, dt.date(2020, 1, 1), SPEC.member_filter)
    assert got.median == pytest.approx(-0.02)
    assert got.dropped == ()


def test_schedule_applies_from_the_next_session() -> None:
    h = history({"linear": 0.04, "gbdt_rank": 0.04, "mlp": 0.001}, months=13, start=2015)
    days = weekdays(500, dt.date(2015, 1, 1))
    members, decisions = ens.member_schedule(h, days, SPEC.member_filter)
    first = next(d for d in decisions if d.dropped)
    known_12 = h.known_on[11]
    assert first.decided_on >= known_12
    assert (first.decided_on - known_12).days < 31
    row = days.index(first.decided_on)
    assert "mlp" in members[row]
    assert "mlp" not in members[row + 1]
    assert all("mlp" in m for m in members[:row])


# --------------------------------------------------------------------- admission, blend


def test_only_promoted_members_take_part() -> None:
    names = ("linear", *ML)
    assert ens.admitted_members(names, {}, SPEC) == ("linear",)
    some = {"mlp": promoted(), "gbdt_rank": promoted(False)}
    assert ens.admitted_members(names, some, SPEC) == ("linear", "mlp")
    with pytest.raises(ValueError, match="no family"):
        ens.admitted_members(("linear", "lstm"), {}, SPEC)


def test_blend_is_equal_across_families() -> None:
    rng = np.random.default_rng(1)
    a, b, c = (rng.standard_normal((2, 40)) for _ in range(3))
    families = {"a": "one", "b": "one", "c": "two"}
    got = ens.blend_members({"a": a, "b": b, "c": c}, [("a", "b", "c"), ("b", "c")], families)
    ra, rb, rc = (ens.rank_gauss_rows(p) for p in (a, b, c))
    np.testing.assert_allclose(got[0], 0.25 * ra[0] + 0.25 * rb[0] + 0.5 * rc[0])
    np.testing.assert_allclose(got[1], 0.5 * rb[1] + 0.5 * rc[1])
    # the scale of a member does not matter
    np.testing.assert_allclose(
        ens.blend_members({"a": 100 * a, "c": c}, [("a", "c")] * 2, families),
        ens.blend_members({"a": a, "c": c}, [("a", "c")] * 2, families),
    )
    hole = a.copy()
    hole[0, 3] = np.nan
    with pytest.raises(ValueError, match="different names on row 0"):
        ens.blend_members({"a": hole, "c": c}, [("a", "c")] * 2, families)
    with pytest.raises(ValueError, match="no member is in use on row 1"):
        ens.blend_members({"a": a}, [("a",), ("c",)], families)


# ------------------------------------------------------------------------ neutralisation


def loose(**change: float) -> ens.NeutralisationConfig:
    return NEUTRAL.model_copy(update={"max_style_exposure": 1.0, **change})


def test_partial_neutralisation_is_the_formula() -> None:
    """Sector means gone, the within-sector slope on every style halved."""
    rng = np.random.default_rng(2)
    n = 300
    sec = section(dt.date(2020, 1, 1), n, rng)
    styles = {"MOM_12_1": rng.standard_normal(n), "VOL_252": rng.standard_normal(n)}
    code = np.arange(n) % 6
    p = (
        rng.standard_normal(n)
        + 0.5 * styles["MOM_12_1"]
        - 0.3 * (sec.log_mcap - 10)
        + 0.4 * (code == 2)
    )
    _, matrix = ens.style_matrix(sec, styles, np.ones(n, dtype=bool))
    dummies = (code[:, None] == np.arange(6)).astype(float)
    design = np.column_stack([dummies, matrix])
    beta = np.linalg.lstsq(design, p, rcond=None)[0]
    inside = matrix - dummies @ (dummies.T @ matrix / dummies.sum(axis=0)[:, None])
    residual = p - design @ beta
    expected = residual + 0.5 * inside @ beta[6:]
    got = ens.neutralise_partly(p, sec, styles, loose())
    np.testing.assert_allclose(got.values, rank_gauss(expected))
    assert got.style_strength == 0.5
    # both strengths 1: the full residual of the preprocessing regression
    full = ens.neutralise_partly(
        p, sec, {}, loose(style_strength=1.0).model_copy(update={"styles": ()})
    )
    np.testing.assert_allclose(
        full.values,
        rank_gauss(neutralise(p, sectors=sec.sector, log_mcap=sec.log_mcap, beta=sec.beta)),
        atol=1e-2,  # styles are winsorised here
    )


def test_style_exposures_are_bounded() -> None:
    """Acceptance: whatever the signal is made of, no style exposure of the result is
    above the bound; half strength alone does not guarantee that."""
    rng = np.random.default_rng(3)
    n, over = 400, 0
    for _ in range(40):
        sec = section(dt.date(2020, 1, 1), n, rng)
        styles = {"MOM_12_1": rng.standard_normal(n), "VOL_252": rng.standard_normal(n)}
        styles["VOL_252"] += 0.6 * styles["MOM_12_1"]
        mix = rng.normal(0, 1.5, 4)
        z = ens.style_matrix(sec, styles, np.ones(n, dtype=bool))[1]
        p = z @ mix + rng.standard_normal(n)
        got = ens.neutralise_partly(p, sec, styles, NEUTRAL)
        assert max(abs(v) for v in got.after.values()) <= NEUTRAL.max_style_exposure
        assert got.style_strength >= 0.5
        plain = ens.neutralise_partly(p, sec, styles, loose())
        over += max(abs(v) for v in plain.after.values()) > NEUTRAL.max_style_exposure
        # the exposures reported are those of the values returned
        assert got.after["MOM_12_1"] == pytest.approx(
            np.corrcoef(got.values, z[:, 2])[0, 1], abs=1e-9
        )
        for s in range(6):
            assert abs(got.values[np.arange(n) % 6 == s].mean()) < 0.12
    assert over > 10
    # a signal that is one style and nothing else keeps nothing of it
    pure = ens.neutralise_partly(z[:, 2] + 1e-6 * rng.standard_normal(n), sec, styles, NEUTRAL)
    assert abs(pure.after["MOM_12_1"]) <= NEUTRAL.max_style_exposure


def test_neutralisation_inputs() -> None:
    rng = np.random.default_rng(4)
    sec = section(dt.date(2020, 1, 1), 60, rng)
    p = rng.standard_normal(60)
    p[5] = np.nan
    with pytest.raises(ValueError, match="VOL_252"):
        ens.neutralise_partly(p, sec, {"MOM_12_1": p}, NEUTRAL)
    # BP is pending: not needed, and not used when passed
    styles = {name: rng.standard_normal(60) for name in ("MOM_12_1", "VOL_252")}
    styles["VOL_252"][7] = np.nan  # a name without a style counts as average
    got = ens.neutralise_partly(p, sec, styles, NEUTRAL)
    assert np.isnan(got.values[5])
    assert np.isfinite(np.delete(got.values, 5)).all()
    assert set(got.after) == {"LOG_MCAP", "BETA", "MOM_12_1", "VOL_252"}
    nobody = ens.neutralise_partly(np.full(60, np.nan), sec, styles, NEUTRAL)
    assert np.isnan(nobody.values).all()


# ---------------------------------------------------------------------- horizons and time


def test_horizon_blend_and_reestimate() -> None:
    manual = load_config(CONFIG_DIR).horizons.blend_manual_mode
    panels = {h: np.full((1, 3), float(h)) for h in manual}
    got = ens.blend_horizons(panels, manual)
    np.testing.assert_allclose(got, 0.1 * 5 + 0.675 * 21 + 0.225 * 63)
    with pytest.raises(ValueError, match="weights for"):
        ens.blend_horizons({5: panels[5]}, manual)
    with pytest.raises(ValueError, match="sum to 1"):
        ens.blend_horizons(panels, {5: 0.5, 21: 0.6, 63: 0.1})
    # IC shares 0.25, 0.75, 0 -> half way back to the initial weights
    new = ens.reestimate_blend({5: 0.01, 21: 0.03, 63: -0.02}, manual, 0.5)
    assert new == pytest.approx({5: 0.175, 21: 0.7125, 63: 0.1125})
    assert ens.reestimate_blend({5: -1.0, 21: -1.0, 63: 0.0}, manual, 0.5) == manual
    with pytest.raises(ValueError, match="finite"):
        ens.reestimate_blend({5: float("nan"), 21: 0.0, 63: 0.0}, manual, 0.5)


def test_smoothing_half_life_and_gaps() -> None:
    step = np.zeros((40, 2))
    step[20:, 0] = 1.0
    step[:25, 1] = np.nan  # joins on row 25
    step[25:, 1] = 2.0
    step[30, 1] = np.nan
    got = ens.smooth(step, 5)
    assert got[24, 0] == pytest.approx(0.5, abs=0.03)  # half the step after 5 sessions
    assert np.isnan(got[:25, 1]).all()
    assert np.isnan(got[30, 1])
    np.testing.assert_allclose(got[[25, 29, 31], 1], 2.0)
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((300, 50))
    raw = np.abs(np.diff(noise, axis=0)).mean()
    assert np.abs(np.diff(ens.smooth(noise, 5), axis=0)).mean() < 0.25 * raw


# ------------------------------------------------------------------------ crowding guard


def test_crowding_guard_fixture() -> None:
    """Acceptance. 100 names, scores 0..99. The basket is names 95..99; 98 and 99 are
    in the top decile without momentum too, the other three on momentum alone."""
    rows, names = 40, 100
    score = np.tile(np.arange(names, dtype=float), (rows, 1))
    without = score.copy()
    without[:, 95:98] = [10.0, 11.0, 12.0]
    basket = np.zeros((rows, names), dtype=bool)
    basket[:, 95:] = True
    days = 30 - np.arange(rows)  # the rebalance is on row 30
    to_go = np.where(days >= 0, days, -1)
    got = ens.crowding_guard(score, without, basket, to_go, window=15, percentile=90.0)
    limit = np.percentile(np.arange(100), 90)
    inside = (to_go >= 1) & (to_go <= 15)
    assert np.flatnonzero(inside).tolist() == list(range(15, 30))
    assert got.capped[inside][:, 95:98].all()
    assert got.capped.sum() == 15 * 3
    np.testing.assert_array_equal(got.score[inside][:, 95:98], limit)
    # nothing else moves: other names, own-merit names, days outside the window
    np.testing.assert_array_equal(got.score[~got.capped], score[~got.capped])
    np.testing.assert_allclose(got.overlap, 1.0)
    half = basket.copy()
    half[:, :5] = True
    np.testing.assert_allclose(
        ens.crowding_guard(score, without, half, to_go, window=15, percentile=90.0).overlap, 0.5
    )
    hole = without.copy()
    hole[20, 3] = np.nan
    with pytest.raises(ValueError, match="no score without momentum on row 20"):
        ens.crowding_guard(score, hole, basket, to_go, window=15, percentile=90.0)
    with pytest.raises(ValueError, match="projected has shape"):
        ens.crowding_guard(score, without, basket[:5], to_go, window=15, percentile=90.0)


def test_projected_basket() -> None:
    rng = np.random.default_rng(7)
    momentum = rng.standard_normal((3, 50))
    eligible = np.ones((3, 50), dtype=bool)
    eligible[:, :10] = False
    got = ens.projected_basket(momentum, eligible, size=12)
    assert got.sum(axis=1).tolist() == [12, 12, 12]
    assert not got[:, :10].any()
    for t in range(3):
        assert momentum[t, got[t]].min() > momentum[t, eligible[t] & ~got[t]].max()


def test_sessions_to_rebalance() -> None:
    calendar = TradingCalendar.from_seed(CONFIG_DIR / "calendars")
    days = calendar.sessions_in_range(dt.date(2025, 12, 1), dt.date(2025, 12, 31))
    target = dt.date(2025, 12, 30)
    got = ens.sessions_to_rebalance(days, [target, dt.date(2025, 6, 30)], calendar)
    row = days.index(target)
    assert got[row] == 0
    assert got[row - 1] == 1
    np.testing.assert_array_equal(got[: row + 1], np.arange(row, -1, -1))
    assert (got[row + 1 :] == -1).all()


# ------------------------------------------------------------------------- the whole path


class World:
    """60 sessions, 120 names, 4 members, 3 horizons. Every member sees the same alpha and
    the same share of momentum, plus noise of its own."""

    ROWS, NAMES = 60, 120

    def __init__(self) -> None:
        rng = np.random.default_rng(6)
        shape = (self.ROWS, self.NAMES)
        self.days = weekdays(self.ROWS, dt.date(2020, 3, 2))
        base = section(self.days[0], self.NAMES, rng)
        self.sections = [replace(base, day=day) for day in self.days]
        momentum = np.broadcast_to(rng.standard_normal(self.NAMES), shape).copy()
        alpha = np.broadcast_to(rng.standard_normal(self.NAMES), shape)
        self.styles = {"MOM_12_1": momentum, "VOL_252": rng.standard_normal(shape)}
        self.with_mom, self.without = {}, {}
        for h in (5, 21, 63):
            noise = {m: 1.2 * rng.standard_normal(shape) for m in ("linear", *ML)}
            self.without[h] = {m: alpha + e for m, e in noise.items()}
            self.with_mom[h] = {m: alpha + 1.5 * momentum + e for m, e in noise.items()}
        ics = {"linear": 0.04, "gbdt_rank": 0.05, "gbdt_regression": 0.05, "mlp": 0.001}
        self.histories = {h: history(ics, months=30, start=2017) for h in (5, 21, 63)}
        order = np.argsort(-momentum[0])[:10]
        self.basket = np.zeros(shape, dtype=bool)
        self.basket[:, order] = True
        self.to_go = np.where(np.arange(self.ROWS) <= 50, 50 - np.arange(self.ROWS), -1)

    def run(self, rows: int | None = None, *, guard: bool = True) -> ens.EnsembleResult:
        n = rows or self.ROWS
        horizons = load_config(CONFIG_DIR).horizons

        def cut(panels: dict[int, dict[str, np.ndarray]]) -> dict[int, dict[str, np.ndarray]]:
            return {h: {m: p[:n] for m, p in by.items()} for h, by in panels.items()}

        return ens.ensemble_score(
            cut(self.with_mom),
            self.histories,
            self.sections[:n],
            {name: p[:n] for name, p in self.styles.items()},
            ALL_ON,
            SPEC,
            horizon_weights=horizons.blend_manual_mode,
            half_life=horizons.signal_smoothing_half_life_sessions,
            crowding=ens.Crowding(cut(self.without), self.basket[:n], self.to_go[:n])
            if guard
            else None,
        )


@pytest.fixture(scope="module")
def world() -> World:
    return World()


def test_whole_path(world: World) -> None:
    got = world.run(guard=False)
    assert got.members == ("gbdt_rank", "gbdt_regression", "linear", "mlp")
    assert all(d.dropped == ("mlp",) for d in got.decisions[21])
    assert got.score.shape == (world.ROWS, world.NAMES)
    np.testing.assert_allclose(got.score.mean(axis=1), 0, atol=1e-9)
    # bounded after the blend and the smoothing too, where averaging had raised it
    for row in got.bounded:
        assert max(abs(v) for v in row.after.values()) <= NEUTRAL.max_style_exposure
    assert max(row.before["MOM_12_1"] for row in got.bounded) > NEUTRAL.max_style_exposure
    # the guard takes names down, only in the window
    guarded = world.run()
    assert guarded.guarded is not None
    changed = (guarded.score != got.score).any(axis=1)
    np.testing.assert_array_equal(guarded.score < got.score, guarded.guarded.capped)
    assert not changed[:35].any()
    assert not changed[50:].any()


def test_whole_path_needs_its_inputs(world: World) -> None:
    kwargs = {"horizon_weights": {21: 1.0}, "half_life": 5.0}
    panels = {21: {"mlp": world.with_mom[21]["mlp"]}}
    histories = {21: world.histories[21]}
    with pytest.raises(ValueError, match="no predictions of the baseline"):
        ens.ensemble_score(panels, histories, world.sections, world.styles, ALL_ON, SPEC, **kwargs)
    with pytest.raises(ValueError, match="one IC history per horizon"):
        ens.ensemble_score(panels, {}, world.sections, world.styles, ALL_ON, SPEC, **kwargs)
    # without a promotion only the baseline is left
    only = ens.ensemble_score(
        {21: world.with_mom[21]}, histories, world.sections, world.styles, {}, SPEC, **kwargs
    )
    assert only.members == ("linear",)


@pytest.mark.pitfall("P1")
def test_p1_the_score_of_a_day_does_not_need_later_days(world: World) -> None:
    def compute(n: int) -> dict[str, np.ndarray]:
        return {"score": world.run(n).score}

    assert audit_causal_features(compute, world.ROWS, samples=5, shortest=5) == []
