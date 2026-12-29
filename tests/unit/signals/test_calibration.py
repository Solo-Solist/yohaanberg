"""P3-06: probabilities, expected returns, labels. Synthetic scores with a known IC."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import norm

from bt.eval.pitfalls import audit_causal_features
from bt.factors.config import load_factors
from bt.factors.preprocess import LeakageError, rank_gauss
from bt.signals.calibration import (
    BOTTOM,
    MID,
    NO_CLASS,
    TOP,
    Calibrated,
    FloatArray,
    IsotonicMap,
    MapCheck,
    Refit,
    _alerts,
    calibrate,
    check_map,
    fit_isotonic,
    fit_logistic,
    residual_volatility,
    tercile_classes,
    with_mid,
)
from bt.signals.config import CalibrationConfig, load_calibration
from bt.signals.labels import (
    Labels,
    Thresholds,
    acceptance,
    assign_labels,
    combine_filters,
    freeze_thresholds,
    load_thresholds,
    tune_thresholds,
)
from bt.signals.targets import Targets
from tests.conftest import CONFIG_DIR
from tests.unit.signals.member_fixtures import weekdays

SPEC: CalibrationConfig = load_calibration(CONFIG_DIR)
LINEAR = load_factors(CONFIG_DIR).linear
P, R, L = SPEC.probabilities, SPEC.expected_return, SPEC.labels
ROWS, NAMES, H, DAILY_VOL = 1500, 300, 21, 0.018
CUT = norm.ppf(2 / 3)


def make_targets(residual: FloatArray) -> Targets:
    residual = residual.copy()
    residual[len(residual) - H - 1 :] = np.nan
    ranked = np.full_like(residual, np.nan)
    return Targets(H, 1, residual, residual, ranked, np.ones(residual.shape, dtype=bool))


class Market:
    """Residual return = vol x sqrt(21) x (ic x score + noise)."""

    def __init__(self, ic: float, seed: int = 5) -> None:
        rng = np.random.default_rng(seed)
        self.sessions = weekdays(ROWS, dt.date(2012, 1, 2))
        self.score = np.vstack([rank_gauss(row) for row in rng.standard_normal((ROWS, NAMES))])
        noise = math.sqrt(1 - ic**2) * rng.standard_normal((ROWS, NAMES))
        self.residual = DAILY_VOL * math.sqrt(H) * (ic * self.score + noise)
        self.volatility = np.full((ROWS, NAMES), DAILY_VOL)

    def run(self, rows: int = ROWS) -> Calibrated:
        return calibrate(
            self.score[:rows],
            {H: make_targets(self.residual[:rows])},
            self.volatility[:rows],
            self.sessions[:rows],
            SPEC,
            LINEAR,
        )


@pytest.fixture(scope="module")
def strong() -> Market:
    return Market(0.25)


@pytest.fixture(scope="module")
def strong_path(strong: Market) -> Calibrated:
    return strong.run()


def true_top(score: FloatArray, ic: float) -> FloatArray:
    out: FloatArray = norm.cdf((ic * score - CUT) / math.sqrt(1 - ic**2))
    return out


# --------------------------------------------------------------------------- classes, maps


def test_terciles_are_thirds_of_the_names_with_an_outcome() -> None:
    row = np.append(np.arange(30.0), np.nan)
    classes = tercile_classes(np.vstack([row, np.where(row < 29, row, np.nan)]), 30)
    assert classes[0].tolist() == [BOTTOM] * 10 + [MID] * 10 + [TOP] * 10 + [NO_CLASS]
    assert (classes[1] == NO_CLASS).all()  # 29 names are too few


def test_isotonic_map_is_monotone_and_close_to_the_truth() -> None:
    rng = np.random.default_rng(1)
    score = rng.standard_normal(36_000)
    hit = (rng.random(36_000) < true_top(score, 0.1)).astype(float)
    grid = np.linspace(-4, 4, 801)
    up = fit_isotonic(score, hit, increasing=True, config=P)(grid)
    assert (np.diff(up) >= -1e-12).all()
    inner = np.abs(grid) < 2
    assert np.abs(up - true_top(grid, 0.1))[inner].max() < 0.03
    assert (np.diff(fit_isotonic(score, -hit, increasing=False, config=P)(grid)) <= 1e-12).all()


def test_the_kernel_average_is_exact() -> None:
    knots, values = np.array([-1.0, 0.0, 0.02, 1.0]), np.array([0.2, 0.3, 0.4, 0.45])
    smooth = IsotonicMap(knots, values, 0.05)
    for x in (-3.0, -1.01, 0.0, 0.01, 0.7, 1.0, 2.0):
        fine = x + 0.05 * ((np.arange(20_000) + 0.5) / 20_000 - 0.5)
        assert smooth(np.array([x]))[0] == pytest.approx(
            np.interp(fine, knots, values).mean(), abs=1e-8
        )
    assert IsotonicMap(np.array([0.3]), np.array([0.4]), 0.05)(np.array([-9.0, 9.0])).tolist() == (
        pytest.approx([0.4, 0.4])
    )


def test_a_few_extreme_scores_do_not_get_probability_one() -> None:
    rng = np.random.default_rng(2)
    score = np.sort(rng.standard_normal(6000))
    hit = (rng.random(6000) < 1 / 3).astype(float)
    hit[-8:] = 1.0
    assert fit_isotonic(score, hit, increasing=True, config=P)(np.array([5.0]))[0] < 0.6


def test_logistic_map_recovers_its_parameters_and_never_slopes_the_wrong_way() -> None:
    rng = np.random.default_rng(3)
    score = rng.standard_normal(40_000)
    hit = (rng.random(40_000) < 1 / (1 + np.exp(0.7 - 0.3 * score))).astype(float)
    fit = fit_logistic(score, hit, increasing=True)
    assert (fit.intercept, fit.slope) == pytest.approx((-0.7, 0.3), abs=0.04)
    flat = fit_logistic(score, hit, increasing=False)
    assert flat.slope == 0.0
    assert flat(np.array([-2.0, 2.0])) == pytest.approx([hit.mean()] * 2, abs=1e-3)
    separated = fit_logistic(np.array([-1.0, -2.0, 1.0, 2.0]), np.array([0.0, 0, 1, 1]),
                             increasing=True)  # fmt: skip
    assert math.isfinite(separated.slope)


def test_mid_keeps_its_floor() -> None:
    top, mid, bottom = with_mid(np.array([0.6, 0.3]), np.array([0.6, 0.3]), 0.05)
    assert mid == pytest.approx([0.05, 0.4])
    assert top == pytest.approx([0.475, 0.3])
    assert top + mid + bottom == pytest.approx([1, 1])


# ------------------------------------------------------------------------- the whole path


def test_out_of_sample_probabilities_pass_t16(strong: Market, strong_path: Calibrated) -> None:
    config = SPEC.acceptance.model_copy(update={"hit_rate_since": strong.sessions[0]})
    classes = tercile_classes(make_targets(strong.residual).residual, P.min_names)
    result = acceptance(strong_path, label(strong_path), classes, strong.sessions, config)
    assert result.passed, result.failures
    assert result.log_loss < math.log(3)
    assert sum(result.reliability["top"].counts) == int(
        (np.isfinite(strong_path.top) & (classes != NO_CLASS)).sum()
    )
    methods = [refit.method for refit in strong_path.refits]
    assert methods[0] == "logistic"
    assert methods[-1] == "isotonic"
    total = strong_path.top + strong_path.mid + strong_path.bottom
    assert np.nanmax(np.abs(total - 1)) < 1e-12


def test_t16_fails_when_the_score_stops_working() -> None:
    market = Market(0.25)
    market.residual[900:] *= -1  # the score now ranks names the wrong way round
    path = market.run()
    classes = tercile_classes(make_targets(market.residual).residual, P.min_names)
    late = np.arange(ROWS) >= 900
    classes[~late] = NO_CLASS
    config = SPEC.acceptance.model_copy(update={"hit_rate_since": market.sessions[0]})
    failures = " ".join(acceptance(path, label(path), classes, market.sessions, config).failures)
    assert "ECE of P(top)" in failures
    assert "Brier skill of P(bottom)" in failures
    assert "hit rate" in failures
    assert path.alerts  # the realised returns leave the formula too


def test_expected_return_is_ic_times_volatility_times_score(
    strong: Market, strong_path: Calibrated
) -> None:
    last = strong_path.refits[-1]
    ic = last.ic[H]
    assert ic.estimate == pytest.approx(0.25, abs=0.03)
    assert ic.posterior == pytest.approx(ic.kappa * ic.estimate)
    row = ROWS - 1
    expected = ic.posterior * DAILY_VOL * math.sqrt(H) * np.clip(strong.score[row], -3, 3)
    assert strong_path.expected[H][row] == pytest.approx(expected)
    assert not strong_path.alerts
    assert last.check is not None
    assert max(last.check.gaps) < 0.25


def test_a_score_that_loses_has_no_expected_return() -> None:
    path = Market(-0.2).run()
    assert path.refits[-1].ic[H].posterior == 0.0
    assert np.nanmax(np.abs(path.expected[H])) == 0.0
    # Monotone maps the right way round leave nothing but the base rate.
    assert np.nanmax(path.top) - np.nanmin(path.top) < 0.05
    assert not (label(path).label == "BUY").any()


@pytest.mark.pitfall("P1")
@pytest.mark.pitfall("P20")
def test_nothing_after_a_date_changes_its_probabilities(strong: Market) -> None:
    def compute(rows: int) -> dict[str, FloatArray]:
        path = strong.run(rows)
        return {"top": path.top, "bottom": path.bottom, "expected": path.expected[H]}

    assert not audit_causal_features(compute, ROWS, samples=5, shortest=600, tolerance=1e-12)


@pytest.mark.pitfall("P1", catches=True)
def test_a_map_fitted_on_the_whole_sample_is_caught(strong: Market) -> None:
    def compute(rows: int) -> dict[str, FloatArray]:
        top = strong.run(rows).refits[-1].top
        return {"top": top(strong.score[:rows])}

    assert audit_causal_features(compute, ROWS, samples=3, shortest=600, tolerance=1e-12)


def test_a_refit_uses_labels_complete_by_its_month_end(strong_path: Calibrated) -> None:
    for refit in strong_path.refits:
        assert refit.record.fit_end <= refit.as_of


def test_residual_volatility_matches_its_definition() -> None:
    returns = np.random.default_rng(4).normal(0, 0.02, (80, 2))
    returns[40:75, 1] = np.nan
    out = residual_volatility(returns, R)
    assert np.isnan(out[40]).all()
    assert out[41, 0] == pytest.approx(returns[:42, 0].std(ddof=1))
    assert out[79, 0] == pytest.approx(returns[17:, 0].std(ddof=1))
    assert np.isnan(out[79, 1])


def test_alert_needs_three_months_in_a_row_at_the_same_end() -> None:
    def refits(tops: list[float], bottoms: list[float]) -> list[Refit]:
        out = []
        for i, (top, bottom) in enumerate(zip(tops, bottoms, strict=True)):
            check = MapCheck(np.array([-1.0, 1.0]), np.array([-1 - bottom, 1 + top]))
            out.append(Refit(dt.date(2020, i + 1, 28), None, "isotonic", None, None, {}, check))  # type: ignore[arg-type]
        return out

    assert _alerts(refits([0.6, 0.6, 0.4, 0.6, 0.6, 0.6], [0] * 6), R) == (dt.date(2020, 6, 28),)
    assert _alerts(refits([0.6, 0, 0.6], [0, 0.6, 0]), R) == ()


def test_check_map_buckets_by_score() -> None:
    score = np.arange(40.0)
    check = check_map(score, score * 2, score, 0.5, 20)
    assert check.formula[[0, -1]].tolist() == [0.5, 38.5]
    assert check.empirical[[0, -1]].tolist() == [0.5, 38.5]


# --------------------------------------------------------------------------------- labels

FREE = np.zeros((ROWS, NAMES), dtype=bool)
CHEAP = np.full((ROWS, NAMES), 0.0001)
STARTING = Thresholds(
    buy=L.buy, avoid=L.avoid, tuned_from=L.tune_from, tuned_to=L.tune_to,
    buy_share=0.15, avoid_share=0.15,
)  # fmt: skip


def label(path: Calibrated) -> Labels:
    return assign_labels(path, CHEAP, FREE, STARTING, L)


def one_row(top: list[float], bottom: list[float], expected: list[float]) -> Calibrated:
    t, b = np.array([top]), np.array([bottom])
    return Calibrated(t, 1 - t - b, b, {H: np.array([expected])}, (), ())


def test_label_rules() -> None:
    nan = math.nan
    path = one_row(
        [0.42, 0.42, 0.42, 0.41, 0.26, 0.45, nan, nan, 0.50],
        [0.26, 0.26, 0.27, 0.26, 0.42, 0.20, nan, nan, 0.20],
        [0.02, 0.015, 0.02, 0.02, -0.02, 0.02, nan, nan, nan],
    )
    filtered = np.array([[False] * 5 + [True, False, True, False]])
    out = assign_labels(path, np.full((1, 9), 0.01), filtered, STARTING, L)
    assert out.label[0].tolist() == [
        "BUY", "HOLD", "HOLD", "HOLD", "AVOID", "AVOID", "", "AVOID", "HOLD",
    ]  # fmt: skip
    assert out.share("AVOID") == pytest.approx(3 / 8)


def test_confidence_levels() -> None:
    path = one_row([0.39, 0.40, 0.46, 0.30], [0.3, 0.3, 0.2, 0.35], [0.0] * 4)
    zero = np.zeros((1, 4))
    out = assign_labels(path, zero, zero.astype(bool), STARTING, L)
    assert out.level[0].tolist() == ["Low", "Med", "High", "Low"]
    assert out.confidence[0, 3] == pytest.approx(0.35 - 1 / 3)


def tuning_window(market: Market) -> int:
    return sum(day <= L.tune_to for day in market.sessions)


@pytest.mark.parametrize("ic", [0.25, 0.10])
def test_tuned_thresholds_give_the_target_shares(ic: float) -> None:
    market = Market(ic)
    n = tuning_window(market)
    assert n == ROWS
    path = market.run()
    tuned = tune_thresholds(path, CHEAP, FREE, market.sessions, L)
    assert (tuned.buy_share, tuned.avoid_share) == pytest.approx((0.15, 0.15), abs=0.02)
    labels = assign_labels(path, CHEAP, FREE, tuned, L)
    assert labels.share("BUY") == pytest.approx(tuned.buy_share)
    assert labels.share("AVOID") == pytest.approx(tuned.avoid_share)


def test_hard_filters_count_towards_the_avoid_share(strong_path: Calibrated) -> None:
    filtered = FREE.copy()
    filtered[:, :30] = True
    sessions = weekdays(ROWS, dt.date(2012, 1, 2))
    tuned = tune_thresholds(strong_path, CHEAP, filtered, sessions, L)
    assert tuned.avoid_share == pytest.approx(0.15, abs=0.02)
    assert tuned.avoid.strong > tuned.buy.strong


def test_costs_can_put_the_buy_share_out_of_reach(strong: Market, strong_path: Calibrated) -> None:
    dear = np.full((ROWS, NAMES), 0.025)
    tuned = tune_thresholds(strong_path, dear, FREE, strong.sessions, L)
    assert tuned.buy_share < 0.10


def test_at_a_realistic_ic_the_starting_thresholds_never_fire() -> None:
    """Finding (ADR 0052): with an IC of 0.05, P(top) = 0.42 needs a score of 4.6."""
    market = Market(0.05)
    path = market.run()
    settled = np.zeros((ROWS, 1), dtype=bool)
    settled[-400:] = True  # past the short, noisy first fits
    out = assign_labels(path, CHEAP, FREE, STARTING, L).label
    assert ((out == "BUY") & settled).sum() / (400 * NAMES) < 0.005
    needed = (norm.ppf(0.42) * math.sqrt(1 - 0.05**2) + CUT) / 0.05
    assert needed == pytest.approx(4.6, abs=0.1)
    # Even the best 15% of names land in the top third only about 36% of the time.
    best = norm.ppf(1 - (np.arange(1500) + 0.5) / 10_000)
    assert true_top(best, 0.05).mean() == pytest.approx(0.362, abs=0.002)
    assert true_top(best, 0.08).mean() < SPEC.acceptance.min_buy_hit_rate


def test_tuning_refuses_later_sessions(strong_path: Calibrated) -> None:
    sessions = weekdays(ROWS, dt.date(2014, 1, 1))
    with pytest.raises(LeakageError, match=r"2010-01-01\.\.2018-12-31 only"):
        tune_thresholds(strong_path, CHEAP, FREE, sessions, L)


def test_thresholds_are_frozen_once(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    freeze_thresholds(path, STARTING)
    assert load_thresholds(path) == STARTING
    with pytest.raises(FileExistsError):
        freeze_thresholds(path, STARTING)


def test_filters_combine() -> None:
    a, b = np.array([[True, False, False]]), np.array([[False, True, False]])
    assert combine_filters({"pledge": a, "surveillance": b}).tolist() == [[True, True, False]]
    with pytest.raises(ValueError, match="at least one"):
        combine_filters({})


def test_the_acceptance_can_only_be_tightened() -> None:
    raw = SPEC.model_dump()
    for section, key, value in (
        ("acceptance", "max_ece", 0.05),
        ("acceptance", "min_buy_hit_rate", 0.35),
        ("labels", "tune_to", dt.date(2020, 1, 1)),
        ("labels", "buy", {"strong": 0.30, "weak": 0.26}),
    ):
        changed = {**raw, section: {**raw[section], key: value}}
        with pytest.raises(ValidationError):
            CalibrationConfig.model_validate(changed)
