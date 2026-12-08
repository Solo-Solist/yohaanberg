"""Tree members (P3-03): the training window and its purge (pitfall P21), the two kinds
of model on a synthetic market whose payoff a linear model cannot see, reproducibility,
what a refit may know (P20), and the promotion rule of spec 04 T14."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.eval.validation import cv
from bt.factors.preprocess import LeakageError, check_fit, rank_gauss
from bt.signals import gbdt
from bt.signals.config import MembersConfig, load_members
from bt.signals.linear import Samples, mean_date_rank_ic, ridge_coefficients
from tests.conftest import CONFIG_DIR

SPEC: MembersConfig = load_members(CONFIG_DIR)
# The spec's window (7 years, 24 months) and tree settings need a market the tests do
# not have; the copies below go around the schema, which refuses a shorter window.
CONFIG = SPEC.model_copy(
    update={
        "window": SPEC.window.model_copy(
            update={"min_train_sessions": 400, "validation_sessions": 200}
        ),
        "gbdt": SPEC.gbdt.model_copy(
            update={
                "learning_rate": 0.1,
                "max_rounds": 150,
                "early_stopping_rounds": 20,
                "min_data_in_leaf": 100,
            }
        ),
    }
)
H, ROWS, NAMES, STEP = 21, 1100, 150, 5
FEATURES = ("A", "B", "C", "D", "E")
AS_OF_ROW = 900


def weekdays(count: int, start: dt.date = dt.date(2014, 1, 1)) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


class Market:
    """Label = 0.2 A + 0.35 (B^2 - 1) / sqrt(2) + 0.3 C x D + noise: one linear term, a
    U shape and an interaction. E pays nothing."""

    def __init__(self) -> None:
        rng = np.random.default_rng(17)
        self.sessions = weekdays(ROWS)
        self.scores = {name: rng.standard_normal((ROWS, NAMES)) for name in FEATURES}
        s = self.scores
        raw = (
            0.2 * s["A"]
            + 0.35 * (s["B"] ** 2 - 1) / math.sqrt(2)
            + 0.3 * s["C"] * s["D"]
            + rng.standard_normal((ROWS, NAMES))
        )
        self.label = np.vstack([rank_gauss(row) for row in raw])
        self.scored = np.ones((ROWS, NAMES), dtype=bool)
        self.scored[:, 0] = False

    def samples(self, first: int, known_by: int) -> Samples:
        """Every STEP-th session from ``first`` whose label is complete at ``known_by``."""
        rows = [t for t in range(first, ROWS, STEP) if t + 1 + H <= known_by]
        names = np.flatnonzero(self.scored[0])
        t0 = np.repeat(np.array(rows, dtype=np.int64), len(names))
        x = np.column_stack(
            [np.concatenate([self.scores[f][t, names] for t in rows]) for f in FEATURES]
        )
        y = np.concatenate([self.label[t, names] for t in rows])
        return Samples(
            FEATURES,
            x,
            y,
            np.ones(len(y)),
            t0,
            t0 + 1 + H,
            self.sessions[rows[0]],
            self.sessions[rows[-1] + 1 + H],
        )


@pytest.fixture(scope="module")
def market() -> Market:
    return Market()


@pytest.fixture(scope="module")
def train(market: Market) -> Samples:
    return market.samples(0, AS_OF_ROW)


@pytest.fixture(scope="module")
def later(market: Market) -> Samples:
    """Samples decided after the refit date: out of sample for it."""
    return market.samples(AS_OF_ROW + STEP, ROWS - 1)


@pytest.fixture(scope="module")
def members(market: Market, train: Samples) -> gbdt.Members:
    return gbdt.fit_members(train, CONFIG, as_of=market.sessions[AS_OF_ROW])


# -------------------------------------------------------------------------------- config


def test_config_is_the_spec() -> None:
    assert (SPEC.window.min_train_sessions, SPEC.window.validation_sessions) == (1764, 504)
    g = SPEC.gbdt
    assert (g.num_leaves, g.max_depth, g.learning_rate) == (31, 6, 0.02)
    assert (g.max_rounds, g.early_stopping_rounds, g.min_data_in_leaf) == (3000, 200, 500)
    assert (g.feature_fraction, g.bagging_fraction, g.bagging_freq, g.lambda_l2) == (
        0.6,
        0.7,
        1,
        10.0,
    )
    assert g.monotone == {}
    r = SPEC.rank
    assert (r.relevance_levels, r.truncation_level, r.ndcg_at) == (5, 60, 50)
    p = SPEC.promotion
    assert (p.since, p.min_ir_gain, p.max_p_value, p.max_pbo) == (
        dt.date(2018, 1, 1),
        0.10,
        0.10,
        0.20,
    )
    base = SPEC.model_dump()
    for section, change in (
        ("window", {"min_train_sessions": 1000}),  # 7 years is the least
        ("window", {"validation_sessions": 250}),
        ("gbdt", {"max_rounds": 5000}),
        ("gbdt", {"monotone": {"A": 2}}),
        ("promotion", {"min_ir_gain": 0.05}),  # T14 can be tightened, not loosened
        ("promotion", {"max_p_value": 0.2}),
        ("promotion", {"max_pbo": 0.5}),
    ):
        with pytest.raises(ValidationError):
            MembersConfig.model_validate({**base, section: {**base[section], **change}})
    MembersConfig.model_validate({**base, "promotion": {**base["promotion"], "max_pbo": 0.1}})


# -------------------------------------------------------------------------------- window


@pytest.mark.pitfall("P21")
def test_p21_training_window_is_purged_before_validation(train: Samples) -> None:
    window = gbdt.training_window(train, CONFIG.window)
    last = int(train.t0.max())
    assert window.first_validation == last - 200 + 1
    assert train.t0[window.validation].min() >= window.first_validation
    assert train.t0[window.validation].max() == last
    # every training label was complete before the first validation features
    assert train.t1[window.train].max() < window.first_validation
    assert set(window.train.tolist()).isdisjoint(window.validation.tolist())
    # the samples in between are in neither part
    between = (train.t1 >= window.first_validation) & (train.t0 < window.first_validation)
    assert between.sum() > 0
    assert len(window.train) + len(window.validation) + between.sum() == len(train.y)
    spans = ((int(train.t0[window.validation].min()), int(train.t1[window.validation].max())),)
    cv.check_no_leak(cv.Split(window.train, window.validation, (0,), spans), train.t0, train.t1)


@pytest.mark.pitfall("P21", catches=True)
def test_p21_a_window_without_the_purge_is_caught(train: Samples) -> None:
    window = gbdt.training_window(train, CONFIG.window)
    unpurged = np.flatnonzero(train.t0 < window.first_validation).astype(np.int64)
    spans = ((int(train.t0[window.validation].min()), int(train.t1[window.validation].max())),)
    with pytest.raises(cv.CVLeakError, match="overlaps the test span"):
        cv.check_no_leak(cv.Split(unpurged, window.validation, (0,), spans), train.t0, train.t1)


def test_window_needs_its_history(train: Samples) -> None:
    with pytest.raises(ValueError, match="1764 are needed"):
        gbdt.training_window(train, SPEC.window)  # the real setting: 7 years
    order = np.arange(len(train.y))[::-1]
    shuffled = replace(train, x=train.x[order], y=train.y[order], t0=train.t0[order])
    with pytest.raises(ValueError, match="date order"):
        gbdt.training_window(shuffled, CONFIG.window)


def test_relevance_and_groups() -> None:
    dates = np.repeat(np.array([3, 8, 9], dtype=np.int64), [10, 5, 20])
    assert gbdt.group_sizes(dates).tolist() == [10, 5, 20]
    rng = np.random.default_rng(0)
    y = rng.standard_normal(35)
    got = gbdt.relevance(y, dates, 5)
    for day, size in ((3, 10), (8, 5), (9, 20)):
        on_day = dates == day
        assert np.bincount(got[on_day], minlength=5).tolist() == [size // 5] * 5
        order = np.argsort(y[on_day])
        assert (np.diff(got[on_day][order]) >= 0).all()
    assert (got.min(), got.max()) == (0, 4)


# -------------------------------------------------------------------------------- models


def test_regression_member_learns_what_a_line_cannot(
    train: Samples, later: Samples, members: gbdt.Members
) -> None:
    model = members.regression
    window = gbdt.training_window(train, CONFIG.window)
    assert (model.kind, model.metric, model.features) == ("regression", "rank_ic", FEATURES)
    assert (model.train_samples, model.validation_samples) == (
        len(window.train),
        len(window.validation),
    )
    assert 1 <= model.rounds <= CONFIG.gbdt.max_rounds
    # the stopping metric is the mean daily rank IC of the validation window
    valid = window.validation
    assert model.validation_score == pytest.approx(
        mean_date_rank_ic(model.predict(train.x[valid]), train.y[valid], train.t0[valid])
    )
    # out of sample it beats the best linear fit of the same samples by a wide margin
    trees = mean_date_rank_ic(model.predict(later.x), later.y, later.t0)
    line = ridge_coefficients(train.x, train.y, train.weight, 1.0)
    linear = mean_date_rank_ic(later.x @ line, later.y, later.t0)
    assert linear > 0.10
    assert trees > linear + 0.10
    with pytest.raises(ValueError, match="feature columns"):
        model.predict(later.x[:, :3])


def test_rank_member_has_a_long_and_a_short_model(
    train: Samples, later: Samples, members: gbdt.Members
) -> None:
    long, short = members.rank_long, members.rank_short
    assert (long.kind, short.kind) == ("rank_long", "rank_short")
    assert long.metric == short.metric == "ndcg@50"
    assert 0.2 < long.validation_score <= 1.0
    assert 0.2 < short.validation_score <= 1.0
    # the long model ranks high labels high, the short model low labels high
    assert mean_date_rank_ic(long.predict(later.x), later.y, later.t0) > 0.05
    assert mean_date_rank_ic(short.predict(later.x), later.y, later.t0) < -0.05
    # each finds its own tail: the names it ranks in its top 20 are in the right fifth
    levels = gbdt.relevance(later.y, later.t0, 5)
    for model, wanted in ((long, 4), (short, 0)):
        predicted = model.predict(later.x)
        hits, start = [], 0
        for size in gbdt.group_sizes(later.t0):
            rows = slice(start, start + int(size))
            top = np.argsort(-predicted[rows])[:20]
            hits.append(float((levels[rows][top] == wanted).mean()))
            start += int(size)
        assert np.mean(hits) > 0.30  # a fifth by chance
    # the member: long minus short
    pair = members.predict(later.x, later.t0)[gbdt.RANK]
    assert mean_date_rank_ic(pair, later.y, later.t0) > 0.15


def test_members_are_reproducible(market: Market, train: Samples, members: gbdt.Members) -> None:
    again = gbdt.fit_members(train, CONFIG, as_of=market.sessions[AS_OF_ROW])
    assert again.digest == members.digest
    assert again.regression.digest == members.regression.digest
    assert again.regression.rounds == members.regression.rounds
    assert (
        len({members.regression.digest, members.rank_long.digest, members.rank_short.digest}) == 3
    )
    other = CONFIG.model_copy(update={"gbdt": CONFIG.gbdt.model_copy(update={"seed": 8})})
    window = gbdt.training_window(train, CONFIG.window)
    assert gbdt.fit_model(train, window, other, "regression").digest != members.regression.digest


def test_monotone_option(train: Samples) -> None:
    window = gbdt.training_window(train, CONFIG.window)
    held = CONFIG.model_copy(update={"gbdt": CONFIG.gbdt.model_copy(update={"monotone": {"A": 1}})})
    grid = np.zeros((41, len(FEATURES)))
    grid[:, 0] = np.linspace(-3, 3, 41)
    rng = np.random.default_rng(5)
    for kind, direction in (("regression", 1), ("rank_long", 1), ("rank_short", -1)):
        model = gbdt.fit_model(train, window, held, kind)  # type: ignore[arg-type]
        for _ in range(5):
            grid[:, 1:] = rng.standard_normal(len(FEATURES) - 1)
            steps = np.diff(model.predict(grid)) * direction
            assert (steps >= -1e-12).all()
            assert (steps > 0).any()
    wrong = CONFIG.model_copy(
        update={"gbdt": CONFIG.gbdt.model_copy(update={"monotone": {"Z": 1}})}
    )
    with pytest.raises(ValueError, match="unknown features"):
        gbdt.fit_model(train, window, wrong, "regression")


def test_member_scores_for_a_panel(market: Market, members: gbdt.Members) -> None:
    rows = slice(AS_OF_ROW + 10, AS_OF_ROW + 14)
    scores = {name: panel[rows].copy() for name, panel in market.scores.items()}
    scores["B"][1, 7] = np.nan  # a missing score counts as 0
    scored = market.scored[rows].copy()
    scored[2] = False
    got = members.scores(scores, scored)
    assert set(got) == {gbdt.REGRESSION, gbdt.RANK}
    for panel in got.values():
        assert panel.shape == scored.shape
        assert np.isnan(panel[:, 0]).all()
        assert np.isnan(panel[2]).all()
        assert np.isfinite(panel[[0, 1, 3], 1:]).all()
        assert panel[1, 1:].mean() == pytest.approx(0.0, abs=1e-3)  # ties share a rank
    x = np.column_stack([np.nan_to_num(scores[f][1, 1:]) for f in FEATURES])
    np.testing.assert_allclose(
        got[gbdt.REGRESSION][1, 1:], rank_gauss(members.regression.predict(x))
    )
    empty = members.scores(scores, np.zeros_like(scored))
    assert np.isnan(empty[gbdt.RANK]).all()


@pytest.mark.pitfall("P20", catches=True)
def test_p20_members_refuse_an_unfinished_label(
    market: Market, train: Samples, members: gbdt.Members
) -> None:
    assert members.as_of == market.sessions[AS_OF_ROW]
    check_fit(members.record, train_end=members.as_of)
    assert members.record.rows == len(train.y)
    with pytest.raises(LeakageError, match="after the refit date"):
        gbdt.fit_members(train, CONFIG, as_of=market.sessions[AS_OF_ROW - 30])


# ----------------------------------------------------------------------------- promotion


def test_promotion_rule() -> None:
    """Spec 04 T14: IR gain of at least 0.1, paired-bootstrap p under 0.1, PBO under 0.2."""
    rng = np.random.default_rng(23)
    days = weekdays(2600, dt.date(2016, 1, 1))  # into 2025
    since = sum(day >= dt.date(2018, 1, 1) for day in days)
    common = rng.normal(0.0002, 0.004, len(days))
    baseline = common + rng.normal(0.0, 0.001, len(days))
    better = common + rng.normal(0.00025, 0.001, len(days))
    rule = SPEC.promotion

    good = gbdt.promotion(better, baseline, days, 0.1, rule)
    assert good.enabled
    assert good.reasons == ()
    assert good.sessions == since
    assert good.gain == pytest.approx(good.member_ir - good.baseline_ir)
    assert good.gain > 0.1
    assert good.p_value < 0.1
    kept = np.array([day >= dt.date(2018, 1, 1) for day in days])
    expected = better[kept].mean() / better[kept].std(ddof=1) * math.sqrt(252)
    assert good.member_ir == pytest.approx(expected)
    assert gbdt.promotion(better, baseline, days, 0.1, rule) == good  # the same draws

    # the same book as the baseline: no gain, no evidence
    same = gbdt.promotion(baseline, baseline, days, 0.1, rule)
    assert not same.enabled
    assert same.gain == 0.0
    assert same.p_value == pytest.approx(1.0)
    assert len(same.reasons) == 2
    # a gain that is noise: an unrelated book that happens to do as well
    lucky = rng.normal(0.0002, 0.004, len(days))
    noise = gbdt.promotion(lucky, baseline, days, 0.1, rule)
    assert not noise.enabled
    assert any("paired-bootstrap p" in reason for reason in noise.reasons)
    # overfitted grid
    overfit = gbdt.promotion(better, baseline, days, 0.25, rule)
    assert not overfit.enabled
    assert overfit.reasons == ("PBO 0.25 is not below 0.20",)
    # what happened before 2018 does not count
    early = better.copy()
    early[~kept] += 0.01
    assert gbdt.promotion(early, baseline, days, 0.1, rule) == good

    with pytest.raises(ValueError, match="equally long"):
        gbdt.promotion(better[:-1], baseline, days, 0.1, rule)
    with pytest.raises(ValueError, match="fewer than 252"):
        gbdt.promotion(better[:600], baseline[:600], days[:600], 0.1, rule)
    with pytest.raises(ValueError, match="probability"):
        gbdt.promotion(better, baseline, days, 1.5, rule)
    with pytest.raises(ValueError, match="finite"):
        gbdt.promotion(np.where(kept, better, np.nan), baseline, days, 0.1, rule)
    with pytest.raises(ValueError, match="no variation"):
        gbdt.information_ratio(np.zeros(300))
