"""The neural-network member (P3-04): gradients against finite differences, what it learns
that a line cannot, seeds, reproducibility, the window's purge and what a refit may know
(P20, P21)."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.factors.preprocess import LeakageError, check_fit, rank_gauss
from bt.signals import mlp
from bt.signals.config import MembersConfig
from bt.signals.linear import Samples, mean_date_rank_ic, ridge_coefficients
from bt.signals.members import training_window
from tests.unit.signals.member_fixtures import (
    AS_OF_ROW,
    CONFIG,
    FEATURES,
    ROWS,
    SPEC,
    STEP,
    Market,
)

FAST = CONFIG.model_copy(
    update={
        "mlp": SPEC.mlp.model_copy(update={"seeds": 3, "max_epochs": 40, "learning_rate": 0.005})
    }
)


@pytest.fixture(scope="module")
def market() -> Market:
    return Market()


@pytest.fixture(scope="module")
def train(market: Market) -> Samples:
    return market.samples(0, AS_OF_ROW)


@pytest.fixture(scope="module")
def later(market: Market) -> Samples:
    return market.samples(AS_OF_ROW + STEP, ROWS - 1)


@pytest.fixture(scope="module")
def member(market: Market, train: Samples) -> mlp.MLPMember:
    return mlp.fit_mlp(train, FAST, as_of=market.sessions[AS_OF_ROW])


def test_config_is_the_spec() -> None:
    c = SPEC.mlp
    assert (c.hidden, c.dropout, c.l1_first_layer) == ((64, 32, 16), 0.2, 1e-5)
    assert (c.learning_rate, c.loss, c.seeds) == (1e-3, "ic", 10)
    base = SPEC.model_dump()
    for change in ({"hidden": [64, 32, 16, 8]}, {"dropout": 1.0}, {"loss": "mae"}, {"seeds": 0}):
        with pytest.raises(ValidationError):
            MembersConfig.model_validate({**base, "mlp": {**base["mlp"], **change}})


@pytest.mark.parametrize("loss", ["ic", "mse"])
def test_gradients_match_finite_differences(loss: str) -> None:
    config = SPEC.mlp.model_copy(update={"hidden": (6, 5, 4), "loss": loss, "l1_first_layer": 0.01})
    rng = np.random.default_rng(3)
    net = mlp.Network(4, config, rng)
    x, y = rng.standard_normal((30, 4)), rng.standard_normal(30)
    masks = [(rng.random((30, width)) < 0.8) / 0.8 for width in config.hidden]
    _, grads, _ = net.gradients(x, y, masks)
    assert set(grads) == set(net.params)
    step = 1e-6
    for name, value in net.params.items():
        numeric = np.zeros_like(value)
        for i in np.ndindex(value.shape):
            kept = value[i]
            value[i] = kept + step
            up, _, _ = net.gradients(x, y, masks)
            value[i] = kept - step
            down, _, _ = net.gradients(x, y, masks)
            value[i] = kept
            numeric[i] = (up - down) / (2 * step)
        np.testing.assert_allclose(grads[name], numeric, rtol=1e-4, atol=1e-7, err_msg=name)


def test_loss_values() -> None:
    rng = np.random.default_rng(4)
    out, y = rng.standard_normal(50), rng.standard_normal(50)
    assert mlp._loss(out, y, "ic")[0] == pytest.approx(-np.corrcoef(out, y)[0, 1])
    # the correlation does not see the scale or the level of the output
    assert mlp._loss(3 * out + 7, y, "ic")[0] == pytest.approx(mlp._loss(out, y, "ic")[0])
    assert mlp._loss(out, y, "mse")[0] == pytest.approx(((out - y) ** 2).mean())
    flat, slope = mlp._loss(np.ones(50), y, "ic")
    assert flat == 0.0
    assert not slope.any()


def test_member_learns_what_a_line_cannot(
    train: Samples, later: Samples, member: mlp.MLPMember
) -> None:
    got = mean_date_rank_ic(member.predict(later.x, later.t0), later.y, later.t0)
    line = ridge_coefficients(train.x, train.y, train.weight, 1.0)
    linear = mean_date_rank_ic(later.x @ line, later.y, later.t0)
    assert linear > 0.10
    assert got > linear + 0.10
    # averaging the seeds is at least as good as the average seed
    single = [
        mean_date_rank_ic(fit.network.predict(later.x), later.y, later.t0) for fit in member.seeds
    ]
    assert got > np.mean(single)


def test_early_stopping_keeps_the_best_epoch(train: Samples, member: mlp.MLPMember) -> None:
    valid = training_window(train, FAST.window).validation
    for fit in member.seeds:
        assert fit.validation_ic == max(fit.history) == fit.history[fit.epochs - 1]
        assert len(fit.history) <= min(FAST.mlp.max_epochs, fit.epochs + FAST.mlp.patience_epochs)
        # the weights kept are those of that epoch
        again = mean_date_rank_ic(
            fit.network.predict(train.x[valid]), train.y[valid], train.t0[valid]
        )
        assert again == pytest.approx(fit.validation_ic, abs=1e-12)


def test_reproducible_and_seeds_differ(
    market: Market, train: Samples, member: mlp.MLPMember
) -> None:
    short = FAST.mlp.model_copy(update={"max_epochs": 2})
    window = training_window(train, FAST.window)
    a, b, c = (mlp.fit_seed(train, window, short, seed) for seed in (0, 0, 1))
    assert a.network.digest == b.network.digest
    assert a.history == b.history
    assert a.network.digest != c.network.digest
    assert [fit.seed for fit in member.seeds] == [0, 1, 2]
    assert len({fit.network.digest for fit in member.seeds}) == 3


def test_a_prediction_does_not_depend_on_the_other_names(
    later: Samples, member: mlp.MLPMember
) -> None:
    net = member.seeds[0].network
    np.testing.assert_allclose(net.predict(later.x[:5]), net.predict(later.x)[:5], rtol=1e-10)


def test_scores_for_a_panel(market: Market, member: mlp.MLPMember) -> None:
    rows = slice(AS_OF_ROW + 10, AS_OF_ROW + 14)
    scores = {name: panel[rows].copy() for name, panel in market.scores.items()}
    scores["B"][1, 7] = np.nan
    scored = market.scored[rows].copy()
    scored[2] = False
    got = member.scores(scores, scored)
    assert set(got) == {mlp.MLP}
    panel = got[mlp.MLP]
    assert np.isnan(panel[:, 0]).all()
    assert np.isnan(panel[2]).all()
    assert np.isfinite(panel[[0, 1, 3], 1:]).all()
    x = np.column_stack([np.nan_to_num(scores[f][1, 1:]) for f in FEATURES])
    expected = rank_gauss(member.predict(x, np.zeros(len(x), dtype=np.int64)))
    np.testing.assert_allclose(panel[1, 1:], expected)
    assert np.isnan(member.scores(scores, np.zeros_like(scored))[mlp.MLP]).all()
    with pytest.raises(ValueError, match="feature columns"):
        member.predict(x[:, :2], np.zeros(len(x), dtype=np.int64))


def test_batches_are_dates(train: Samples) -> None:
    first = np.flatnonzero(train.t0 == train.t0[0])
    second = np.flatnonzero(train.t0 == train.t0[len(first)])
    positions = np.concatenate([first, second[:2]]).astype(np.int64)
    batches = mlp.date_batches(train, positions)
    assert (len(batches.x), batches.skipped) == (1, 1)  # two names are not a batch
    np.testing.assert_array_equal(batches.y[0], train.y[first])

    weight = train.weight.copy()
    weight[second] = 0.5
    both = np.concatenate([first, second]).astype(np.int64)
    got = mlp.date_batches(replace(train, weight=weight), both)
    np.testing.assert_allclose(got.weight, [4 / 3, 2 / 3])
    weight[first[0]] = 0.3
    with pytest.raises(ValueError, match="equal within a date"):
        mlp.date_batches(replace(train, weight=weight), both)
    with pytest.raises(ValueError, match="enough names"):
        mlp.date_batches(train, second[:2].astype(np.int64))


@pytest.mark.pitfall("P21")
def test_p21_later_labels_do_not_reach_the_training_part(train: Samples) -> None:
    """Changing labels that were unfinished at the first validation date changes no
    training batch."""
    window = training_window(train, FAST.window)
    late = train.t1 >= window.first_validation
    changed = replace(train, y=np.where(late, -train.y, train.y))
    before = mlp.date_batches(train, window.train)
    after = mlp.date_batches(changed, window.train)
    for a, b in zip(before.y, after.y, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.pitfall("P20", catches=True)
def test_p20_refuses_an_unfinished_label(
    market: Market, train: Samples, member: mlp.MLPMember
) -> None:
    check_fit(member.record, train_end=member.as_of)
    with pytest.raises(LeakageError, match="after the refit date"):
        mlp.fit_mlp(train, FAST, as_of=market.sessions[AS_OF_ROW - 30])


def test_noise_gives_no_skill(market: Market, train: Samples, later: Samples) -> None:
    """Labels shuffled within each date: out of sample the rank IC is zero."""
    rng = np.random.default_rng(9)
    y = train.y.copy()
    for day in np.unique(train.t0):
        rows = np.flatnonzero(train.t0 == day)
        y[rows] = rng.permutation(y[rows])
    fitted = mlp.fit_mlp(replace(train, y=y), FAST, as_of=market.sessions[AS_OF_ROW])
    dates = len(np.unique(later.t0))
    error = 1 / math.sqrt(dates * 149)
    assert abs(mean_date_rank_ic(fitted.predict(later.x, later.t0), later.y, later.t0)) < 4 * error


def test_mlp_does_not_need_lightgbm() -> None:
    code = "import sys; sys.modules['lightgbm'] = None; import bt.signals.mlp"
    subprocess.run([sys.executable, "-c", code], check=True)
