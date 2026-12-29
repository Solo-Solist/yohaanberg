"""Targets (P3-01): the label against its definition written out by hand (spec 04 s4.2),
what defines a label and when it is known, the two overlap remedies, pitfall P21 with
the true label intervals, and the skip-day check of spec 04 T5."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from bt.eval.validation import cv
from bt.factors.config import TargetsConfig, load_factors
from bt.factors.price_volume import NO_SECTOR, PricePanel, carry_forward
from bt.factors.stage_a import rank_ic_series
from bt.signals.targets import (
    Targets,
    build_targets,
    month_end_schedule,
    residual_targets,
    uniqueness_weights,
)
from tests.conftest import CONFIG_DIR

NAN = float("nan")
FACTORS = load_factors(CONFIG_DIR)
CONFIG: TargetsConfig = FACTORS.targets
STALE = FACTORS.price_volume.max_stale_sessions
ROWS, NAMES = 420, 26
# sector 0: columns 0..9 and 24; sector 1: 10..18 and 25; sector 2: 19..21 (too small);
# 22 and 23 have no sector
SMALL, NO_CODE, OUTSIDE, NO_BETA, GAP, INDEX_LIKE = 19, 22, 24, 25, 4, 23
CHECKED = (0, 57, 123, 199, 260, 330)


def weekdays(count: int, start: dt.date = dt.date(2021, 1, 1)) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


def build(rows: int = ROWS, seed: int = 5) -> tuple[PricePanel, np.ndarray]:
    rng = np.random.default_rng(seed)
    days = weekdays(rows + 1)
    market = rng.normal(0.0004, 0.01, rows)
    codes = np.array([0] * 10 + [1] * 9 + [2] * 3 + [NO_SECTOR] * 2 + [0, 1])
    sector = np.tile(codes, (rows, 1)).astype(np.int64)
    moves = rng.normal(0.0, 0.006, (rows, 3))
    loading = rng.uniform(0.5, 1.6, NAMES)
    returns = (
        loading * market[:, None]
        + moves[:, np.where(codes == NO_SECTOR, 0, codes)] * (codes != NO_SECTOR)
        + rng.normal(0.0002, 0.015, (rows, NAMES))
    )
    returns[:, INDEX_LIKE] = market  # moves exactly with the index, beta 1, no sector
    returns[0, INDEX_LIKE] = 0.0
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    close[200:230, GAP] = NAN  # away for longer than a carried price lasts
    close[300:303, 12] = NAN  # a short gap: the last close is carried
    mcap = np.where(np.isfinite(close), close * rng.uniform(1e7, 5e8, NAMES), NAN)
    universe = np.isfinite(close)
    universe[:, OUTSIDE] = False
    universe[100:150, 7] = False
    beta = loading + rng.normal(0.0, 0.1, (rows, NAMES))
    beta[:, NO_BETA] = NAN
    beta[:120, 2] = NAN
    beta[:, INDEX_LIKE] = 1.0
    panel = PricePanel(
        sessions=days[:rows],
        ids=tuple(range(1, NAMES + 1)),
        close=close,
        traded_value=np.where(np.isfinite(close), 1e8, NAN),
        delivery_pct=np.where(np.isfinite(close), 50.0, NAN),
        mcap=mcap,
        sector=sector,
        universe=universe,
        market=market,
        large_cap=market,
        risk_free=np.full(rows, 0.0002),
        next_session=days[rows],
    )
    return panel, beta


@pytest.fixture(scope="module")
def data() -> tuple[PricePanel, np.ndarray]:
    return build()


@pytest.fixture(scope="module")
def targets(data: tuple[PricePanel, np.ndarray]) -> dict[int, Targets]:
    panel, beta = data
    return build_targets(panel, beta, CONFIG, max_stale_sessions=STALE)


def by_hand(panel: PricePanel, beta: np.ndarray, t: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Spec 04 s4.2 for one date, one name at a time: ``(y, sector term removed)``."""
    prices = carry_forward(panel.close, STALE)
    start, end = t + 1, t + 1 + h
    names = panel.close.shape[1]
    y, removed = np.full(names, NAN), np.zeros(names, dtype=bool)
    if end >= len(prices):
        return y, removed
    total = prices[end] / prices[start] - 1.0
    market = float(np.prod(1.0 + panel.market[start + 1 : end + 1]) - 1.0)
    filled = np.where(np.isfinite(beta[t]), beta[t], CONFIG.missing_beta)
    for i in range(names):
        if not np.isfinite(total[i]):
            continue
        y[i] = total[i] - filled[i] * market
        code = panel.sector[t, i]
        peers = [
            j
            for j in range(names)
            if panel.sector[t, j] == code
            and panel.universe[t, j]
            and np.isfinite(total[j])
            and np.isfinite(panel.mcap[t, j])
        ]
        if code == NO_SECTOR or len(peers) < CONFIG.min_sector_names:
            continue
        weight = panel.mcap[t, peers] / panel.mcap[t, peers].sum()
        sector_return = float(weight @ total[peers])
        sector_beta = float(weight @ filled[peers])
        y[i] -= sector_return - sector_beta * market
        removed[i] = True
    return y, removed


# --------------------------------------------------------------------------------- label


def test_config_is_the_spec() -> None:
    assert CONFIG.horizons_sessions == (5, 21, 63)
    assert CONFIG.skip_sessions == 1
    assert CONFIG.subsample_phases == 4
    with pytest.raises(ValidationError):  # decision D2: a target always skips a day
        TargetsConfig.model_validate({**CONFIG.model_dump(), "skip_sessions": 0})
    with pytest.raises(ValidationError, match="rising"):
        TargetsConfig.model_validate({**CONFIG.model_dump(), "horizons_sessions": (21, 5)})


@pytest.mark.parametrize("h", [5, 21, 63])
def test_label_is_the_definition(
    data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets], h: int
) -> None:
    panel, beta = data
    got = targets[h]
    assert (got.horizon, got.skip) == (h, 1)
    for t in CHECKED:
        y, removed = by_hand(panel, beta, t, h)
        np.testing.assert_allclose(got.residual[t], y, rtol=0, atol=1e-12, equal_nan=True)
        assert got.sector_adjusted[t].tolist() == removed.tolist()
    # the last skip + h rows have no label yet
    assert np.isnan(got.residual[ROWS - 1 - h :]).all()
    assert np.isfinite(got.residual[ROWS - 2 - h, 0])


def test_window_starts_the_session_after_the_decision(
    data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets]
) -> None:
    panel, _ = data
    t, h = 50, 5
    close = panel.close
    assert targets[h].total[t, 0] == pytest.approx(close[t + 1 + h, 0] / close[t + 1, 0] - 1.0)
    # the close of the decision day is not in the label
    moved = close.copy()
    moved[t, :] *= 1.5
    again = residual_targets(
        replace(panel, close=moved), data[1], h, CONFIG, max_stale_sessions=STALE
    )
    np.testing.assert_array_equal(again.total[t], targets[h].total[t])


def test_what_the_terms_remove(
    data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets]
) -> None:
    panel, beta = data
    got = targets[21]
    labelled = got.labelled_rows()
    # a name that moves exactly with the index, with beta 1 and no sector: nothing left
    np.testing.assert_allclose(got.residual[labelled, INDEX_LIKE], 0.0, atol=1e-12)
    # inside an adjusted sector the cap-weighted labels of its members sum to nothing
    for t in CHECKED:
        for code in (0, 1):
            peers = (
                (panel.sector[t] == code)
                & panel.universe[t]
                & np.isfinite(got.total[t])
                & np.isfinite(panel.mcap[t])
            )
            assert peers.sum() >= CONFIG.min_sector_names
            assert float(panel.mcap[t, peers] @ got.residual[t, peers]) == pytest.approx(
                0.0, abs=1e-6 * panel.mcap[t, peers].sum()
            )
    # the small sector and the names without one: market term only
    t = 57
    market = float(np.prod(1.0 + panel.market[t + 2 : t + 23]) - 1.0)
    for i in (SMALL, NO_CODE):
        assert not got.sector_adjusted[t, i]
        assert got.residual[t, i] == pytest.approx(got.total[t, i] - beta[t, i] * market)
    # a name without a beta is hedged with the configured one; it still has a label
    assert got.sector_adjusted[t, NO_BETA]
    one, _ = by_hand(panel, np.where(np.isnan(beta), 1.0, beta), t, 21)
    assert got.residual[t, NO_BETA] == pytest.approx(one[NO_BETA])
    # a name outside the universe has a label but is not in its sector's return
    assert np.isfinite(got.residual[t, OUTSIDE])


def test_gaps(data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets]) -> None:
    panel, beta = data
    got = targets[5]
    # a short gap is bridged by the carried close
    assert np.isfinite(got.residual[296, 12])
    assert got.total[296, 12] == pytest.approx(panel.close[299, 12] / panel.close[297, 12] - 1.0)
    # a long one is not: no label whose start or end falls in it
    # (the close of row 199 is carried to row 204, so the label of row 198 is flat)
    assert got.total[198, GAP] == 0.0
    assert np.isnan(got.residual[199:229, GAP]).all()
    assert np.isfinite(got.residual[229, GAP])
    # the index series may not have a hole
    holed = panel.market.copy()
    holed[40] = NAN
    with pytest.raises(ValueError, match="gap"):
        residual_targets(replace(panel, market=holed), beta, 5, CONFIG, max_stale_sessions=STALE)
    with pytest.raises(ValueError, match="shape"):
        residual_targets(panel, beta[:, :3], 5, CONFIG, max_stale_sessions=STALE)


def test_ranked_label(data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets]) -> None:
    panel, _ = data
    got = targets[21]
    t = 123
    used = panel.universe[t] & np.isfinite(got.residual[t])
    assert np.isnan(got.ranked[t, ~used]).all()
    assert np.isnan(got.ranked[t, OUTSIDE])
    order = np.argsort(got.residual[t, used])
    assert (np.diff(got.ranked[t, used][order]) > 0).all()
    assert got.ranked[t, used].mean() == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(got.ranked[ROWS - 5]).all()


# ------------------------------------------------------------- what a label depends on


def test_only_the_returns_are_of_the_future(data: tuple[PricePanel, np.ndarray]) -> None:
    """Membership, sector, weights and betas of the label are those of the decision
    day: changing them on every later day changes no label of that day."""
    panel, beta = data
    t, h = 123, 21
    base = residual_targets(panel, beta, h, CONFIG, max_stale_sessions=STALE)
    rng = np.random.default_rng(1)
    mcap, sector, universe, later_beta = (
        panel.mcap.copy(),
        panel.sector.copy(),
        panel.universe.copy(),
        beta.copy(),
    )
    mcap[t + 1 :] *= rng.uniform(0.2, 5.0, mcap[t + 1 :].shape)
    sector[t + 1 :] = rng.integers(0, 3, sector[t + 1 :].shape)
    universe[t + 1 :] = rng.random(universe[t + 1 :].shape) < 0.5
    later_beta[t + 1 :] += 1.0
    later = residual_targets(
        replace(panel, mcap=mcap, sector=sector, universe=universe),
        later_beta,
        h,
        CONFIG,
        max_stale_sessions=STALE,
    )
    np.testing.assert_array_equal(later.residual[: t + 1], base.residual[: t + 1])
    np.testing.assert_array_equal(later.ranked[: t + 1], base.ranked[: t + 1])
    assert not np.array_equal(later.residual[t + 1], base.residual[t + 1], equal_nan=True)


@pytest.mark.pitfall("P21")
def test_p21_a_label_exists_only_from_the_close_that_completes_it(
    data: tuple[PricePanel, np.ndarray], targets: dict[int, Targets]
) -> None:
    """With the data cut after ``n`` sessions, exactly the labels with ``t1 < n`` exist,
    and they are the labels the full data gives: ``t1`` is the true end of the label."""
    panel, beta = data
    for h, full in targets.items():
        assert full.t1.tolist() == (np.arange(ROWS) + 1 + h).tolist()
        for n in (h + 3, 150, 301):
            cut = residual_targets(panel.first(n), beta[:n], h, CONFIG, max_stale_sessions=STALE)
            known = cut.t1 < n
            assert known.sum() == n - 1 - h
            np.testing.assert_allclose(
                cut.residual[known], full.residual[:n][known], rtol=0, atol=1e-12, equal_nan=True
            )
            assert np.isnan(cut.residual[~known]).all()
            assert np.isfinite(cut.residual[known][-1]).any()
            assert full.known_by(n - 1).tolist() == np.flatnonzero(known).tolist()
        assert full.known_by(h).tolist() == []
        assert full.known_by(10**6).tolist() == full.labelled_rows().tolist()


@pytest.mark.pitfall("P21")
def test_p21_splits_built_from_the_label_intervals_are_clean(
    targets: dict[int, Targets],
) -> None:
    for h, got in targets.items():
        rows = got.labelled_rows()
        t0 = np.repeat(got.t0[rows], 3)  # three names a date, as in a panel
        t1 = np.repeat(got.t1[rows], 3)
        embargo = cv.default_embargo(h, len(rows))
        for split in cv.purged_kfold(t0, t1, n_splits=5, embargo=embargo):
            cv.check_no_leak(split, t0, t1, embargo=embargo)
            assert len(split.train) > 0
        for split in cv.walk_forward(
            got.t0[rows], got.t1[rows], min_train_sessions=150, refit_every=50, embargo=h
        ):
            # a model refitted before the first test date sees finished labels only
            assert set(split.train.tolist()) <= set(got.known_by(int(split.test[0]) - 1).tolist())


@pytest.mark.pitfall("P21", catches=True)
def test_p21_intervals_that_forget_the_skip_day_are_caught(
    targets: dict[int, Targets],
) -> None:
    """The failing fixture: splits purged with ``t1 = t0 + h`` keep a training label
    that ends at the close the first test features are taken at."""
    got = targets[21]
    rows = got.labelled_rows()
    t0, t1 = got.t0[rows], got.t1[rows]
    wrong = t0 + got.horizon
    split = cv.purged_kfold(t0, wrong, n_splits=5, embargo=0)[2]
    # the same split with the test span measured by the true ends of its labels
    spans = tuple((first, last + got.skip) for first, last in split.test_spans)
    with pytest.raises(cv.CVLeakError, match="overlaps the test span"):
        cv.check_no_leak(replace(split, test_spans=spans), t0, t1)
    for split in cv.purged_kfold(t0, t1, n_splits=5, embargo=0):
        cv.check_no_leak(split, t0, t1)


# ---------------------------------------------------------------------- spec 04 T5


def reversing_panel(rows: int = 500, names: int = 80) -> tuple[PricePanel, np.ndarray]:
    """Daily returns that give back part of yesterday's move (bid-ask bounce)."""
    rng = np.random.default_rng(3)
    days = weekdays(rows + 1)
    shocks = rng.normal(0.0, 0.02, (rows + 1, names))
    returns = shocks[1:] - 0.4 * shocks[:-1]
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    panel = PricePanel(
        sessions=days[:rows],
        ids=tuple(range(1, names + 1)),
        close=close,
        traded_value=np.full((rows, names), 1e8),
        delivery_pct=np.full((rows, names), 50.0),
        mcap=np.full((rows, names), 1e10),
        sector=np.full((rows, names), NO_SECTOR, dtype=np.int64),
        universe=np.ones((rows, names), dtype=bool),
        market=np.zeros(rows),
        large_cap=np.zeros(rows),
        risk_free=np.zeros(rows),
        next_session=days[rows],
    )
    return panel, np.ones((rows, names))


def test_t5_the_skip_day_is_active() -> None:
    panel, beta = reversing_panel()
    reversal = np.full(panel.close.shape, NAN)
    reversal[1:] = -(panel.close[1:] / panel.close[:-1] - 1.0)
    with_skip = residual_targets(panel, beta, 5, CONFIG, max_stale_sessions=STALE)
    # only a test may build a label without the skip: the schema refuses the setting
    leaky = CONFIG.model_copy(update={"skip_sessions": 0})
    without = residual_targets(panel, beta, 5, leaky, max_stale_sessions=STALE)

    def mean_ic(scores: np.ndarray, label: np.ndarray) -> float:
        return float(np.nanmean(rank_ic_series(scores, label, panel.universe, 30)))

    # the label as its own feature: a rank correlation of 1
    assert mean_ic(with_skip.residual, with_skip.residual) == pytest.approx(1.0)
    assert mean_ic(with_skip.ranked, with_skip.residual) == pytest.approx(1.0)
    # short-term reversal earns its return on the skipped day
    assert abs(mean_ic(reversal, with_skip.residual)) < 0.02
    assert mean_ic(reversal, without.residual) > 0.10


# ------------------------------------------------------------------------- overlap


def uniqueness_by_hand(rows: list[int], h: int, skip: int) -> list[float]:
    spans = [set(range(t + skip + 1, t + skip + h + 1)) for t in rows]
    out = []
    for span in spans:
        shares = [1.0 / sum(day in other for other in spans) for day in span]
        out.append(sum(shares) / len(shares))
    return out


def test_uniqueness_weights() -> None:
    daily = uniqueness_weights(range(100), 5)
    np.testing.assert_allclose(daily[4:-4], 1 / 5)  # five labels in force every day
    assert daily[0] > daily[2] > 1 / 5  # the first labels share with fewer
    np.testing.assert_allclose(uniqueness_weights(range(0, 300, 21), 21), 1.0)
    np.testing.assert_allclose(uniqueness_weights([7], 63), 1.0)
    rng = np.random.default_rng(2)
    for h, skip in ((5, 1), (21, 1), (21, 0), (63, 2)):
        rows = sorted(rng.choice(400, size=60, replace=False).tolist())
        np.testing.assert_allclose(
            uniqueness_weights(rows, h, skip=skip), uniqueness_by_hand(rows, h, skip)
        )
    with pytest.raises(ValueError, match="rising"):
        uniqueness_weights([3, 3, 4], 5)
    with pytest.raises(ValueError, match="rising"):
        uniqueness_weights([], 5)
    with pytest.raises(ValueError, match="horizon"):
        uniqueness_weights([1, 2], 0)


def test_month_end_schedule() -> None:
    days = weekdays(130, dt.date(2024, 1, 1))  # January to late June 2024
    ends = [t for t in range(len(days) - 1) if days[t + 1].month != days[t].month]
    assert [days[t] for t in ends[:2]] == [dt.date(2024, 1, 31), dt.date(2024, 2, 29)]
    rows, weights = month_end_schedule(days, 21, CONFIG)
    expected = sorted({e + k for e in ends for k in (0, 5, 10, 15) if e + k < len(days)})
    assert rows.tolist() == expected
    assert set(weights.tolist()) == {0.25}
    assert len(rows) == len(weights)
    # the last month has not ended in the data: its last session is not a month end
    assert len(days) - 1 not in rows.tolist()
    # h = 63: offsets of 15 sessions, some reached from two month ends, kept once
    rows63, _ = month_end_schedule(days, 63, CONFIG)
    assert len(set(rows63.tolist())) == len(rows63)
    assert {ends[0], ends[0] + 15, ends[0] + 30, ends[0] + 45} <= set(rows63.tolist())
    # h = 5: one session apart
    rows5, _ = month_end_schedule(days, 5, CONFIG)
    assert {ends[1] + k for k in range(4)} <= set(rows5.tolist())
