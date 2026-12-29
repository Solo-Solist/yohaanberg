"""Cross-validation splitters (P2-07): spec 08 A9 and pitfall P21."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from bt.eval.validation import cv

H = 5  # label horizon in sessions
T0 = np.arange(600)
T1 = T0 + H


def brute_force_train(
    test_rows: np.ndarray, spans: list[tuple[int, int]], embargo: int
) -> set[int]:
    """The rule of spec 08 s5.1, row by row."""
    keep = set()
    for i in range(len(T0)):
        if i in set(test_rows.tolist()):
            continue
        purged = any(T0[i] <= last and T1[i] >= first for first, last in spans)
        embargoed = any(last < T0[i] <= last + embargo for _, last in spans)
        if not purged and not embargoed:
            keep.add(i)
    return keep


def test_default_embargo() -> None:
    assert cv.default_embargo(21, 1000) == 21
    assert cv.default_embargo(5, 2520) == 26  # ceil(0.01 x 2520)
    assert cv.default_embargo(0, 150) == 2
    with pytest.raises(ValueError, match="label_horizon"):
        cv.default_embargo(-1, 100)


@pytest.mark.pitfall("P21")
def test_purged_kfold_by_hand() -> None:
    """Fold 2 of 5 tests sessions 240..359; its labels end at 364. Training loses the
    rows whose label reaches into the span (235..239), the rows that start before the
    span's labels end (360..364), and the embargo of 6 after that (365..370)."""
    splits = cv.purged_kfold(T0, T1, n_splits=5, embargo=6)
    assert len(splits) == 5
    middle = splits[2]
    assert middle.test.tolist() == list(range(240, 360))
    assert middle.test_spans == ((240, 364),)
    assert middle.train.tolist() == [*range(235), *range(371, 600)]
    for split in splits:
        cv.check_no_leak(split, T0, T1, embargo=6)
        assert set(split.train.tolist()) == brute_force_train(split.test, list(split.test_spans), 6)
    # Every row is tested exactly once.
    assert sorted(np.concatenate([s.test for s in splits]).tolist()) == T0.tolist()
    # The last fold has nothing after it: only the purge before it.
    assert splits[4].train.tolist() == list(range(475))


@pytest.mark.pitfall("P21")
def test_a9_combinatorial_splits_and_paths() -> None:
    """Spec 08 A9: 6 groups, 2 tested: 15 splits, 5 paths, every path covers each group
    exactly once; purge and embargo hold in every split."""
    result = cv.combinatorial_purged_cv(T0, T1, n_groups=6, k_test=2, embargo=6)
    assert len(result.splits) == math.comb(6, 2) == 15
    assert result.n_paths == 5
    assert result.paths.shape == (5, 6)
    for path in result.paths:
        for group, source in enumerate(path):
            assert group in result.splits[source].test_groups
    # Every (split, test group) pair is used by exactly one path.
    used = sorted((int(s), g) for path in result.paths for g, s in enumerate(path))
    assert used == sorted((n, g) for n, c in enumerate(combinations(range(6), 2)) for g in c)
    for split in result.splits:
        cv.check_no_leak(split, T0, T1, embargo=6)
        assert set(split.train.tolist()) == brute_force_train(split.test, list(split.test_spans), 6)
    # Adjacent test groups are one span (embargo once); separate groups are two spans.
    assert result.splits[0].test_groups == (0, 1)
    assert result.splits[0].test_spans == ((0, 204),)
    assert result.splits[1].test_spans == ((0, 104), (200, 304))
    # The default is 10 groups, 2 tested: 45 splits and 9 paths.
    default = cv.combinatorial_purged_cv(T0, T1)
    assert (len(default.splits), default.n_paths) == (45, 9)


def test_assemble_gives_each_path_every_row_once() -> None:
    result = cv.combinatorial_purged_cv(T0, T1, n_groups=6, k_test=2)
    # The output of split s for row i is s + i / 1000: the path table can be read back.
    outputs = [n + split.test / 1000.0 for n, split in enumerate(result.splits)]
    paths = result.assemble(outputs)
    assert paths.shape == (5, 600)
    for p in range(5):
        source = np.floor(paths[p] + 1e-9).astype(int)
        assert np.allclose(paths[p] - source, T0 / 1000.0)
        assert (source == result.paths[p][result.groups]).all()
    with pytest.raises(ValueError, match="one output array"):
        result.assemble(outputs[:3])
    with pytest.raises(ValueError, match="does not match"):
        result.assemble([o[:-1] for o in outputs])


def test_panel_rows_of_one_session_stay_together() -> None:
    """Three securities a session: a fold is cut by session, never through one."""
    t0 = np.repeat(np.arange(100), 3)
    t1 = t0 + 2
    for split in cv.purged_kfold(t0, t1, n_splits=4, embargo=2):
        assert len(split.test) % 3 == 0
        assert set(t0[split.test]).isdisjoint(t0[split.train])
        cv.check_no_leak(split, t0, t1, embargo=2)


@pytest.mark.pitfall("P21", catches=True)
def test_p21_a_split_without_purge_is_caught() -> None:
    """The failing fixture: a plain k-fold keeps the rows next to the test fold."""
    naive = cv.Split(
        train=np.array([*range(240), *range(360, 600)], dtype=np.int64),
        test=np.arange(240, 360, dtype=np.int64),
        test_groups=(2,),
        test_spans=((240, 364),),
    )
    with pytest.raises(cv.CVLeakError, match="overlaps the test span"):
        cv.check_no_leak(naive, T0, T1)
    purged_only = cv.purged_kfold(T0, T1, n_splits=5, embargo=0)[2]
    cv.check_no_leak(purged_only, T0, T1, embargo=0)
    with pytest.raises(cv.CVLeakError, match="within the embargo"):
        cv.check_no_leak(purged_only, T0, T1, embargo=6)
    both = cv.Split(
        np.array([1, 2], dtype=np.int64), np.array([2], dtype=np.int64), (0,), ((2, 7),)
    )
    with pytest.raises(cv.CVLeakError, match="both the training and the test"):
        cv.check_no_leak(both, T0, T1)


def test_walk_forward_anchored_and_rolling() -> None:
    anchored = cv.walk_forward(T0, T1, min_train_sessions=300, refit_every=100, embargo=3)
    assert [s.test[[0, -1]].tolist() for s in anchored] == [[300, 399], [400, 499], [500, 599]]
    # A training label must end before session 300 - 3: the last start is 291.
    assert anchored[0].train.tolist() == list(range(292))
    assert anchored[2].train.tolist() == list(range(492))
    rolling = cv.walk_forward(
        T0, T1, min_train_sessions=300, refit_every=100, mode="rolling", window_sessions=200
    )
    assert rolling[1].train.tolist() == list(range(200, 395))
    for split in [*anchored, *rolling]:
        assert T1[split.train].max() < T0[split.test].min()  # the past only
    with pytest.raises(ValueError, match="window_sessions"):
        cv.walk_forward(T0, T1, min_train_sessions=300, mode="rolling")
    with pytest.raises(ValueError, match="no session is left"):
        cv.walk_forward(T0, T1, min_train_sessions=600)


def test_bad_inputs() -> None:
    with pytest.raises(ValueError, match="ends before it starts"):
        cv.purged_kfold([1, 2, 3], [1, 1, 3], n_splits=2)
    with pytest.raises(ValueError, match="equally long"):
        cv.purged_kfold([1, 2, 3], [1, 2], n_splits=2)
    with pytest.raises(ValueError, match="cannot make"):
        cv.purged_kfold([1, 1, 2], [2, 2, 3], n_splits=3)
    with pytest.raises(ValueError, match="at least 2"):
        cv.time_groups([1, 2, 3], 1)
    with pytest.raises(ValueError, match="embargo"):
        cv.purged_kfold(T0, T1, embargo=-1)
    with pytest.raises(ValueError, match="embargo"):
        cv.combinatorial_purged_cv(T0, T1, embargo=-1)
    with pytest.raises(ValueError, match="k_test"):
        cv.cpcv_paths(6, 6)
    with pytest.raises(ValueError, match="min_train_sessions"):
        cv.walk_forward(T0, T1, min_train_sessions=0)
