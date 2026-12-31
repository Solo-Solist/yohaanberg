"""Cross-validation splitters that respect label overlap (spec 08 s5.1, ticket P2-07).

A sample is one (security, decision time) row. Its label needs the prices from its
feature time ``t0`` to the end of its forward-return horizon ``t1``; both are session
numbers (integers that grow with time). Two samples whose intervals overlap share
information, so a training set must not hold a sample whose interval touches the span
of a test fold (purge), nor one that starts within the embargo after it.

Folds are cut by time, never by row: all samples of one session are in the same fold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bt.common.errors import BTError

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


class CVLeakError(BTError):
    """A split holds a training sample inside the purge or embargo zone of its test
    span (pitfall P21)."""


@dataclass(frozen=True, slots=True)
class Split:
    """Row positions of one split. ``test_spans`` are the (first t0, last t1) of each
    contiguous block of test time."""

    train: IntArray
    test: IntArray
    test_groups: tuple[int, ...]
    test_spans: tuple[tuple[int, int], ...]


def default_embargo(label_horizon: int, sessions: int) -> int:
    """``max(label_horizon, ceil(0.01 * T))`` sessions."""
    if label_horizon < 0 or sessions < 1:
        raise ValueError("label_horizon must be >= 0 and sessions >= 1")
    return max(label_horizon, math.ceil(0.01 * sessions))


def _intervals(t0: ArrayLike, t1: ArrayLike) -> tuple[IntArray, IntArray]:
    start = np.asarray(t0, dtype=np.int64)
    end = np.asarray(t1, dtype=np.int64)
    if start.ndim != 1 or start.shape != end.shape or len(start) == 0:
        raise ValueError("t0 and t1 must be one-dimensional, equally long and not empty")
    if (end < start).any():
        raise ValueError("a label interval ends before it starts")
    return start, end


def time_groups(t0: ArrayLike, n_groups: int) -> IntArray:
    """Group number (0 .. n_groups - 1) of each sample: the distinct ``t0`` values in
    order, cut into contiguous groups of (nearly) equal numbers of sessions."""
    start = np.asarray(t0, dtype=np.int64)
    times = np.unique(start)
    if n_groups < 2:
        raise ValueError("n_groups must be at least 2")
    if len(times) < n_groups:
        raise ValueError(f"{len(times)} sessions cannot make {n_groups} groups")
    group_of_time = np.empty(len(times), dtype=np.int64)
    for number, block in enumerate(np.array_split(np.arange(len(times)), n_groups)):
        group_of_time[block] = number
    return group_of_time[np.searchsorted(times, start)]


def _split(
    start: IntArray, end: IntArray, groups: IntArray, test_groups: tuple[int, ...], embargo: int
) -> Split:
    """Test = the samples of ``test_groups``. Adjacent test groups form one span, so the
    embargo falls only after the last of them."""
    in_test = np.isin(groups, test_groups)
    keep = ~in_test
    spans: list[tuple[int, int]] = []
    ordered = sorted(test_groups)
    run = [ordered[0]]
    for group in [*ordered[1:], None]:
        if group is not None and group == run[-1] + 1:
            run.append(group)
            continue
        members = np.isin(groups, run)
        first, last = int(start[members].min()), int(end[members].max())
        spans.append((first, last))
        keep &= ~((start <= last) & (end >= first))  # purge: the interval overlaps the span
        keep &= ~((start > last) & (start <= last + embargo))  # embargo after the span
        if group is not None:
            run = [group]
    return Split(
        np.flatnonzero(keep).astype(np.int64),
        np.flatnonzero(in_test).astype(np.int64),
        tuple(ordered),
        tuple(spans),
    )


def purged_kfold(t0: ArrayLike, t1: ArrayLike, n_splits: int = 5, embargo: int = 0) -> list[Split]:
    """One split per contiguous time fold, the training set purged and embargoed."""
    start, end = _intervals(t0, t1)
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    groups = time_groups(start, n_splits)
    return [_split(start, end, groups, (fold,), embargo) for fold in range(n_splits)]


@dataclass(frozen=True, slots=True)
class CombinatorialPurgedCV:
    """``C(N, k)`` splits and the ``(k / N) * C(N, k)`` out-of-sample paths they make.

    ``paths[p, g]`` is the number of the split whose output for group ``g`` belongs to
    path ``p``; every path takes each group from exactly one split and every
    (split, test group) pair is used by exactly one path.
    """

    splits: tuple[Split, ...]
    groups: IntArray  # group of each sample
    paths: IntArray  # shape (paths, n_groups)

    @property
    def n_groups(self) -> int:
        return int(self.paths.shape[1])

    @property
    def n_paths(self) -> int:
        return int(self.paths.shape[0])

    def assemble(self, outputs: list[FloatArray]) -> FloatArray:
        """Per-sample out-of-sample values of each path, shape (paths, samples).
        ``outputs[s]`` holds one value per row of ``splits[s].test``, in that order."""
        if len(outputs) != len(self.splits):
            raise ValueError("one output array is needed per split")
        position: list[IntArray] = []
        for split, values in zip(self.splits, outputs, strict=True):
            if len(values) != len(split.test):
                raise ValueError("an output array does not match its split's test rows")
            where = np.full(len(self.groups), -1, dtype=np.int64)
            where[split.test] = np.arange(len(split.test))
            position.append(where)
        result = np.empty((self.n_paths, len(self.groups)), dtype=np.float64)
        for path in range(self.n_paths):
            for group in range(self.n_groups):
                rows = np.flatnonzero(self.groups == group)
                source = int(self.paths[path, group])
                result[path, rows] = np.asarray(outputs[source], dtype=np.float64)[
                    position[source][rows]
                ]
        return result


def cpcv_paths(n_groups: int, k_test: int) -> IntArray:
    """Path table of combinatorial CV: for each group, the splits that test it, in
    order; path ``p`` takes the ``p``-th of them."""
    if not 1 <= k_test < n_groups:
        raise ValueError("k_test must be between 1 and n_groups - 1")
    n_paths = math.comb(n_groups - 1, k_test - 1)
    paths = np.empty((n_paths, n_groups), dtype=np.int64)
    taken = [0] * n_groups
    for number, combo in enumerate(combinations(range(n_groups), k_test)):
        for group in combo:
            paths[taken[group], group] = number
            taken[group] += 1
    return paths


def combinatorial_purged_cv(
    t0: ArrayLike, t1: ArrayLike, n_groups: int = 10, k_test: int = 2, embargo: int = 0
) -> CombinatorialPurgedCV:
    """Every combination of ``k_test`` of ``n_groups`` contiguous time groups is a test
    set once (default 10 and 2: 45 splits, 9 paths)."""
    start, end = _intervals(t0, t1)
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    paths = cpcv_paths(n_groups, k_test)
    groups = time_groups(start, n_groups)
    splits = tuple(
        _split(start, end, groups, combo, embargo)
        for combo in combinations(range(n_groups), k_test)
    )
    return CombinatorialPurgedCV(splits, groups, paths)


def walk_forward(
    t0: ArrayLike,
    t1: ArrayLike,
    *,
    min_train_sessions: int,
    refit_every: int = 21,
    mode: Literal["anchored", "rolling"] = "anchored",
    window_sessions: int | None = None,
    embargo: int = 0,
) -> list[Split]:
    """Refit splits in time order: train on the sessions before a refit point (all of
    them when anchored, the last ``window_sessions`` when rolling), test on the next
    ``refit_every`` sessions. A training label must end before the test block starts,
    with ``embargo`` sessions between them."""
    start, end = _intervals(t0, t1)
    if min_train_sessions < 1 or refit_every < 1 or embargo < 0:
        raise ValueError("min_train_sessions and refit_every must be >= 1, embargo >= 0")
    if mode == "rolling" and (window_sessions is None or window_sessions < 1):
        raise ValueError("a rolling walk-forward needs window_sessions >= 1")
    times = np.unique(start)
    splits: list[Split] = []
    for number, begin in enumerate(range(min_train_sessions, len(times), refit_every)):
        block = times[begin : begin + refit_every]
        first = int(block[0])
        in_test = (start >= first) & (start <= int(block[-1]))
        keep = (start < first) & (end < first - embargo)
        if mode == "rolling" and window_sessions is not None:
            keep &= start >= int(times[max(0, begin - window_sessions)])
        splits.append(
            Split(
                np.flatnonzero(keep).astype(np.int64),
                np.flatnonzero(in_test).astype(np.int64),
                (number,),
                ((first, int(end[in_test].max())),),
            )
        )
    if not splits:
        raise ValueError("no session is left to test on after min_train_sessions")
    return splits


def check_no_leak(split: Split, t0: ArrayLike, t1: ArrayLike, embargo: int = 0) -> None:
    """Pitfall P21: no training label interval overlaps a test span and no training
    ``t0`` lies in the embargo window after one. Raises ``CVLeakError`` otherwise."""
    start, end = _intervals(t0, t1)
    trained = np.zeros(len(start), dtype=bool)
    trained[split.train] = True
    if trained[split.test].any():
        raise CVLeakError("a sample is in both the training and the test set")
    train_start, train_end = start[split.train], end[split.train]
    for first, last in split.test_spans:
        if ((train_start <= last) & (train_end >= first)).any():
            raise CVLeakError(f"a training label overlaps the test span {first}..{last}")
        if ((train_start > last) & (train_start <= last + embargo)).any():
            raise CVLeakError(f"a training sample starts within the embargo after {last}")
