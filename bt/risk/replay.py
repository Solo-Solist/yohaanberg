"""Past crises replayed on today's book (spec 07 s6.3; ticket P3-12): the factor returns
of the episode at today's exposures, plus the specific returns the names had then."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.risk.exposures import Exposures
from bt.risk.factor_returns import FactorReturns
from bt.risk.model import Snapshot
from bt.risk.scenario_config import HistoricalConfig, UnlistedConfig, Window

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Replay:
    """Fractions of NAV; a loss is negative."""

    pnl: float
    worst_day: float
    peak_to_trough: float
    unlisted: float  # part of ``pnl`` that stands for names without a history


@dataclass(frozen=True)
class Episode:
    growth: FloatArray  # (sessions, names): return of each name since the eve
    fall: FloatArray  # loss of a long position in a name without a history, 0 for others
    rise: FloatArray  # and of a short one

    def run(self, weights: FloatArray) -> Replay:
        """The book is bought on the eve and left alone. The shocks of names without a
        history are independent of one another, so they add up as squares; they build up
        evenly over the episode."""
        path = self.growth @ weights
        shock = np.where(weights > 0, self.fall, self.rise) * weights
        unlisted = float(np.sqrt((shock**2).sum()))
        path = path - unlisted * np.arange(1, len(path) + 1) / len(path)
        level = np.concatenate([[1.0], 1.0 + path])
        return Replay(
            float(path[-1]),
            float((level[1:] / level[:-1] - 1).min()),
            float((level / np.maximum.accumulate(level) - 1).min()),
            -unlisted,
        )


def _rows(window: Window, dates: FloatArray | NDArray[np.datetime64], valid: BoolArray) -> slice:
    """The sessions of the window; empty when the history does not cover all of it."""
    inside = (dates >= np.datetime64(window.start)) & (dates <= np.datetime64(window.end))
    covered = dates[0] < np.datetime64(window.start) and dates[-1] >= np.datetime64(window.end)
    if not (covered and inside.any() and valid[inside].all()):
        return slice(0, 0)
    rows = np.flatnonzero(inside)
    return slice(int(rows[0]), int(rows[-1]) + 1)


def _size_group(cap: FloatArray, groups: int) -> IntArray:
    cuts = np.quantile(cap, np.arange(1, groups) / groups)
    return np.searchsorted(cuts, cap).astype(np.int64)


def _unlisted_shocks(
    own: FloatArray,
    exposures: Exposures,
    snapshot: Snapshot,
    eve: int,
    listed: BoolArray,
    config: UnlistedConfig,
) -> tuple[FloatArray, FloatArray]:
    total = np.prod(1.0 + np.nan_to_num(own), axis=0) - 1.0
    then = np.flatnonzero(listed & np.isfinite(exposures.cap[eve]))
    sector_then = exposures.sector[eve, then]
    size_then = _size_group(exposures.cap[eve, then], config.size_groups)
    sector_now = exposures.sector[snapshot.row, snapshot.names]
    size_now = _size_group(exposures.cap[snapshot.row, snapshot.names], config.size_groups)
    fall, rise = np.zeros(len(sector_now)), np.zeros(len(sector_now))
    for i in np.flatnonzero(~listed[snapshot.names]):
        alike = sector_then == sector_now[i]
        for chosen in (alike & (size_then == size_now[i]), alike, np.ones(len(then), bool)):
            if chosen.sum() >= config.min_names:
                break
        low, high = np.quantile(total[then[chosen]], [1 - config.percentile, config.percentile])
        fall[i], rise[i] = max(-low, 0.0), max(high, 0.0)
    return fall, rise


def episodes(
    dates: Sequence[dt.date],
    exposures: Exposures,
    returns: FactorReturns,
    snapshot: Snapshot,
    config: HistoricalConfig,
) -> dict[str, Episode]:
    """By id, those the history up to the day of ``snapshot`` covers from before the first
    to the last day. The others are left out: compare with ``config.episodes``."""
    known = np.array(dates[: snapshot.row + 1], dtype="datetime64[D]")
    valid = np.isfinite(returns.country[: snapshot.row + 1])
    active = np.unique(exposures.group[snapshot.row, snapshot.names])
    out: dict[str, Episode] = {}
    for episode in config.episodes:
        rows = _rows(episode, known, valid)
        if rows.stop == 0:
            continue
        own = returns.specific[rows]
        share = np.isfinite(own).mean(axis=0)
        listed = share >= config.unlisted.min_window_share
        common = returns.columns(rows, active) @ snapshot.exposures.T
        specific = np.where(listed, np.nan_to_num(own), 0.0)[:, snapshot.names]
        out[episode.id] = Episode(
            np.cumprod(1.0 + common + specific, axis=0) - 1.0,
            *_unlisted_shocks(own, exposures, snapshot, rows.start - 1, listed, config.unlisted),
        )
    return out
