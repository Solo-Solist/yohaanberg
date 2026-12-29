"""Stage D: from member predictions to the score (spec 04 s4.6; ticket P3-05).

Per horizon (5, 21, 63 sessions):

1. each member's prediction is rank-gaussed per date;
2. a member is dropped for the next month if its trailing 24-month rank IC is under half
   of the median member's (``filter_members``, ``member_schedule``);
3. equal weight across families, members of one family averaged first (``blend_members``);
4. partial neutralisation: the sector means go, and half of what sector-demeaned styles
   explain (``neutralise_partly``), then rank-gauss.

Across horizons:

5. the horizon blend (``blend_horizons``; yearly ``reestimate_blend``);
6. an exponentially weighted mean through time, half-life 5 sessions (``smooth``), and
   the bound on style exposures once more (``bound_exposures``);
7. the crowding guard (``crowding_guard``): before a rebalance of the momentum index, a
   name the index is about to buy may not be in our top decile on momentum alone.

``ensemble_score`` runs all of it. A member other than the baseline takes part only with
an enabled ``Promotion`` (T14). A row uses that row and earlier ones only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.common.calendars import TradingCalendar
from bt.factors.preprocess import CrossSection, merged_sectors, rank_gauss, standardise, winsorise
from bt.factors.price_volume import momentum_basket
from bt.signals.config import EnsembleConfig, MemberFilterConfig, NeutralisationConfig
from bt.signals.linear import ICHistory, month_end_rows
from bt.signals.members import Promotion

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

LOG_MCAP, BETA = "LOG_MCAP", "BETA"
_STRENGTH_STEPS = 21


def rank_gauss_rows(panel: FloatArray) -> FloatArray:
    out = np.full(panel.shape, np.nan)
    for t in range(len(panel)):
        out[t] = rank_gauss(panel[t])
    return out


# ------------------------------------------------------------------- step 2: the filter


@dataclass(frozen=True)
class FilterDecision:
    decided_on: dt.date
    kept: tuple[str, ...]
    dropped: tuple[str, ...]
    not_judged: tuple[str, ...]  # too little realised IC; kept
    mean_ic: dict[str, float]  # of the judged members
    median: float  # NaN when nobody could be judged


def filter_members(
    history: ICHistory, as_of: dt.date, config: MemberFilterConfig
) -> FilterDecision:
    """Who takes part in the month after ``as_of``, from the monthly out-of-sample rank
    ICs of the members whose labels were complete by then. With a median that is not
    positive, half of it is no bar (it would drop the median member itself), so nobody is
    dropped."""
    known = history.as_of(as_of)
    recent = known.ic[-config.trailing_months :]
    means, waiting = {}, []
    for k, name in enumerate(history.factors):
        column = recent[:, k]
        column = column[np.isfinite(column)]
        if len(column) < config.min_months:
            waiting.append(name)
        else:
            means[name] = float(column.mean())
    median = float(np.median(list(means.values()))) if means else float("nan")
    dropped = (
        tuple(sorted(n for n, ic in means.items() if ic < config.min_share_of_median * median))
        if median > 0
        else ()
    )
    kept = tuple(sorted(set(history.factors) - set(dropped)))
    return FilterDecision(as_of, kept, dropped, tuple(sorted(waiting)), means, median)


def member_schedule(
    history: ICHistory, sessions: Sequence[dt.date], config: MemberFilterConfig
) -> tuple[list[tuple[str, ...]], tuple[FilterDecision, ...]]:
    """The members in use on each session: a decision at a month end holds from the next
    session to the next month end. Before the first month end everybody is in."""
    everybody = tuple(sorted(history.factors))
    decisions = {
        int(row): filter_members(history, sessions[int(row)], config)
        for row in month_end_rows(sessions)
    }
    members, current = [], everybody
    for t in range(len(sessions)):
        members.append(current)
        if t in decisions:
            current = decisions[t].kept
    return members, tuple(decisions[row] for row in sorted(decisions))


# -------------------------------------------------------------------- step 3: the blend


def admitted_members(
    names: Sequence[str], promotions: Mapping[str, Promotion], config: EnsembleConfig
) -> tuple[str, ...]:
    """The baseline, and the members T14 has enabled."""
    unknown = sorted(set(names) - set(config.families))
    if unknown:
        raise ValueError(f"members {unknown} have no family in the configuration")
    return tuple(
        sorted(
            name
            for name in names
            if name == config.baseline or (name in promotions and promotions[name].enabled)
        )
    )


def blend_members(
    predictions: Mapping[str, FloatArray],
    in_use: Sequence[Sequence[str]],
    families: Mapping[str, str],
) -> FloatArray:
    """Steps 1 and 3. ``in_use[t]`` are the members of row ``t``; members without a
    panel are ignored. Every member must have scored the same names on a date."""
    ranked = {name: rank_gauss_rows(panel) for name, panel in predictions.items()}
    shapes = {panel.shape for panel in ranked.values()}
    if len(shapes) != 1:
        raise ValueError("the members' panels must exist and have one shape")
    out = np.full(next(iter(shapes)), np.nan)
    for t in range(len(out)):
        names = sorted(set(in_use[t]) & set(ranked))
        if not names:
            raise ValueError(f"no member is in use on row {t}")
        valid = np.isfinite(ranked[names[0]][t])
        if any((np.isfinite(ranked[name][t]) != valid).any() for name in names[1:]):
            raise ValueError(f"the members scored different names on row {t}")
        groups: dict[str, list[FloatArray]] = {}
        for name in names:
            groups.setdefault(families[name], []).append(ranked[name][t])
        out[t] = np.mean([np.mean(rows, axis=0) for _, rows in sorted(groups.items())], axis=0)
    return out


# ----------------------------------------------------------- step 4: partial neutralisation


@dataclass(frozen=True)
class Neutralised:
    values: FloatArray  # rank-gaussed
    style_strength: float  # the configured one, or more where the bound asked for it
    before: dict[str, float]  # correlation of the signal with each style
    after: dict[str, float]


def _demean_by(groups: IntArray, values: FloatArray) -> FloatArray:
    """``values`` (names, columns) less the mean of the name's group."""
    count = np.bincount(groups)
    out = np.empty(values.shape)
    for j in range(values.shape[1]):
        total = np.bincount(groups, weights=values[:, j])
        out[:, j] = values[:, j] - (total / np.maximum(count, 1))[groups]
    return out


def _correlations(p: FloatArray, styles: FloatArray) -> FloatArray:
    """Correlation of ``p`` with each column; the columns have mean 0 and sd 1 (or are
    all 0)."""
    spread = float(p.std())
    if spread == 0:
        return np.zeros(styles.shape[1])
    return np.asarray(styles.T @ (p - p.mean()) / (len(p) * spread), dtype=np.float64)


def style_matrix(
    section: CrossSection, styles: Mapping[str, FloatArray], names: BoolArray
) -> tuple[tuple[str, ...], FloatArray]:
    """Log market cap, beta and ``styles`` for the ``names`` of one date: winsorised,
    mean 0, sd 1, a missing value 0."""
    raw = {LOG_MCAP: section.log_mcap, BETA: section.beta, **styles}
    columns = []
    for values in raw.values():
        clipped, _ = winsorise(values[names])
        columns.append(np.nan_to_num(standardise(clipped)))
    return tuple(raw), np.column_stack(columns)


def neutralise_partly(
    p: FloatArray,
    section: CrossSection,
    styles: Mapping[str, FloatArray],
    config: NeutralisationConfig,
) -> Neutralised:
    """Step 4 on one date: ``p' = p - a_sector x (sector mean of p) - a_style x S b`` with
    ``S`` the styles less their sector means and ``b`` the regression of ``p`` on ``S``.
    With both strengths at 1 this is the residual of ``p`` on sector dummies and styles
    together. The styles are taken within sectors so that a sector strength of 1 leaves
    exactly nothing of the sectors whatever the style strength is.

    Where the result still correlates with a style by more than
    ``config.max_style_exposure``, the style strength goes up in steps until it does not."""
    return _neutralise(p, section, styles, config, start=config.style_strength)


def bound_exposures(
    score: FloatArray,
    section: CrossSection,
    styles: Mapping[str, FloatArray],
    config: NeutralisationConfig,
) -> Neutralised:
    """The bound of step 4 again, on the score after blending and smoothing: averaging
    predictions cancels what they do not share, and what they share is the styles, so the
    exposure of the average can be above that of every part. A score within the bound is
    returned as it is; otherwise sectors and as much of the styles as needed are taken
    out."""
    return _neutralise(score, section, styles, config, start=None)


def _neutralise(
    p: FloatArray,
    section: CrossSection,
    styles: Mapping[str, FloatArray],
    config: NeutralisationConfig,
    *,
    start: float | None,
) -> Neutralised:
    """``start`` is the least style strength; None: leave ``p`` alone if it is within the
    bound, else start from 0."""
    needed = [name for name in config.styles if name not in config.pending_styles]
    absent = [name for name in needed if name not in styles]
    if absent:
        raise ValueError(f"no values for styles {absent}")
    names = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    if not names.any():
        return Neutralised(out, start or 0.0, {}, {})
    labels, matrix = style_matrix(section, {name: styles[name] for name in needed}, names)
    signal = p[names]
    before = _correlations(signal, matrix)
    exposure = dict(zip(labels, before.tolist(), strict=True))
    if start is None and (np.abs(before) <= config.max_style_exposure).all():
        return Neutralised(p.copy(), 0.0, exposure, exposure)
    index = np.flatnonzero(names)
    sectors, _ = merged_sectors(
        [section.sector[i] for i in index],
        [section.macro_sector[i] for i in index],
        min_names=config.min_sector_names,
    )
    _, groups = np.unique(np.array(sectors), return_inverse=True)
    within = _demean_by(groups, signal[:, None])[:, 0]
    sector_part = signal - within
    inside = _demean_by(groups, matrix)
    slopes, *_ = np.linalg.lstsq(inside, within, rcond=None)
    style_part = inside @ slopes
    base = signal - config.sector_strength * sector_part
    for strength in np.linspace(start or 0.0, 1.0, _STRENGTH_STEPS):
        result = rank_gauss(base - strength * style_part)
        after = _correlations(result, matrix)
        if (np.abs(after) <= config.max_style_exposure).all():
            break
    out[names] = result
    return Neutralised(
        out,
        float(strength),
        exposure,
        dict(zip(labels, after.tolist(), strict=True)),
    )


# --------------------------------------------------------------- steps 5 and 6: horizons, time


def blend_horizons(scores: Mapping[int, FloatArray], weights: Mapping[int, float]) -> FloatArray:
    """Step 5: the weighted sum over the horizons. A name needs a value at each."""
    if set(scores) != set(weights):
        raise ValueError(f"scores for {sorted(scores)}, weights for {sorted(weights)}")
    if min(weights.values()) < 0 or not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("horizon weights must not be negative and must sum to 1")
    total = np.zeros(next(iter(scores.values())).shape)
    for horizon in sorted(scores):
        total = total + weights[horizon] * scores[horizon]
    return total


def reestimate_blend(
    realised_ic: Mapping[int, float], initial: Mapping[int, float], shrinkage: float
) -> dict[int, float]:
    """Step 5, once a year: weights proportional to the realised rank IC of each
    horizon's score at the 21-session holding period (a negative one counts as 0), moved
    ``shrinkage`` of the way back to the initial weights."""
    if set(realised_ic) != set(initial):
        raise ValueError("one realised IC per horizon of the initial weights")
    if not all(np.isfinite(ic) for ic in realised_ic.values()):
        raise ValueError("realised ICs must be finite")
    useful = {h: max(ic, 0.0) for h, ic in realised_ic.items()}
    total = sum(useful.values())
    if total == 0:
        return dict(initial)
    return {h: shrinkage * initial[h] + (1 - shrinkage) * useful[h] / total for h in initial}


def smooth(panel: FloatArray, half_life: float) -> FloatArray:
    """Step 6: exponentially weighted mean over the sessions a name had a value; the
    weights of a name's history sum to 1, so a new name starts at its own value. NaN
    where the name has no value on the session."""
    decay = 0.5 ** (1.0 / half_life)
    total, weight = np.zeros(panel.shape[1]), np.zeros(panel.shape[1])
    out = np.full(panel.shape, np.nan)
    for t, row in enumerate(panel):
        valid = np.isfinite(row)
        total = decay * total + np.where(valid, row, 0.0)
        weight = decay * weight + valid
        out[t, valid] = total[valid] / weight[valid]
    return out


# -------------------------------------------------------------- step 7: the crowding guard


@dataclass(frozen=True)
class Guarded:
    score: FloatArray
    capped: BoolArray
    overlap: FloatArray  # share of the projected basket in our top decile; NaN without one


def projected_basket(momentum: FloatArray, eligible: BoolArray, *, size: int) -> BoolArray:
    """The basket the momentum index would hold if it were rebalanced on each row: the
    ``size`` eligible names (members of its parent index) with the highest momentum score
    (factor F03, ``NMS``)."""
    ids = tuple(range(momentum.shape[1]))
    out = np.zeros(momentum.shape, dtype=bool)
    for t in range(len(momentum)):
        out[t, list(momentum_basket(momentum[t], ids, eligible[t], size=size))] = True
    return out


def sessions_to_rebalance(
    sessions: Sequence[dt.date], rebalances: Sequence[dt.date], calendar: TradingCalendar
) -> IntArray:
    """Sessions from each row to the next index rebalance; -1 when none is listed. The
    rebalance day itself is 0."""
    ahead = sorted(rebalances)
    out = np.full(len(sessions), -1, dtype=np.int64)
    for t, day in enumerate(sessions):
        following = next((r for r in ahead if r >= day), None)
        if following is not None:
            out[t] = calendar.count_sessions(day, following) - 1
    return out


def crowding_guard(
    score: FloatArray,
    without_momentum: FloatArray,
    projected: BoolArray,
    to_rebalance: IntArray,
    *,
    window: int,
    percentile: float,
) -> Guarded:
    """In the ``window`` sessions before a rebalance, a name of the projected basket whose
    score is above the given percentile of the date, but would not be without the momentum
    features, is held at that percentile.

    ``without_momentum`` is the score of the same pipeline with the momentum features at
    0. ``projected`` marks the basket the index is expected to hold next."""
    for name, panel in (("without_momentum", without_momentum), ("projected", projected)):
        if panel.shape != score.shape:
            raise ValueError(f"{name} has shape {panel.shape}, expected {score.shape}")
    out = score.copy()
    capped = np.zeros(score.shape, dtype=bool)
    overlap = np.full(len(score), np.nan)
    for t in range(len(score)):
        valid = np.isfinite(score[t])
        if not valid.any():
            continue
        limit = float(np.percentile(score[t, valid], percentile))
        above = valid & (score[t] > limit)
        if projected[t].any():
            overlap[t] = (above & projected[t]).sum() / projected[t].sum()
        if not 1 <= to_rebalance[t] <= window:
            continue
        if (valid & ~np.isfinite(without_momentum[t])).any():
            raise ValueError(f"a scored name has no score without momentum on row {t}")
        own = float(np.percentile(without_momentum[t, valid], percentile))
        capped[t] = above & projected[t] & (without_momentum[t] <= own)
        out[t, capped[t]] = limit
    return Guarded(out, capped, overlap)


# ------------------------------------------------------------------------- all of it


@dataclass(frozen=True)
class Crowding:
    """What the guard needs beside the score."""

    predictions: Mapping[int, Mapping[str, FloatArray]]  # with the momentum features at 0
    projected: BoolArray
    to_rebalance: IntArray


@dataclass(frozen=True)
class EnsembleResult:
    score: FloatArray  # NaN where not scored
    members: tuple[str, ...]  # admitted by T14
    decisions: dict[int, tuple[FilterDecision, ...]]  # per horizon
    neutralised: dict[int, tuple[Neutralised, ...]]  # per horizon, one per row
    bounded: tuple[Neutralised, ...]  # the score's exposures, before the guard
    guarded: Guarded | None


def ensemble_score(
    predictions: Mapping[int, Mapping[str, FloatArray]],
    histories: Mapping[int, ICHistory],
    sections: Sequence[CrossSection],
    styles: Mapping[str, FloatArray],
    promotions: Mapping[str, Promotion],
    config: EnsembleConfig,
    *,
    horizon_weights: Mapping[int, float],
    half_life: float,
    crowding: Crowding | None = None,
) -> EnsembleResult:
    """Steps 1 to 7. ``predictions[h][member]`` is a ``(sessions, names)`` panel of
    out-of-sample predictions, ``histories[h]`` the members' monthly rank ICs at that
    horizon, ``styles`` panels of the configured styles. Without ``crowding`` step 7 is
    skipped. Before the guard the score is rank-gaussed per date."""
    if set(histories) != set(predictions):
        raise ValueError("one IC history per horizon")
    sessions = tuple(section.day for section in sections)
    admitted: dict[int, tuple[str, ...]] = {
        h: admitted_members(tuple(panels), promotions, config) for h, panels in predictions.items()
    }
    if len(set(admitted.values())) != 1:
        raise ValueError("the horizons must have the same members")
    members = next(iter(admitted.values()))
    if config.baseline not in members:
        raise ValueError(f"no predictions of the baseline {config.baseline!r}")

    schedules, decisions = {}, {}
    for h, history in histories.items():
        schedules[h], decisions[h] = member_schedule(
            history.ordered(members), sessions, config.member_filter
        )

    style_rows = [{name: panel[t] for name, panel in styles.items()} for t in range(len(sections))]

    def run(
        panels: Mapping[int, Mapping[str, FloatArray]],
    ) -> tuple[FloatArray, dict[int, tuple[Neutralised, ...]], tuple[Neutralised, ...]]:
        per_horizon, details = {}, {}
        for h in panels:
            blended = blend_members(
                {name: panels[h][name] for name in members}, schedules[h], config.families
            )
            if len(blended) != len(sections):
                raise ValueError("one cross-section per row of the predictions")
            rows = tuple(
                neutralise_partly(
                    blended[t],
                    sections[t],
                    style_rows[t],
                    config.neutralisation,
                )
                for t in range(len(blended))
            )
            per_horizon[h] = np.vstack([row.values for row in rows])
            details[h] = rows
        smoothed = rank_gauss_rows(smooth(blend_horizons(per_horizon, horizon_weights), half_life))
        final = tuple(
            bound_exposures(smoothed[t], sections[t], style_rows[t], config.neutralisation)
            for t in range(len(smoothed))
        )
        return np.vstack([row.values for row in final]), details, final

    score, details, bounded = run(predictions)
    guarded = None
    if crowding is not None:
        if set(crowding.predictions) != set(predictions):
            raise ValueError("the guard needs predictions without momentum for every horizon")
        without, _, _ = run(crowding.predictions)
        guarded = crowding_guard(
            score,
            without,
            crowding.projected,
            crowding.to_rebalance,
            window=config.crowding_guard.window_sessions,
            percentile=config.crowding_guard.cap_percentile,
        )
        score = guarded.score
    return EnsembleResult(score, members, decisions, details, bounded, guarded)
