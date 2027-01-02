"""Daily cross-sectional regression of BT-IND1 (spec 07 s5.3).

``r = country + industry + sum of style exposure x style return + u``, weighted by the
root of market cap, with the cap-weighted industry returns summing to 0. The constraint
is built in by writing the largest industry's return through the others, so it holds to
rounding. Exposures of row ``t - 1`` explain the return of row ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.risk.exposures import NO_GROUP, Exposures

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

NOTHING = 1e-12  # less than that is rounding


@dataclass(frozen=True)
class DayFit:
    groups: IntArray  # industry groups with a return, rising
    industry_cap: FloatArray  # share of cap of each
    country: float
    industry: FloatArray
    style: FloatArray
    style_t: FloatArray
    r_squared: float  # weighted, on the winsorised returns
    mimicking: FloatArray  # (factors, names): weights whose return is the factor return


def winsorise_returns(returns: FloatArray, robust_sd: float) -> FloatArray:
    centre = float(np.median(returns))
    reach = robust_sd * 1.4826 * float(np.median(np.abs(returns - centre)))
    return np.clip(returns, centre - reach, centre + reach) if reach > 0 else returns


def fit_day(returns: FloatArray, group: IntArray, style: FloatArray, cap: FloatArray) -> DayFit:
    """One date, estimation names only, all values finite."""
    groups, code = np.unique(group, return_inverse=True)
    share = np.bincount(code, weights=cap) / cap.sum()
    n, g, k = len(returns), len(groups), style.shape[1]
    full = np.column_stack([np.ones(n), np.eye(g)[code], style])
    # full coefficients = restrict @ free ones; the largest industry is written out
    pivot = int(share.argmax())
    restrict = np.delete(np.eye(1 + g + k), 1 + pivot, axis=1)
    for j in range(g):
        if j != pivot:
            column = 1 + j - (j > pivot)
            restrict[1 + pivot, column] = -share[j] / share[pivot]
    root = np.sqrt(np.sqrt(cap))
    design = (full @ restrict) * root[:, None]
    if n <= design.shape[1]:
        raise ValueError(f"{n} names cannot carry {design.shape[1]} factors")
    pseudo = np.linalg.pinv(design)
    free = pseudo @ (returns * root)
    beta = restrict @ free
    residual = returns * root - design @ free
    noise = float(residual @ residual) / (n - design.shape[1])
    spread = np.sqrt(noise * np.maximum((pseudo**2).sum(axis=1), 1e-300))
    centred = returns * root - root * float(root**2 @ returns / (root**2).sum())
    return DayFit(
        groups,
        share,
        float(beta[0]),
        beta[1 : 1 + g],
        beta[1 + g :],
        (free / spread)[-k:] if noise > 0 else np.full(k, np.nan),
        1.0 - float(residual @ residual) / float(centred @ centred),
        restrict @ pseudo * root,
    )


@dataclass(frozen=True)
class FactorReturns:
    """Histories by session; row 0 and days without a model are NaN. Every sector and
    every macro-sector has a full series whatever was merged on a day: a merged sector
    has the return of the group it was in, a macro-sector that was not a factor the
    cap-weighted mean of its sectors."""

    country: FloatArray
    group: FloatArray  # (sessions, groups)
    style: FloatArray  # (sessions, styles)
    style_t: FloatArray
    specific: FloatArray  # (sessions, names), from the raw returns
    r_squared: FloatArray
    constraint: FloatArray  # cap-weighted sum of the industry returns
    alone: BoolArray  # (sessions, groups): a factor of its own on that day

    def columns(self, rows: slice, groups: IntArray) -> FloatArray:
        """``(sessions, factors)`` in the order of ``Snapshot.factors``."""
        return np.column_stack([self.country[rows], self.group[rows][:, groups], self.style[rows]])

    def moved(self, rows: slice, groups: IntArray) -> FloatArray:
        """The same, with NaN for an industry on a day without a share. It made 0 then, which is
        no return: counted as one it would say that nothing can happen to this industry."""
        out = self.columns(rows, groups)
        industry = out[:, 1 : 1 + len(groups)]
        industry[np.abs(industry) < NOTHING] = np.nan
        return out

    def by_itself(self, rows: slice, groups: IntArray) -> FloatArray:
        """The same, with NaN also for an industry on a day on which it was no factor of its own.
        It has the return of its neighbours then, and would seem to always move as they do."""
        out = self.moved(rows, groups)
        out[:, 1 : 1 + len(groups)][~self.alone[rows][:, groups]] = np.nan
        return out


def factor_returns(exposures: Exposures, winsor_robust_sd: float) -> FactorReturns:
    rows, names = exposures.returns.shape
    k = len(exposures.styles)
    out = FactorReturns(
        np.full(rows, np.nan),
        np.full((rows, exposures.groups), np.nan),
        np.full((rows, k), np.nan),
        np.full((rows, k), np.nan),
        np.full((rows, names), np.nan),
        np.full(rows, np.nan),
        np.full(rows, np.nan),
        np.zeros((rows, exposures.groups), dtype=np.bool_),
    )
    for t in range(1, rows):
        before = t - 1
        group, returns = exposures.group[before], exposures.returns[t]
        inside = exposures.estimation[before] & (group != NO_GROUP) & np.isfinite(returns)
        if inside.sum() <= len(np.unique(group[inside])) + k + 1:
            continue
        # At first the history is too short for some styles. Returns of 0 for them would
        # look like a factor without any risk.
        if not exposures.style[before, inside].any(axis=0).all():
            continue
        cap = exposures.cap[before]
        day = fit_day(
            winsorise_returns(returns[inside], winsor_robust_sd),
            group[inside],
            exposures.style[before, inside],
            cap[inside],
        )
        by_group = np.full(exposures.groups, np.nan)
        by_group[day.groups] = day.industry
        out.alone[t, day.groups] = True
        out.country[t], out.style[t], out.style_t[t] = day.country, day.style, day.style_t
        out.r_squared[t] = day.r_squared
        out.constraint[t] = float(day.industry_cap @ day.industry)
        modelled = (group != NO_GROUP) & np.isfinite(returns)
        out.specific[t, modelled] = (
            returns[modelled]
            - day.country
            - np.nan_to_num(by_group[group[modelled]])
            - exposures.style[before, modelled] @ day.style
        )
        out.group[t] = _complete(by_group, exposures, before, cap, inside)
    return out


def _complete(
    by_group: FloatArray, exposures: Exposures, row: int, cap: FloatArray, inside: BoolArray
) -> FloatArray:
    sectors = exposures.sectors
    size = np.bincount(exposures.sector[row, inside], weights=cap[inside], minlength=sectors)
    sector = by_group[exposures.group_of_sector[row]]
    macro = by_group[sectors:].copy()
    for m in np.flatnonzero(~np.isfinite(macro)):
        own = (exposures.macro_of == m) & np.isfinite(sector) & (size > 0)
        macro[m] = np.average(sector[own], weights=size[own]) if own.any() else 0.0
    sector = np.where(np.isfinite(sector), sector, macro[exposures.macro_of])
    return np.concatenate([sector, macro])
