"""A simulated market for the tests of the risk models: factors and noise are known, so
every forecast can be held against the truth."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from bt.risk import exposures as ex
from bt.risk.factor_returns import FactorReturns, factor_returns


@dataclass(frozen=True)
class World:
    """200 names, 6 industries, 3 slowly moving styles, fat-tailed returns whose
    volatility can swing."""

    exposures: ex.Exposures
    returns: FactorReturns
    hidden: np.ndarray  # names that share the risk no factor describes, if there is one


def make_world(sessions: int, swing: float, *, hidden: float = 0.0, since: int = 1) -> World:
    """``swing``: how far the log volatility moves up and down. ``hidden``: daily
    volatility of a shock that 20 names of all industries share from row ``since``."""
    rng = np.random.default_rng(9)
    t, n, k = sessions, 200, 3
    sector = np.arange(n) % 6
    cap = np.tile(np.exp(rng.normal(10, 1.0, n)), (t, 1))
    style = np.empty((t, n, k))
    style[0] = rng.standard_normal((n, k))
    keep = 0.998
    for row in range(1, t):
        style[row] = keep * style[row - 1] + math.sqrt(1 - keep**2) * rng.standard_normal((n, k))
    level = np.exp(swing * np.sin(np.arange(t) / 90))[:, None]

    def shock(*shape: int) -> np.ndarray:
        return rng.standard_t(8, shape) / math.sqrt(8 / 6)

    own = rng.uniform(0.012, 0.028, n)
    returns = np.full((t, n), np.nan)
    country = 0.010 * level * shock(t, 1)
    industry = 0.005 * level * shock(t, 6)
    payoff = 0.003 * level * shock(t, k)
    returns[1:] = (
        country[1:]
        + industry[1:, sector]
        + (style[:-1] * payoff[1:, None, :]).sum(axis=2)
        + own * (level * shock(t, n))[1:]
    )
    # a stream of its own, so that the rest of the world is the same with and without
    other = np.random.default_rng(21)
    group = np.sort(other.choice(n, 20, replace=False))
    common = hidden * level * other.standard_t(8, (t, 1)) / math.sqrt(8 / 6)
    returns[np.ix_(np.arange(since, t), group)] += common[since:]
    yes = np.ones((t, n), dtype=bool)
    macro = np.array([0, 0, 1, 1, 2, 2, 3])
    exposures = ex.Exposures(
        tuple(range(n)),
        ("A", "B", "C"),
        style,
        np.tile(sector, (t, 1)),
        macro,
        np.tile(sector, (t, 1)),
        np.tile(np.array([0, 1, 2, 3, 4, 5, 10]), (t, 1)),
        cap,
        returns,
        yes,
        yes,
    )
    return World(exposures, factor_returns(exposures, 5.0), group)


def late(world: World, row: int, *sectors: int) -> World:
    """The same market, in which these industries get their first shares on ``row``."""
    found, new = world.exposures, np.isin(world.exposures.sector[0], sectors)
    estimation, group = found.estimation.copy(), found.group.copy()
    estimation[:row, new], group[:row, new] = False, ex.NO_GROUP
    exposures = replace(found, estimation=estimation, group=group)
    return World(exposures, factor_returns(exposures, 5.0), world.hidden)


def as_macro(world: World, rows: slice, *sectors: int) -> World:
    """The same market, in which these industries are in their macro-sector on these rows."""
    found, group = world.exposures, world.exposures.group.copy()
    of_sector = found.group_of_sector.copy()
    for one in sectors:
        macro = found.sectors + found.macro_of[one]
        group[rows, found.sector[0] == one] = of_sector[rows, one] = macro
    exposures = replace(found, group=group, group_of_sector=of_sector)
    return World(exposures, factor_returns(exposures, 5.0), world.hidden)
