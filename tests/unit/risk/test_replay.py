"""P3-12: past crises replayed on today's book."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pytest

from bt.risk.factor_returns import FactorReturns, factor_returns
from bt.risk.replay import Episode, episodes
from bt.risk.scenario_config import EpisodeConfig, HistoricalConfig, load_scenarios
from tests.conftest import CONFIG_DIR
from tests.unit.risk.risk_fixtures import World, make_world
from tests.unit.risk.test_var import days, snapshot_of

HISTORICAL = load_scenarios(CONFIG_DIR).historical
DATES = days(400)
GROUP = np.arange(3, 200, 23)  # nine names of several industries


def config_for(*windows: tuple[str, int, int]) -> HistoricalConfig:
    return HISTORICAL.model_copy(
        update={
            "episodes": tuple(
                EpisodeConfig(id=i, name=i, start=DATES[a], end=DATES[b]) for i, a, b in windows
            )
        }
    )


def crash(rows: slice, per_day: float) -> World:
    """The world with nine names that lose this much a day, on top of everything else."""
    world = make_world(400, 0.0)
    returns = world.exposures.returns.copy()
    returns[rows, GROUP[:, None]] -= per_day
    exposures = replace(world.exposures, returns=returns)
    return replace(world, exposures=exposures, returns=factor_returns(exposures, 5.0))


def test_the_spec_has_thirteen_episodes() -> None:
    assert [e.id for e in HISTORICAL.episodes] == [f"S{k}" for k in range(1, 14)]


def test_t14_a_group_crash_is_reproduced() -> None:
    """Nine names lose about 45% in six sessions, as the Adani group did in January 2023.
    Replayed on a book bought later, at the exposures of that later day."""
    world = crash(slice(200, 206), 0.083)
    book = np.zeros(200)
    book[GROUP] = 1 / 9
    snap = snapshot_of(world, 390)
    replayed = episodes(DATES, world.exposures, world.returns, snap, config_for(("S7", 200, 205)))
    got = replayed["S7"].run(book)
    held = np.cumprod(1 + world.exposures.returns[200:206, GROUP], axis=0).mean(axis=1)
    assert held[-1] - 1 == pytest.approx(-0.45, abs=0.03)
    assert got.pnl == pytest.approx(held[-1] - 1, abs=0.02)
    path = np.concatenate([[1.0], held])
    assert got.worst_day == pytest.approx((path[1:] / path[:-1] - 1).min(), abs=0.02)
    assert got.peak_to_trough == pytest.approx(held.min() - 1, abs=0.02)
    assert got.unlisted == 0.0
    # the same names sold short gain, half the size is half the loss
    assert replayed["S7"].run(-book).pnl == pytest.approx(-got.pnl)
    assert replayed["S7"].run(book / 2).pnl == pytest.approx(got.pnl / 2)


def test_the_path_of_a_book() -> None:
    growth = np.array([[0.10, 0.0], [0.21, -0.5], [0.0, -0.4]])
    episode = Episode(growth, np.zeros(2), np.zeros(2))
    got = episode.run(np.array([1.0, 0.2]))
    # NAV 1, 1.10, 1.11, 0.92
    assert got.pnl == pytest.approx(-0.08)
    assert got.worst_day == pytest.approx(0.92 / 1.11 - 1)
    assert got.peak_to_trough == pytest.approx(0.92 / 1.11 - 1)
    # names without a history: independent shocks, spread over the three days
    young = Episode(np.zeros((3, 2)), np.array([0.3, 0.3]), np.array([0.6, 0.6]))
    got = young.run(np.array([0.1, -0.1]))
    assert got.pnl == got.unlisted == pytest.approx(-np.hypot(0.03, 0.06))
    assert got.worst_day > got.pnl / 2


def test_a_name_without_a_history_gets_the_shock_of_its_kind() -> None:
    world = make_world(400, 0.0)
    specific = world.returns.specific.copy()
    specific[:300, [5, 6]] = np.nan  # listed on row 300
    specific[205, 8] = np.nan  # one day without a price is not that
    returns = replace(world.returns, specific=specific)
    snap = snapshot_of(world, 399)
    caps = world.exposures.cap.copy()
    caps[300:] = caps[300:, ::-1]  # sizes have changed since
    exposures = replace(world.exposures, cap=caps)
    config = config_for(("X", 200, 219))
    got = episodes(DATES, exposures, returns, snap, config)["X"]
    young = np.isin(np.arange(200), [5, 6])
    assert (got.fall[~young] == 0).all()
    assert (got.rise[~young] == 0).all()
    total = np.prod(1 + np.nan_to_num(specific[200:220]), axis=0) - 1
    cap, sector = caps[199], exposures.sector[199]
    third = np.searchsorted(np.quantile(cap[~young], [1 / 3, 2 / 3]), cap)
    now = np.searchsorted(np.quantile(caps[399], [1 / 3, 2 / 3]), caps[399])
    alike = ~young & (sector == sector[5]) & (third == now[5])
    kin = ~young & (sector == sector[5])
    for least, pool in ((alike.sum(), alike), (alike.sum() + 1, kin), (kin.sum() + 1, ~young)):
        rule = config.unlisted.model_copy(update={"min_names": int(least)})
        wider = config.model_copy(update={"unlisted": rule})
        shocks = episodes(DATES, exposures, returns, snap, wider)["X"]
        low, high = np.quantile(total[pool], [0.01, 0.99])
        assert (shocks.fall[5], shocks.rise[5]) == pytest.approx((-low, high))
    # only the factors move it otherwise
    common = returns.columns(slice(200, 220), np.arange(6)) @ snap.exposures[5]
    np.testing.assert_allclose(got.growth[:, 5], np.cumprod(1 + common) - 1)


@pytest.mark.pitfall("P1")
def test_only_episodes_the_history_covers_and_no_later_day() -> None:
    world = make_world(400, 0.0)
    snap = snapshot_of(world, 300)
    config = config_for(
        ("first", 0, 10), ("early", 1, 10), ("day", 50, 50), ("today", 290, 300),
        ("half", 295, 305), ("later", 310, 320),
    )  # fmt: skip
    got = episodes(DATES, world.exposures, world.returns, snap, config)
    # row 0 is the first price, so row 1 is the first return
    assert sorted(got) == ["day", "early", "today"]
    before = config_for(("before", 5, 8)).model_copy(
        update={"episodes": (EpisodeConfig(id="b", name="b", start=dt.date(2014, 12, 1),
                                           end=DATES[8]),)}
    )  # fmt: skip
    assert episodes(DATES, world.exposures, world.returns, snap, before) == {}
    # a hole in the factor returns
    holed = replace(world.returns, country=world.returns.country.copy())
    holed.country[55] = np.nan
    assert sorted(
        episodes(DATES, world.exposures, holed, snap, config_for(("a", 50, 60), ("b", 60, 70)))
    ) == ["b"]
    cut = FactorReturns(
        *(getattr(world.returns, f)[:301] for f in FactorReturns.__dataclass_fields__)
    )
    again = episodes(DATES[:301], world.exposures, cut, snap, config)
    for name, episode in got.items():
        np.testing.assert_array_equal(episode.growth, again[name].growth)
