from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.common.calendars import TradingCalendar
from bt.common.errors import ConfigError
from bt.common.timeutil import IST
from bt.data.master.index_membership import (
    Change,
    CountBreak,
    Interval,
    MembershipError,
    breaches,
    count_breaks,
    follow,
    load_indices,
    members_on,
    rebuild,
    replication_residuals,
)
from tests.conftest import CONFIG_DIR
from tests.unit.indices.index_fixtures import (
    CHANGES,
    CONFIG,
    DUMMY_IN,
    DUMMY_OUT,
    DUMMY_OUT_ANNOUNCED,
    HEROMOTOCO,
    HORIZON,
    INDIGO,
    INDUSINDBK,
    JIOFIN,
    MAXHEALTH,
    NIFTY,
    RELIANCE,
    SEED,
    SEED_DATE,
    SEPT_2025_ANNOUNCED,
    SEPT_2025_EFFECTIVE,
)

D = dt.date


@pytest.fixture(scope="module")
def nifty() -> list[Interval]:
    return rebuild(NIFTY, SEED_DATE, SEED, CHANGES, horizon=HORIZON)


def ids(intervals: list[Interval], day: dt.date) -> set[int]:
    return {i.security_id for i in members_on(intervals, day)}


# --- acceptance -------------------------------------------------------------------------


def test_at07_fifty_members_every_session_and_fifty_one_in_the_dummy_window(
    nifty: list[Interval],
) -> None:
    calendar = TradingCalendar.from_seed(CONFIG_DIR / "calendars", "NSE")
    sessions = list(calendar.sessions_in_range(HORIZON, D(2025, 10, 10)))
    assert len(sessions) > 650
    assert count_breaks(nifty, sessions, CONFIG.target_count[NIFTY]) == []

    in_window = [s for s in sessions if DUMMY_IN <= s < DUMMY_OUT]
    assert (in_window[0], in_window[-1]) == (D(2023, 7, 20), D(2023, 9, 6))
    for session in sessions:
        members = members_on(nifty, session)
        dummies = [m.security_id for m in members if m.is_dummy]
        assert len(members) == (51 if session in in_window else 50)
        assert dummies == ([JIOFIN] if session in in_window else [])


def test_at07_september_2025_changes_start_on_the_effective_date(nifty: list[Interval]) -> None:
    by_id = {i.security_id: i for i in nifty if i.security_id in (INDIGO, MAXHEALTH)}
    for security_id in (INDIGO, MAXHEALTH):
        entered = by_id[security_id]
        assert (entered.start, entered.end) == (SEPT_2025_EFFECTIVE, None)
        assert (entered.entry_observed, entered.announced_at) == (True, SEPT_2025_ANNOUNCED)
    for security_id in (HEROMOTOCO, INDUSINDBK):
        (left,) = [i for i in nifty if i.security_id == security_id]
        assert (left.start, left.end) == (HORIZON, SEPT_2025_EFFECTIVE)
        assert left.entry_observed is False  # a member at the horizon; entry not claimed
        assert left.announced_at is None
        assert left.exit_announced_at == SEPT_2025_ANNOUNCED
    day_before = D(2025, 9, 29)
    assert {HEROMOTOCO, INDUSINDBK} <= ids(nifty, day_before)
    assert not {INDIGO, MAXHEALTH} & ids(nifty, day_before)
    assert {INDIGO, MAXHEALTH} <= ids(nifty, SEPT_2025_EFFECTIVE)
    assert not {HEROMOTOCO, INDUSINDBK} & ids(nifty, SEPT_2025_EFFECTIVE)


def test_the_dummy_is_one_interval_with_both_announcements(nifty: list[Interval]) -> None:
    (dummy,) = [i for i in nifty if i.security_id == JIOFIN]
    assert (dummy.start, dummy.end, dummy.is_dummy) == (DUMMY_IN, DUMMY_OUT, True)
    assert dummy.exit_announced_at == DUMMY_OUT_ANNOUNCED
    assert RELIANCE in ids(nifty, DUMMY_IN)  # the parent stays


# --- the walk ---------------------------------------------------------------------------


def test_changes_after_the_seed_are_applied_forward() -> None:
    later = Change("X", D(2025, 12, 1), None, included=(9,), excluded=(1,))
    back = Change("X", D(2025, 3, 3), None, included=(1,), excluded=(8,))
    intervals = rebuild("X", D(2025, 6, 2), [1, 2], [later, back], horizon=D(2025, 1, 1))
    assert [(i.security_id, i.start, i.end, i.entry_observed) for i in intervals] == [
        (1, D(2025, 3, 3), D(2025, 12, 1), True),
        (2, D(2025, 1, 1), None, False),
        (8, D(2025, 1, 1), D(2025, 3, 3), False),
        (9, D(2025, 12, 1), None, True),
    ]


def test_a_security_can_leave_and_come_back() -> None:
    changes = [
        Change("X", D(2024, 3, 1), None, excluded=(1,), included=(3,)),
        Change("X", D(2025, 3, 3), None, included=(1,), excluded=(3,)),
    ]
    intervals = rebuild("X", D(2025, 6, 2), [1, 2], changes, horizon=D(2024, 1, 1))
    stays = [(i.start, i.end) for i in intervals if i.security_id == 1]
    assert stays == [(D(2024, 1, 1), D(2024, 3, 1)), (D(2025, 3, 3), None)]
    assert ids(intervals, D(2024, 6, 3)) == {2, 3}


def test_a_change_on_the_seed_date_is_already_in_the_seed() -> None:
    change = Change("X", D(2025, 6, 2), None, included=(1,), excluded=(3,))
    intervals = rebuild("X", D(2025, 6, 2), [1, 2], [change], horizon=D(2025, 1, 1))
    assert ids(intervals, D(2025, 5, 30)) == {2, 3}
    assert ids(intervals, D(2025, 6, 2)) == {1, 2}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (Change("X", D(2025, 3, 3), None, included=(7,)), "7 was included but is not a member"),
        (Change("X", D(2025, 3, 3), None, excluded=(1,)), "1 was excluded but is a member"),
        (Change("X", D(2025, 9, 1), None, included=(1,)), "1 was included but is a member"),
        (Change("X", D(2025, 9, 1), None, excluded=(7,)), "7 was excluded but is not a member"),
        (Change("X", D(2025, 3, 3), None, included=(1,), excluded=(1,)), "both included"),
        (Change("X", D(2025, 3, 3), None, included=(1, 1)), "listed twice"),
        (Change("X", D(2025, 3, 3), None, included=(1,), dummies=frozenset({2})), "dummy"),
        (Change("Y", D(2025, 3, 3), None, included=(1,)), "change for Y given to X"),
        (Change("X", D(2024, 3, 1), None, included=(1,)), "before the horizon"),
        (Change("X", D(2025, 3, 3), None, included=(1,), source="GUESS"), "unknown source"),
    ],
)
def test_a_change_that_does_not_fit_is_an_error(change: Change, message: str) -> None:
    with pytest.raises(MembershipError, match=message):
        rebuild("X", D(2025, 6, 2), [1, 2], [change], horizon=D(2025, 1, 1))


def test_seed_must_be_consistent() -> None:
    with pytest.raises(MembershipError, match="listed twice in the seed"):
        rebuild("X", D(2025, 6, 2), [1, 1], [], horizon=D(2025, 1, 1))
    with pytest.raises(MembershipError, match="seed 2024-06-03 is before the horizon"):
        rebuild("X", D(2024, 6, 3), [1], [], horizon=D(2025, 1, 1))


def test_a_proxy_history_is_labelled_as_such() -> None:
    change = Change("X", D(2025, 3, 3), None, included=(1,), excluded=(3,), source="PROXY")
    intervals = rebuild("X", D(2025, 6, 2), [1, 2], [change], horizon=D(2025, 1, 1))
    assert {i.security_id: i.source for i in intervals} == {1: "PROXY", 2: "SEED", 3: "SEED"}


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_walking_back_undoes_walking_forward(data: st.DataObject) -> None:
    """Simulate an index forward, then rebuild it from its final list and its changes."""
    start = D(2020, 1, 1)
    members = set(range(5))
    spare = set(range(5, 12))
    truth: dict[dt.date, set[int]] = {}
    changes: list[Change] = []
    day = start
    for _ in range(data.draw(st.integers(min_value=0, max_value=8))):
        day += dt.timedelta(days=data.draw(st.integers(min_value=1, max_value=40)))
        out = data.draw(st.sampled_from(sorted(members)))
        into = data.draw(st.sampled_from(sorted(spare)))
        truth[day - dt.timedelta(days=1)] = set(members)
        members = (members - {out}) | {into}
        spare = (spare - {into}) | {out}
        truth[day] = set(members)
        changes.append(Change("X", day, None, included=(into,), excluded=(out,)))
    seed_at = data.draw(st.integers(min_value=0, max_value=len(changes)))
    seed_date = start if seed_at == 0 else changes[seed_at - 1].effective_date
    seed = truth.get(seed_date, set(range(5))) if seed_at else set(range(5))

    intervals = rebuild("X", seed_date, sorted(seed), changes, horizon=start)

    for when, expected in truth.items():
        assert ids(intervals, when) == expected
    assert count_breaks(intervals, sorted(truth), 5) == []
    for security_id in range(12):  # stays of one security never overlap
        stays = sorted((i.start, i.end) for i in intervals if i.security_id == security_id)
        for (_, end), (next_start, _) in itertools.pairwise(stays):
            assert end is not None
            assert end <= next_start


# --- checks -----------------------------------------------------------------------------


def test_count_breaks_report_the_sessions_that_are_short_or_long(nifty: list[Interval]) -> None:
    broken = [i for i in nifty if i.security_id != HEROMOTOCO]  # a missing change
    sessions = [D(2025, 9, 26), D(2025, 9, 29), D(2025, 9, 30)]
    assert count_breaks(broken, sessions, 50) == [
        CountBreak(D(2025, 9, 26), 49, 0),
        CountBreak(D(2025, 9, 29), 49, 0),
    ]
    assert count_breaks(nifty, [D(2022, 12, 30)], 50) == []  # before the history starts
    assert count_breaks([], sessions, 50) == [CountBreak(s, 0, 0) for s in sessions]
    assert count_breaks(nifty, [DUMMY_IN], 51) == [CountBreak(DUMMY_IN, 50, 1)]


def test_replication_matches_the_official_return_when_membership_is_right() -> None:
    day = D(2025, 9, 30)
    intervals = [
        Interval("X", 1, D(2025, 1, 1), None, False, None),
        Interval("X", 2, D(2025, 1, 1), None, False, None),
        Interval("X", 3, D(2025, 1, 1), day, False, None),  # left on the day
        Interval("X", 9, D(2025, 1, 1), None, False, None, is_dummy=True),
    ]
    weights = {(1, day): 600.0, (2, day): 300.0, (3, day): 500.0, (9, day): 100.0}
    returns = {(1, day): 0.01, (2, day): -0.02, (3, day): 0.10}
    official = {day: (600 * 0.01 + 300 * -0.02 + 100 * 0.0) / 1000}

    (ok,) = replication_residuals(
        intervals, [day, D(2025, 10, 1)], returns=returns, weights=weights, official=official
    )
    assert ok.bps == pytest.approx(0.0, abs=1e-9)
    assert breaches([ok], CONFIG.replication_tolerance_bps) == []

    # The same day with the departed member still counted: the residual gives it away.
    stale = [replace(intervals[2], end=None), *intervals[:2], intervals[3]]
    (off,) = replication_residuals(
        stale, [day], returns=returns, weights=weights, official=official
    )
    assert off.bps is not None
    assert off.bps > 300
    assert breaches([off], CONFIG.replication_tolerance_bps) == [off]


def test_replication_is_not_computed_from_partial_data() -> None:
    day = D(2025, 9, 30)
    intervals = [
        Interval("X", 1, D(2025, 1, 1), None, False, None),
        Interval("X", 2, D(2025, 1, 1), None, False, None),
    ]
    (residual,) = replication_residuals(
        intervals, [day], returns={(1, day): 0.01}, weights={(1, day): 1.0}, official={day: 0.01}
    )
    assert (residual.replicated, residual.bps, residual.missing) == (None, None, (2,))
    assert breaches([residual], 25) == [residual]
    (zero,) = replication_residuals(
        intervals,
        [day],
        returns={(1, day): 0.01, (2, day): 0.01},
        weights={(1, day): 0.0, (2, day): 0.0},
        official={day: 0.01},
    )
    assert zero.replicated is None


# --- the list of each day ---------------------------------------------------------------

MON, TUE, WED = D(2026, 6, 1), D(2026, 6, 2), D(2026, 6, 3)


def evening(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(19), IST)


def daily(*lists: tuple[dt.date, set[int]]) -> list[Interval]:
    history: list[Interval] = []
    for day, members in lists:
        history = follow("X", history, members, day, known_at=evening(day), source_doc_id=day.day)
    return history


def test_the_first_list_does_not_say_since_when() -> None:
    assert daily((MON, {2, 1})) == [
        Interval(
            "X", n, MON, None, entry_observed=False, announced_at=None, source="SEED",
            source_doc_id=1,
        )
        for n in (1, 2)
    ]  # fmt: skip


def test_who_comes_and_who_goes_is_dated_by_the_list() -> None:
    history = daily((MON, {1, 2}), (TUE, {2, 3}), (WED, {1, 2, 3}))
    assert [ids(history, day) for day in (MON, TUE, WED)] == [{1, 2}, {2, 3}, {1, 2, 3}]
    left = next(i for i in history if i.security_id == 1)
    assert (left.start, left.end, left.exit_announced_at) == (MON, TUE, evening(TUE))
    came = next(i for i in history if i.security_id == 3)
    assert (came.entry_observed, came.announced_at, came.source_doc_id) == (True, evening(TUE), 2)
    assert len(history) == 4  # number 1 has two stays


def test_the_list_of_a_day_can_be_taken_again() -> None:
    right = daily((MON, {1, 2}), (TUE, {1, 3}))
    # First 1 was missing from the list and 4 was on it.
    assert daily((MON, {1, 2}), (TUE, {2, 3, 4}), (TUE, {1, 3})) == right
    assert daily((MON, {1, 2}), (TUE, {1, 3}), (TUE, {1, 3})) == right
    assert daily((MON, {1, 5}), (MON, {1, 2})) == daily((MON, {1, 2}))


def test_what_a_press_release_said_about_the_day_stays() -> None:
    entered = Interval("X", 1, MON, None, entry_observed=True, announced_at=evening(MON))
    assert follow("X", [entered], {1}, MON, known_at=evening(MON)) == [entered]


# --- config -----------------------------------------------------------------------------


def test_real_config_file_loads() -> None:
    assert CONFIG.target_count["NIFTY50"] == 50
    assert CONFIG.default_announcement_time_ist == dt.time(17, 0)
    assert CONFIG.replication_tolerance_bps == 25


def test_bad_config_fails_with_the_field(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "indices.yaml").read_text()
    (tmp_path / "indices.yaml").write_text(text.replace("NIFTY50: 50", "NIFTY50: 0"))
    with pytest.raises(ConfigError, match=r"indices.yaml: target_count.NIFTY50"):
        load_indices(tmp_path)


def test_an_index_is_found_by_the_name_of_any_year() -> None:
    names = {"Nifty 50", "CNX Nifty", "S&P CNX Nifty", "NIFTY 50"}
    assert {CONFIG.code_of(name) for name in names} == {"NIFTY50"}
    assert CONFIG.code_of("CNX 500") == "NIFTY500"
    assert CONFIG.code_of("Nifty Bank") is None


def test_a_name_belongs_to_one_index(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "indices.yaml").read_text()
    (tmp_path / "indices.yaml").write_text(text.replace("[India VIX]", "[cnx nifty]"))
    with pytest.raises(ConfigError, match=r"names of two indices: .*CNX NIFTY"):
        load_indices(tmp_path)


def test_an_index_that_is_needed_has_a_name(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "indices.yaml").read_text()
    (tmp_path / "indices.yaml").write_text(text.replace("[NIFTY50, NIFTY500]", "[NIFTY5O]"))
    with pytest.raises(ConfigError, match=r"needed, but without a name: \['NIFTY5O'\]"):
        load_indices(tmp_path)
