"""Index membership against Postgres (migration 0007): AT-07 through the stored history.

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import psycopg
import pytest

from bt.common.calendars import TradingCalendar
from bt.data.master.index_membership import (
    Change,
    Interval,
    MembershipError,
    count_breaks,
    rebuild,
)
from bt.data.master.index_membership_store import IndexMembershipStore
from bt.data.master.security_master import SecurityMaster
from tests.conftest import CONFIG_DIR
from tests.integration.test_core_stack import _dsn
from tests.unit.indices import index_fixtures as fx

pytestmark = [pytest.mark.integration, pytest.mark.shared]
D = dt.date


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def store(conn: psycopg.Connection[tuple[Any, ...]]) -> IndexMembershipStore:
    return IndexMembershipStore(conn)


@pytest.fixture
def real_ids(conn: psycopg.Connection[tuple[Any, ...]]) -> dict[int, int]:
    """Fixture security numbers mapped to securities that exist in this database."""
    master = SecurityMaster(conn)
    first = D(2011, 1, 3)
    wanted = (*fx.SEED, fx.HEROMOTOCO, fx.INDUSINDBK, fx.JIOFIN)
    return {
        number: master.create_security(asset_class="EQUITY", first_trade_date=first)
        for number in wanted
    }


def _nifty(real_ids: dict[int, int]) -> list[Interval]:
    changes = [
        replace(
            change,
            included=tuple(real_ids[i] for i in change.included),
            excluded=tuple(real_ids[i] for i in change.excluded),
            dummies=frozenset(real_ids[i] for i in change.dummies),
        )
        for change in fx.CHANGES
    ]
    seed = [real_ids[i] for i in fx.SEED]
    return rebuild(fx.NIFTY, fx.SEED_DATE, seed, changes, horizon=fx.HORIZON)


def test_at07_stored_history_has_fifty_members_and_the_dummy_window(
    store: IndexMembershipStore, real_ids: dict[int, int]
) -> None:
    intervals = _nifty(real_ids)
    assert store.replace(fx.NIFTY, intervals) == (0, len(intervals))
    stored = store.intervals(fx.NIFTY)
    assert sorted(stored, key=lambda i: (i.security_id, i.start)) == intervals

    calendar = TradingCalendar.from_seed(CONFIG_DIR / "calendars", "NSE")
    sessions = list(calendar.sessions_in_range(fx.HORIZON, D(2025, 10, 10)))
    assert count_breaks(stored, sessions, fx.CONFIG.target_count[fx.NIFTY]) == []

    assert len(store.members_on(fx.NIFTY, D(2023, 7, 19))) == 50
    window = store.members_on(fx.NIFTY, D(2023, 7, 20))
    assert len(window) == 51
    assert [m.security_id for m in window if m.is_dummy] == [real_ids[fx.JIOFIN]]
    assert len(store.members_on(fx.NIFTY, D(2023, 9, 6))) == 51
    assert len(store.members_on(fx.NIFTY, D(2023, 9, 7))) == 50

    entered = {m.security_id: m for m in store.members_on(fx.NIFTY, fx.SEPT_2025_EFFECTIVE)}
    for number in (fx.INDIGO, fx.MAXHEALTH):
        member = entered[real_ids[number]]
        assert member.start == fx.SEPT_2025_EFFECTIVE  # valid_period lower bound
        assert member.announced_at == fx.SEPT_2025_ANNOUNCED
    assert real_ids[fx.HEROMOTOCO] not in entered
    before = {m.security_id for m in store.members_on(fx.NIFTY, D(2025, 9, 29))}
    assert real_ids[fx.HEROMOTOCO] in before
    assert real_ids[fx.INDIGO] not in before
    assert store.members_on("NIFTYBANK", D(2025, 9, 29)) == []


def test_a_new_rebuild_replaces_only_what_changed_and_keeps_the_old_view(
    conn: psycopg.Connection[tuple[Any, ...]],
    store: IndexMembershipStore,
    real_ids: dict[int, int],
) -> None:
    intervals = _nifty(real_ids)
    store.replace(fx.NIFTY, intervals)
    assert store.replace(fx.NIFTY, intervals) == (0, 0)  # the same history again
    stamp = conn.execute("SELECT clock_timestamp()").fetchone()
    assert stamp is not None
    time.sleep(0.01)

    # A later press release takes one member out.
    leaving = real_ids[fx.SEED[0]]
    out_on = D(2025, 12, 1)
    later = Change(fx.NIFTY, out_on, None, excluded=(leaving,), included=(real_ids[fx.HEROMOTOCO],))
    seed = [real_ids[i] for i in fx.SEED]
    base = [
        replace(
            c,
            included=tuple(real_ids[i] for i in c.included),
            excluded=tuple(real_ids[i] for i in c.excluded),
            dummies=frozenset(real_ids[i] for i in c.dummies),
        )
        for c in fx.CHANGES
    ]
    updated = rebuild(fx.NIFTY, fx.SEED_DATE, seed, [*base, later], horizon=fx.HORIZON)
    assert store.replace(fx.NIFTY, updated) == (1, 2)  # one stay closed; it and a new stay written

    assert leaving not in {m.security_id for m in store.members_on(fx.NIFTY, out_on)}
    assert len(store.members_on(fx.NIFTY, out_on)) == 50
    # As the database stood before the second rebuild, the member had no end date.
    old = {m.security_id: m for m in store.intervals(fx.NIFTY, system_ts=stamp[0])}
    assert old[leaving].end is None
    assert len(store.members_on(fx.NIFTY, out_on, system_ts=stamp[0])) == 50
    returned = [i for i in store.intervals(fx.NIFTY) if i.security_id == real_ids[fx.HEROMOTOCO]]
    assert [(i.start, i.end) for i in returned] == [
        (fx.HORIZON, fx.SEPT_2025_EFFECTIVE),
        (out_on, None),
    ]


def test_store_refuses_overlapping_stays_and_foreign_intervals(
    store: IndexMembershipStore, real_ids: dict[int, int]
) -> None:
    sid = real_ids[fx.SEED[0]]
    first = Interval("X", sid, D(2024, 1, 1), D(2024, 6, 3), True, None)
    overlapping = Interval("X", sid, D(2024, 5, 1), None, True, None)
    with pytest.raises(MembershipError, match="overlap"):
        store.replace("X", [first, overlapping])
    with pytest.raises(MembershipError, match="given to Y"):
        store.replace("Y", [first])
    with pytest.raises(MembershipError, match="given twice"):
        store.replace("X", [first, first])
    assert store.replace("X", [first]) == (0, 1)
    assert store.replace("X", []) == (1, 0)
    assert store.intervals("X") == []
