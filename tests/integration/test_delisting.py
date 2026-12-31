"""Delisting records against Postgres (migration 0006).

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from typing import Any

import psycopg
import pytest

from bt.common.timeutil import IST
from bt.data.adjust.delisting import Delisting, DelistingError, TerminalKind, terminal_events
from bt.data.adjust.delisting_store import DelistingStore
from bt.data.adjust.prices import PriceBook
from bt.data.master.security_master import SecurityMaster
from tests.integration.test_core_stack import _dsn
from tests.unit.adjust.adjust_fixtures import CONFIG, eod, row

pytestmark = [pytest.mark.integration, pytest.mark.shared]

D = Decimal
EFFECTIVE = dt.date(2020, 3, 20)
ANNOUNCED = dt.datetime(2020, 2, 20, 18, 0, tzinfo=IST)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def store(conn: psycopg.Connection[tuple[Any, ...]]) -> DelistingStore:
    return DelistingStore(conn)


@pytest.fixture
def ids(conn: psycopg.Connection[tuple[Any, ...]]) -> tuple[int, int]:
    master = SecurityMaster(conn)
    first = dt.date(2011, 1, 3)
    return (
        master.create_security(asset_class="EQUITY", first_trade_date=first),
        master.create_security(asset_class="EQUITY", first_trade_date=first),
    )


def _terminal_event(conn: psycopg.Connection[tuple[Any, ...]], security_id: int) -> str | None:
    row_ = conn.execute(
        "SELECT terminal_event FROM ref.security WHERE security_id = %s", (security_id,)
    ).fetchone()
    assert row_ is not None
    value: str | None = row_[0]
    return value


def test_record_correct_and_withdraw_keep_every_version(
    conn: psycopg.Connection[tuple[Any, ...]], store: DelistingStore, ids: tuple[int, int]
) -> None:
    target, acquirer = ids
    first = Delisting(
        security_id=target,
        kind=TerminalKind.MERGED,
        effective_date=EFFECTIVE,
        published_at=ANNOUNCED,
        entered_by="analyst",
        note="scheme of amalgamation",
    )
    v1 = store.record(first)
    assert (v1.version, v1.withdrawn) == (1, False)
    assert _terminal_event(conn, target) == "MERGED"
    between = conn.execute("SELECT clock_timestamp()").fetchone()
    assert between is not None
    time.sleep(0.01)

    # The swap ratio becomes known: a correction, not a second record.
    corrected = replace(
        first, acquirer_security_id=acquirer, swap_ratio=D("1.5"), cash_per_share=D(4)
    )
    v2 = store.record(corrected)
    assert v2.version == 2
    assert store.current() == [corrected]
    assert store.current(system_ts=between[0]) == [first]  # what the database held before
    live = store.get(target)
    assert live is not None
    assert (live.version, live.delisting) == (2, corrected)
    assert live.delisting.swap_ratio == D("1.5")

    v3 = store.withdraw(target, entered_by="lead", note="merger called off")
    assert (v3.version, v3.withdrawn) == (3, True)
    assert store.current() == []
    assert store.get(target) is None
    assert _terminal_event(conn, target) is None
    history = store.history(target)
    assert [(h.version, h.withdrawn) for h in history] == [(1, False), (2, False), (3, True)]
    assert history[2].delisting.note == "merger called off"
    assert history[0].recorded_at < history[1].recorded_at < history[2].recorded_at
    with pytest.raises(DelistingError, match="no delisting record to withdraw"):
        store.withdraw(target, entered_by="lead", note="again")

    # A new record after a withdrawal continues the same history.
    assert store.record(first).version == 4
    assert _terminal_event(conn, target) == "MERGED"


def test_stored_records_give_terminal_values(store: DelistingStore, ids: tuple[int, int]) -> None:
    target, acquirer = ids
    store.record(
        Delisting(
            security_id=target,
            kind=TerminalKind.MERGED,
            effective_date=EFFECTIVE,
            published_at=ANNOUNCED,
            entered_by="analyst",
            acquirer_security_id=acquirer,
            swap_ratio=D("1.5"),
        )
    )
    book = PriceBook.from_table(
        eod(
            [
                row(dt.date(2020, 3, 5), target, "100.00"),
                row(EFFECTIVE, acquirer, "70.00"),
                row(dt.date(2026, 12, 4), acquirer, "500.00"),
            ]
        ),
        series=CONFIG.price_series,
    )
    report = terminal_events(store.current(), book, CONFIG, data_end=dt.date(2026, 12, 4))
    assert list(report.events) == [target]
    event = report.events[target]
    assert event.delist_return == D("0.05")  # 1.5 x 70 / 100 - 1
    assert (event.carry_security_id, event.carry_ratio) == (acquirer, D("1.5"))


def test_the_database_refuses_what_the_record_type_refuses(
    conn: psycopg.Connection[tuple[Any, ...]], ids: tuple[int, int]
) -> None:
    target, acquirer = ids
    insert = (
        "INSERT INTO ref.delisting (security_id, version, terminal_event, effective_date, "
        "cash_per_share, acquirer_security_id, swap_ratio, published_at, entered_by) "
        "VALUES (%s, 1, %s, %s, %s, %s, %s, %s, 'sql')"
    )
    bad_rows = [
        (target, "MERGED", EFFECTIVE, None, acquirer, None, ANNOUNCED),  # acquirer without ratio
        (target, "MERGED", EFFECTIVE, None, target, D(1), ANNOUNCED),  # into itself
        (target, "VOL_DELIST", EFFECTIVE, None, acquirer, D(1), ANNOUNCED),  # ratio, no merger
        (target, "MATURED", EFFECTIVE, None, None, None, ANNOUNCED),  # no redemption value
        (target, "COMP_DELIST", EFFECTIVE, D(-1), None, None, ANNOUNCED),
        (target, "GONE", EFFECTIVE, None, None, None, ANNOUNCED),
    ]
    for values in bad_rows:
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(insert, values)
    with conn.transaction():
        conn.execute(insert, (target, "COMP_DELIST", EFFECTIVE, None, None, None, ANNOUNCED))
    # A second live version for the same security overlaps in system time.
    with pytest.raises(psycopg.errors.ExclusionViolation), conn.transaction():
        conn.execute(
            insert.replace("VALUES (%s, 1,", "VALUES (%s, 2,"),
            (target, "COMP_DELIST", EFFECTIVE, None, None, None, ANNOUNCED),
        )


def test_unknown_security_is_refused(store: DelistingStore) -> None:
    with pytest.raises(DelistingError, match="unknown security"):
        store.record(
            Delisting(
                security_id=-1,
                kind=TerminalKind.COMP_DELIST,
                effective_date=EFFECTIVE,
                published_at=ANNOUNCED,
                entered_by="analyst",
            )
        )
