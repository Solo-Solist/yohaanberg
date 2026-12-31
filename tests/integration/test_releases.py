"""Releases recorded in Postgres (migration 0008): ops.release and ops.release_file.

Every test runs in one transaction that is rolled back, so the database is left as found.
The lake is a temporary directory.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import psycopg
import pytest

from bt.common.hashing import sha256_file
from bt.common.timeutil import UTC, FixedClock
from bt.data.adjust.read import events_as_of, events_for_release
from bt.data.corpactions.store import CorporateActionStore
from bt.data.corpactions.subject import CaType
from bt.data.master.security_master import SecurityMaster
from bt.data.store.publish import EQ_EOD, publish
from bt.data.store.release import (
    LakeReader,
    PgReleaseCatalog,
    Release,
    ReleaseBuilder,
    manifest_path,
    read_release,
)
from tests.integration.test_core_stack import _dsn
from tests.unit.adjust.adjust_fixtures import closes, eod, record

pytestmark = [pytest.mark.integration, pytest.mark.shared]
NOW = dt.datetime(2024, 3, 8, 13, 0, tzinfo=UTC)
SHA = "b" * 40


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


def build(
    conn: psycopg.Connection[tuple[Any, ...]],
    lake: Path,
    parent: Release | None,
    start: dt.date,
    prices: list[str],
) -> Release:
    with ReleaseBuilder(
        lake,
        PgReleaseCatalog(conn),
        "daily",
        SHA,
        parent=parent,
        notes="test",
        clock=FixedClock(NOW),
    ) as b:
        publish(b, EQ_EOD, eod(closes(7, start, prices)))
        return b.commit()


def test_a_release_and_its_files_are_recorded(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    first = build(conn, tmp_path, None, dt.date(2024, 3, 4), ["100.00", "101.00"])
    second = build(conn, tmp_path, first, dt.date(2024, 3, 6), ["102.00"])
    assert second.release_id > first.release_id
    assert second.parent_id == first.release_id

    rows = conn.execute(
        "SELECT release_id, created_at, kind, code_sha, parent_id, notes, manifest_sha256 "
        "FROM ops.release WHERE release_id IN (%s, %s) ORDER BY release_id",
        (first.release_id, second.release_id),
    ).fetchall()
    assert rows == [
        (first.release_id, NOW, "daily", SHA, None, "test", first.manifest_sha256),
        (second.release_id, NOW, "daily", SHA, first.release_id, "test", second.manifest_sha256),
    ]
    # the recorded hash is the hash of the manifest in the lake
    assert rows[1][6] == sha256_file(manifest_path(tmp_path, second.release_id))

    files = conn.execute(
        "SELECT dataset, path, sha256, row_count, min_date, max_date FROM ops.release_file "
        "WHERE release_id = %s ORDER BY path",
        (second.release_id,),
    ).fetchall()
    assert files == [
        (f.dataset, f.path, f.sha256, f.rows, f.min_date, f.max_date) for f in second.files
    ]
    assert len(files) == 2  # the parent's file by reference, and the new one
    assert [f[3] for f in files] == [2, 1]
    assert read_release(tmp_path, second.release_id) == second
    assert LakeReader(tmp_path).load("eq_eod", second.release_id).num_rows == 3


def test_ids_are_not_reused_after_an_abandoned_build(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    with ReleaseBuilder(tmp_path, PgReleaseCatalog(conn), "adhoc", SHA) as abandoned:
        publish(abandoned, EQ_EOD, eod(closes(7, dt.date(2024, 3, 4), ["100.00"])))
    done = build(conn, tmp_path, None, dt.date(2024, 3, 4), ["100.00"])
    assert done.release_id > abandoned.release_id
    recorded = conn.execute(
        "SELECT count(*) FROM ops.release WHERE release_id = %s", (abandoned.release_id,)
    ).fetchone()
    assert recorded == (0,)
    assert list(tmp_path.rglob(f"part-{abandoned.release_id}-*.parquet")) == []


def test_the_database_refuses_a_bad_release_row(
    conn: psycopg.Connection[tuple[Any, ...]],
) -> None:
    insert = (
        "INSERT INTO ops.release (created_at, kind, code_sha, manifest_sha256) "
        "VALUES (now(), %s, %s, %s)"
    )
    for kind, sha in (("hourly", SHA), ("daily", "")):
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(insert, (kind, sha, "0" * 64))
    with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
        conn.execute(
            "INSERT INTO ops.release_file (release_id, dataset, path, sha256, row_count) "
            "VALUES (-1, 'eq_eod', 'p', %s, 1)",
            ("0" * 64,),
        )


def test_a_release_reads_corporate_actions_as_held_at_its_cutoff(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    master = SecurityMaster(conn)
    sid = master.create_security(asset_class="EQUITY", first_trade_date=dt.date(2011, 1, 3))
    store = CorporateActionStore(conn)
    bonus = record(sid, CaType.BONUS, dt.date(2024, 3, 5), price_factor=D("0.5"), share_factor=D(2))
    first = store.insert(bonus)
    time.sleep(0.01)
    with ReleaseBuilder(tmp_path, PgReleaseCatalog(conn), "daily", SHA) as b:
        time.sleep(0.01)
        # a correction that arrives while the release is being built is not part of it
        store.revise(first.ca_id, replace(bonus, price_factor=D("0.25"), share_factor=D(4)))
        during = events_for_release(store, b)
        publish(b, EQ_EOD, eod(closes(sid, dt.date(2024, 3, 4), ["100.00", "50.00"])))
        release = b.commit()
    after = events_for_release(store, release)
    mine = [e for e in during if e.security_id == sid]
    assert [e.price_factor for e in mine] == [D("0.5")]
    assert [e for e in after if e.security_id == sid] == mine
    assert release.created_at == b.cutoff
    current = [e for e in events_as_of(store) if e.security_id == sid]
    assert [e.price_factor for e in current] == [D("0.25")]
