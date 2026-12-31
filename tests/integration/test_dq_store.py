"""Data-quality results, the revision log and Q18 against Postgres (migration 0009).

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pytest

from bt.common.timeutil import UTC, FixedClock
from bt.data.master.identifiers import Attr
from bt.data.master.security_master import SecurityMaster
from bt.data.quality.ref_checks import q18_identifier_conflicts
from bt.data.quality.result import CheckResult, DqBlocked, Severity
from bt.data.quality.runner import check_eq_session
from bt.data.quality.store import ACCEPTED, DqStore, RevisionLog
from bt.data.store.publish import EQ_EOD, publish
from bt.data.store.release import PgReleaseCatalog, Release, ReleaseBuilder
from tests.integration.test_core_stack import _dsn
from tests.unit.quality.dq_fixtures import (
    CONFIG,
    DAY,
    PREV,
    D,
    clean_day,
    clean_previous,
    eq_row,
    eq_table,
)

pytestmark = [pytest.mark.integration, pytest.mark.shared]
NOW = dt.datetime(2024, 3, 6, 14, 0, tzinfo=UTC)
SHA = "c" * 40


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


def release_of(
    conn: psycopg.Connection[tuple[Any, ...]], lake: Path, parent: Release | None, table: pa.Table
) -> tuple[Release, list[Any]]:
    with ReleaseBuilder(
        lake, PgReleaseCatalog(conn), "daily", SHA, parent=parent, clock=FixedClock(NOW)
    ) as b:
        report = publish(b, EQ_EOD, table)
        return b.commit(), report.revisions


def test_results_of_a_run_are_stored_with_their_samples(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    bad_day = eq_table([*clean_day(), eq_row(DAY, 9, "61.00", deliv_qty=5000)])
    report = check_eq_session(
        bad_day,
        eq_table(clean_previous()),
        DAY,
        CONFIG,
        ca_security_ids=set(),
        row_count_history=[5] * 20,
    )
    assert report.failed_ids == ["Q07"]
    store = DqStore(conn)
    assert store.write(report, run_at=NOW) == 7
    stored = conn.execute(
        "SELECT check_id, dataset, business_date, severity, n_fail, n_checked, sample_json, "
        "release_id FROM ops.dq_result WHERE run_at = %s AND n_fail > 0",
        (NOW,),
    ).fetchall()
    assert stored == [
        (
            "Q07",
            "eq_eod",
            DAY,
            "BLOCK",
            1,
            3,
            [
                {
                    "exchange": "NSE",
                    "symbol": "S9",
                    "series": "EQ",
                    "volume": 1000,
                    "deliv_qty": 5000,
                    "deliv_pct": None,
                }
            ],
            None,
        )
    ]
    assert store.failures(DAY) == [("Q07", "eq_eod", "BLOCK", 1)]
    assert store.failures(DAY, severity=Severity.WARN) == []
    with pytest.raises(DqBlocked):
        report.gate()

    # a later clean run of the same rule replaces the verdict, and keeps the history
    later = NOW + dt.timedelta(minutes=5)
    release, _ = release_of(conn, tmp_path, None, eq_table(clean_day()))
    fixed = [CheckResult("Q07", "eq_eod", DAY, Severity.BLOCK, 0, 3)]
    store.write(fixed, run_at=later, release_id=release.release_id)
    assert store.failures(DAY) == []
    history = conn.execute(
        "SELECT n_fail, release_id FROM ops.dq_result WHERE check_id = 'Q07' "
        "AND business_date = %s AND run_at >= %s ORDER BY run_at",
        (DAY, NOW),
    ).fetchall()
    assert history == [(1, None), (0, release.release_id)]


def test_a_person_accepts_a_finding_and_nothing_else(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    release, _ = release_of(conn, tmp_path, None, eq_table(clean_day()))
    store, sample = DqStore(conn), ({"close": D("101.50")},)
    found = CheckResult("Q05", "eq_eod", DAY, Severity.BLOCK, 11, 40, sample, "seen by the rule")
    said = replace(found, severity=Severity.WARN, note=ACCEPTED + "checked with Kite")
    store.write([said], run_at=NOW)  # another check has kept it out of a release
    store.write([found], run_at=NOW, release_id=release.release_id)
    assert store.accepted(found) is None
    store.write([said], run_at=NOW, release_id=release.release_id)
    assert store.accepted(found) == "checked with Kite"
    for other in (
        replace(found, business_date=PREV),
        replace(found, business_date=DAY + dt.timedelta(days=1)),
        replace(found, check_id="Q06"),
        replace(found, dataset="fo_eod"),
        replace(found, n_fail=10),
        replace(found, n_fail=12),
        replace(found, n_checked=41),
        replace(found, sample=({"close": D("101.55")},)),
    ):
        assert store.accepted(other) is None
    again = replace(said, note=ACCEPTED + "checked with NSE")
    store.write([again], run_at=NOW, release_id=release.release_id)
    assert store.accepted(found) == "checked with NSE"


def test_decimals_and_dates_in_a_sample_are_stored_as_text(
    conn: psycopg.Connection[tuple[Any, ...]],
) -> None:
    sample = ({"close": D("101.50"), "last_date": PREV, "ratio": 0.5, "ids": [1, 2]},)
    result = CheckResult("Q05", "eq_eod", DAY, Severity.WARN, 1, 4, sample, "note")
    DqStore(conn).write([result], run_at=NOW)
    stored = conn.execute(
        "SELECT sample_json, note FROM ops.dq_result WHERE run_at = %s AND check_id = 'Q05'",
        (NOW,),
    ).fetchone()
    assert stored == (
        [{"close": "101.5", "last_date": "2024-03-05", "ratio": 0.5, "ids": [1, 2]}],
        "note",
    )


def test_the_database_refuses_a_bad_result_row(
    conn: psycopg.Connection[tuple[Any, ...]],
) -> None:
    insert = (
        "INSERT INTO ops.dq_result (run_at, check_id, dataset, severity, n_fail, n_checked) "
        "VALUES (now(), %s, 'eq_eod', %s, %s, 0)"
    )
    for check_id, severity, n_fail in (("Q01", "FATAL", 0), ("", "WARN", 0), ("Q01", "WARN", -1)):
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(insert, (check_id, severity, n_fail))


def test_a_revised_row_is_logged_with_the_release_that_carries_it(
    conn: psycopg.Connection[tuple[Any, ...]], tmp_path: Path
) -> None:
    first, none = release_of(conn, tmp_path, None, eq_table(clean_day()))
    assert none == []
    reissued = clean_day()
    reissued[2] = eq_row(DAY, 3, "50.75", "50.00")  # the source changed one close
    second, revisions = release_of(conn, tmp_path, first, eq_table(reissued))
    assert len(revisions) == 1
    log = RevisionLog(conn)
    written = log.write(
        EQ_EOD, revisions, release_id=second.release_id, logged_at=NOW, note="NSE re-issue"
    )
    assert written == 1
    assert log.for_release(second.release_id) == [
        (
            "eq_eod",
            {"trade_date": "2024-03-06", "exchange": "NSE", "symbol": "S3", "series": "EQ"},
            ["open", "high", "low", "close", "turnover_inr"],
        )
    ]
    assert log.for_release(first.release_id) == []
    with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
        log.write(EQ_EOD, revisions, release_id=-1, logged_at=NOW)


def test_q18_an_identifier_that_points_to_two_securities(
    conn: psycopg.Connection[tuple[Any, ...]],
) -> None:
    master = SecurityMaster(conn)
    start = dt.date(2011, 1, 3)
    one = master.create_security(asset_class="EQUITY", first_trade_date=start)
    two = master.create_security(asset_class="EQUITY", first_trade_date=start)
    master.set_attr(one, Attr.NSE_SYMBOL, "DQTESTCO", valid_from=start, published_at=NOW)
    clean = q18_identifier_conflicts(conn, DAY)
    assert (clean.failed, clean.judged, clean.severity) == (False, True, Severity.BLOCK)

    # the database refuses the conflicting row ...
    insert = (
        "INSERT INTO ref.security_attr (security_id, attr, value, valid_period, published_at) "
        "VALUES (%s, 'NSE_SYMBOL', 'DQTESTCO', daterange(%s, NULL), %s)"
    )
    with pytest.raises(psycopg.errors.ExclusionViolation), conn.transaction():
        conn.execute(insert, (two, dt.date(2020, 1, 1), NOW))
    # ... so the rule is exercised with the constraint taken away (rolled back afterwards)
    conn.execute("ALTER TABLE ref.security_attr DROP CONSTRAINT symbol_unique_in_time")
    conn.execute(insert, (two, dt.date(2020, 1, 1), NOW))
    result = q18_identifier_conflicts(conn, DAY)
    mine = [r for r in result.sample if r["value"] == "DQTESTCO"]
    assert result.blocks
    assert mine == [
        {
            "attr": "NSE_SYMBOL",
            "value": "DQTESTCO",
            "security_ids": [one, two],
            "valid_overlap": "[2020-01-01,)",
        }
    ]
