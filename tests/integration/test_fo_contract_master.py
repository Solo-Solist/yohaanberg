"""F&O contract master against Postgres (migration 0004): P1-07 acceptance and AT-13.

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import psycopg
import pytest

from bt.common.calendars import Cycle, ExpiryCalendar, ExpirySource
from bt.data.master.fo_contract import FoContractError, FoContractMaster
from bt.data.parsers.fo_bhavcopy import FoEodRow, parse_fo_legacy, parse_fo_udiff
from tests.conftest import CALENDARS_DIR
from tests.integration.test_core_stack import _dsn
from tests.unit.data.fo_fixtures import (
    BEFORE_REVISION,
    FIRST_NEW_SESSION,
    INSTRUMENT_TYPES,
    MONTHLY_DEC,
    MONTHLY_FEB,
    MONTHLY_JAN,
    MONTHLY_NOV,
    QUARTERLY_MAR,
    REVISION_DAY,
    WEEKLY_NEW,
    WEEKLY_OLD,
    FoTruth,
    fo_legacy_csv,
    fo_udiff_csv,
    future,
    nifty_day,
    option,
)

pytestmark = [pytest.mark.integration, pytest.mark.shared]

AFTER_REVISION = dt.date(2024, 12, 27)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        # Other tests in this database may have left contracts behind in their own
        # transactions only; this one starts from what is committed and rolls back.
        yield connection
        connection.rollback()


@pytest.fixture
def master(conn: psycopg.Connection[tuple[Any, ...]]) -> FoContractMaster:
    return FoContractMaster(conn)


def rows_for(day: dt.date, truths: list[FoTruth], *, legacy: bool = False) -> list[FoEodRow]:
    if legacy:
        return list(parse_fo_legacy(fo_legacy_csv(day, truths).encode(), day).rows)
    result = parse_fo_udiff(
        fo_udiff_csv(day, truths).encode(),
        day,
        instrument_types=INSTRUMENT_TYPES,
        volume_unit="quantity",
    )
    return list(result.rows)


def _ingest_revision(master: FoContractMaster) -> dict[dt.date, dict[Any, int]]:
    ids: dict[dt.date, dict[Any, int]] = {}
    for day in (BEFORE_REVISION, FIRST_NEW_SESSION, REVISION_DAY, AFTER_REVISION):
        report = master.ingest_day("NSE", day, rows_for(day, nifty_day(day)))
        ids[day] = dict(report.contract_ids)
    return ids


def test_revision_lot_sizes_and_stable_contract_ids(master: FoContractMaster) -> None:
    ids = _ingest_revision(master)
    march = ("NIFTY", "FUTIDX", QUARTERLY_MAR, None, None)
    march_id = ids[BEFORE_REVISION][march]
    # One contract_id for the life of the contract, through its lot change.
    assert {ids[day][march] for day in ids} == {march_id}
    contract = master.get(march_id)
    assert contract.lots == ((BEFORE_REVISION, 25), (AFTER_REVISION, 75))
    assert (contract.first_trade_date, contract.last_trade_date) == (
        BEFORE_REVISION,
        AFTER_REVISION,
    )
    assert master.lot_size(march_id, REVISION_DAY) == 25
    assert master.lot_size(march_id, AFTER_REVISION) == 75
    assert master.lot_size(march_id, BEFORE_REVISION - dt.timedelta(days=1)) is None

    january = master.find("NSE", ("NIFTY", "OPTIDX", MONTHLY_JAN, Decimal("24000"), "CE"))
    february = master.find("NSE", ("NIFTY", "OPTIDX", MONTHLY_FEB, Decimal("24000"), "CE"))
    assert january is not None
    assert february is not None
    assert january.lots == ((BEFORE_REVISION, 25),)  # listed before the revision: 25 to expiry
    assert february.lots == ((FIRST_NEW_SESSION, 75),)  # introduced after: 75 from listing
    assert january.key[3] == Decimal("24000.0000")


def test_reingesting_a_session_is_a_no_op(master: FoContractMaster) -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    first = master.ingest_day("NSE", BEFORE_REVISION, rows)
    again = master.ingest_day("NSE", BEFORE_REVISION, rows)
    assert first.created == len(rows)
    assert (again.created, again.extended, again.lot_changes) == (0, 0, 0)
    assert again.unchanged == len(rows)
    assert again.contract_ids == first.contract_ids


def test_contract_ids_come_back_for_every_row(master: FoContractMaster) -> None:
    rows = rows_for(FIRST_NEW_SESSION, nifty_day(FIRST_NEW_SESSION))
    report = master.ingest_day("NSE", FIRST_NEW_SESSION, rows)
    assert set(report.contract_ids) == {row.key for row in rows}
    assert len(set(report.contract_ids.values())) == len(rows)
    for row in rows:
        stored = master.get(report.contract_ids[row.key])
        assert stored.key == row.key


def test_token_reused_after_expiry_gives_two_contract_ids(master: FoContractMaster) -> None:
    # AT-13
    july, october = dt.date(2024, 7, 25), dt.date(2024, 10, 31)
    first_day, later_day = dt.date(2024, 7, 24), dt.date(2024, 8, 1)
    old = rows_for(first_day, [future("NIFTY", july, 25, token=35001)])
    new = rows_for(later_day, [future("NIFTY", october, 25, token=35001)])
    assert old[0].exch_token == new[0].exch_token == 35001
    a = master.ingest_day("NSE", first_day, old).contract_ids[old[0].key]
    b = master.ingest_day("NSE", later_day, new).contract_ids[new[0].key]
    assert a != b
    assert master.get(a).last_trade_date == first_day


def test_same_contract_across_the_format_switch(master: FoContractMaster) -> None:
    expiry = dt.date(2024, 7, 25)
    truths = [
        future("NIFTY", expiry, 25, token=1),
        option("NIFTY", expiry, "24000", "PE", 25, token=2),
    ]
    friday, monday = dt.date(2024, 7, 5), dt.date(2024, 7, 8)
    legacy = master.ingest_day("NSE", friday, rows_for(friday, truths, legacy=True))
    udiff = master.ingest_day("NSE", monday, rows_for(monday, truths))
    assert udiff.created == 0
    assert udiff.contract_ids == legacy.contract_ids
    assert udiff.lot_changes == 2
    for contract_id in legacy.contract_ids.values():
        assert master.lot_size(contract_id, friday) is None  # legacy files carry no lot
        assert master.lot_size(contract_id, monday) == 25


def test_observed_expiries_drive_the_expiry_calendar(master: FoContractMaster) -> None:
    _ingest_revision(master)
    observed = master.observed_expiries("NSE", "NIFTY")
    assert observed is not None
    assert (observed.coverage_start, observed.coverage_end) == (BEFORE_REVISION, QUARTERLY_MAR)
    assert dict(observed.expiries) == {
        MONTHLY_NOV: Cycle.MONTHLY,
        WEEKLY_OLD: Cycle.WEEKLY,
        MONTHLY_DEC: Cycle.MONTHLY,
        WEEKLY_NEW: Cycle.WEEKLY,
        MONTHLY_JAN: Cycle.MONTHLY,
        MONTHLY_FEB: Cycle.MONTHLY,
        QUARTERLY_MAR: Cycle.MONTHLY,
    }
    calendar = ExpiryCalendar.from_seed(CALENDARS_DIR, {("NSE", "NIFTY"): observed})
    found = calendar.expiries("NSE", "NIFTY", BEFORE_REVISION, QUARTERLY_MAR)
    assert [e.expiry_date for e in found] == sorted(dict(observed.expiries))
    assert {e.source for e in found} == {ExpirySource.OBSERVED}
    assert master.observed_expiries("NSE", "NOSUCH") is None


def test_identity_is_enforced_by_the_database(
    master: FoContractMaster, conn: psycopg.Connection[tuple[Any, ...]]
) -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    master.ingest_day("NSE", BEFORE_REVISION, rows)
    insert = (
        "INSERT INTO ref.fo_contract (exchange, underlying_symbol, instrument_type, "
        "expiry_date, strike, option_type, first_trade_date, last_trade_date) "
        "VALUES ('NSE', 'NIFTY', %s, %s, %s, %s, %s, %s)"
    )
    day = BEFORE_REVISION
    # A second future for the same expiry: NULL strike and option type still collide.
    with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
        conn.execute(insert, ("FUTIDX", MONTHLY_NOV, None, None, day, day))
    # A future with a strike, and an option without one.
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute(insert, ("FUTIDX", MONTHLY_DEC, 24000, None, day, day))
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute(insert, ("OPTIDX", MONTHLY_DEC, None, "CE", day, day))


def test_unknown_contract_id_is_an_error(master: FoContractMaster) -> None:
    with pytest.raises(FoContractError, match="no contract"):
        master.get(-1)
