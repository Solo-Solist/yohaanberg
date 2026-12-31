"""Security master against Postgres (migration 0003): the P1-03 acceptance fixtures.

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from bt.common.timeutil import IST, UTC
from bt.data.master.identifiers import Attr, Method, Miss
from bt.data.master.security_master import (
    IdentifierConflictError,
    IssuerMismatchError,
    SecurityMaster,
    SecurityMasterError,
)
from tests.integration.test_core_stack import _dsn

pytestmark = [pytest.mark.integration, pytest.mark.shared]

LISTED = dt.datetime(2011, 1, 3, 3, 45, tzinfo=UTC)
# NSE circular 0036/2026 dated 2026-01-08: KOTAKBANK sub-division Rs 5 -> Re 1, new ISIN
# INE237A01036 from the ex-date 2026-01-14.
# https://nsearchives.nseindia.com/content/circulars/CML72216.pdf
KOTAK_OLD, KOTAK_NEW = "INE237A01028", "INE237A01036"
KOTAK_CIRCULAR = dt.datetime(2026, 1, 8, 18, 0, tzinfo=IST)
KOTAK_EX = dt.date(2026, 1, 14)
# Zomato Limited -> Eternal Limited, symbol ZOMATO -> ETERNAL from 2025-04-09.
# https://www.angelone.in/news/zomato-to-trade-as-eternal-stock-exchange-from-april-9-2025
RENAME_DATE = dt.date(2025, 4, 9)
RENAME_NOTICE = dt.datetime(2025, 4, 7, 18, 0, tzinfo=IST)


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def master(conn: psycopg.Connection[tuple[Any, ...]]) -> SecurityMaster:
    return SecurityMaster(conn)


def _kotak(master: SecurityMaster) -> int:
    issuer = master.create_issuer(isin_issuer_code="237A")
    sid = master.create_security(
        asset_class="EQUITY", issuer_id=issuer, first_trade_date=d("2011-01-03")
    )
    for attr, value in (
        (Attr.ISIN, KOTAK_OLD),
        (Attr.NSE_SYMBOL, "KOTAKBANK"),
        (Attr.NSE_SERIES, "EQ"),
        (Attr.FACE_VALUE, "5"),
    ):
        master.set_attr(sid, attr, value, valid_from=d("2011-01-03"), published_at=LISTED)
    return sid


def _zomato(master: SecurityMaster) -> int:
    sid = master.create_security(asset_class="EQUITY", first_trade_date=d("2021-07-23"))
    listed = dt.datetime(2021, 7, 23, 4, 30, tzinfo=UTC)
    for attr, value in (
        (Attr.ISIN, "INE758T01015"),
        (Attr.NSE_SYMBOL, "ZOMATO"),
        (Attr.NSE_SERIES, "EQ"),
        (Attr.NAME, "Zomato Limited"),
    ):
        master.set_attr(sid, attr, value, valid_from=d("2021-07-23"), published_at=listed)
    return sid


def test_kotak_isin_change_maps_to_one_security_id(master: SecurityMaster) -> None:
    sid = _kotak(master)

    plan = master.change_isin(sid, KOTAK_NEW, effective=KOTAK_EX, published_at=KOTAK_CIRCULAR)
    master.set_attr(sid, Attr.FACE_VALUE, "1", valid_from=KOTAK_EX, published_at=KOTAK_CIRCULAR)

    assert len(plan.close) == 1
    assert len(plan.insert) == 2
    before = master.resolve_nse(trade_date=d("2026-01-13"), isin=KOTAK_OLD, symbol="KOTAKBANK")
    after = master.resolve_nse(trade_date=KOTAK_EX, isin=KOTAK_NEW, symbol="KOTAKBANK")
    assert before.security_id == after.security_id == sid
    assert (before.method, after.method) == (Method.ISIN, Method.ISIN)
    assert after.symbol_agrees is True
    assert master.resolve_nse(trade_date=KOTAK_EX, isin=KOTAK_OLD).miss is Miss.ISIN_UNKNOWN
    assert master.resolve_nse(trade_date=d("2026-01-13"), isin=KOTAK_NEW).miss is (
        Miss.ISIN_UNKNOWN
    )
    assert [
        (r.value, r.period.start, r.period.end) for r in master.current_rows(sid, Attr.ISIN)
    ] == [
        (KOTAK_OLD, d("2011-01-03"), KOTAK_EX),
        (KOTAK_NEW, KOTAK_EX, None),
    ]
    assert master.value(sid, Attr.FACE_VALUE, on=d("2026-01-13")) == "5"
    assert master.value(sid, Attr.FACE_VALUE, on=KOTAK_EX) == "1"

    # Recording the same change again changes nothing (idempotent ingestion).
    again = master.change_isin(sid, KOTAK_NEW, effective=KOTAK_EX, published_at=KOTAK_CIRCULAR)
    assert again.is_noop


def test_point_in_time_reads(
    master: SecurityMaster, conn: psycopg.Connection[tuple[Any, ...]]
) -> None:
    sid = _kotak(master)
    row = conn.execute("SELECT clock_timestamp()").fetchone()
    assert row is not None
    before_change: dt.datetime = row[0]
    master.change_isin(sid, KOTAK_NEW, effective=KOTAK_EX, published_at=KOTAK_CIRCULAR)

    # System time: what the database believed before the change was recorded.
    assert master.value(sid, Attr.ISIN, on=d("2026-02-02"), system_ts=before_change) == KOTAK_OLD
    assert master.value(sid, Attr.ISIN, on=d("2026-02-02")) == KOTAK_NEW
    # Knowledge time: the new ISIN is not visible to a decision made before the circular.
    day_before = KOTAK_CIRCULAR - dt.timedelta(days=1)
    assert master.value(sid, Attr.ISIN, on=d("2026-02-02"), knowledge_ts=day_before) is None
    assert master.value(sid, Attr.ISIN, on=d("2026-01-13"), knowledge_ts=day_before) == KOTAK_OLD
    assert master.value(sid, Attr.ISIN, on=d("2026-02-02"), knowledge_ts=KOTAK_CIRCULAR) == (
        KOTAK_NEW
    )
    # History is closed, never deleted: old belief + truncated old + new.
    total = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE upper_inf(sys_period)) "
        "FROM ref.security_attr WHERE security_id = %s AND attr = 'ISIN'",
        (sid,),
    ).fetchone()
    assert total == (3, 2)
    index_then = master.identifier_index(system_ts=before_change)
    assert index_then.resolve_nse(trade_date=d("2026-02-02"), isin=KOTAK_OLD).security_id == sid


def test_rename_keeps_one_security_id(master: SecurityMaster) -> None:
    sid = _zomato(master)

    master.set_attr(
        sid, Attr.NSE_SYMBOL, "ETERNAL", valid_from=RENAME_DATE, published_at=RENAME_NOTICE
    )
    master.set_attr(
        sid, Attr.NAME, "Eternal Limited", valid_from=RENAME_DATE, published_at=RENAME_NOTICE
    )

    old = master.resolve_nse(trade_date=d("2025-04-08"), symbol="ZOMATO", series="EQ")
    new = master.resolve_nse(trade_date=RENAME_DATE, symbol="ETERNAL", series="EQ")
    assert old.security_id == new.security_id == sid
    assert old.method is Method.SYMBOL_SERIES
    assert master.resolve_nse(trade_date=RENAME_DATE, symbol="ZOMATO", series="EQ").miss is (
        Miss.SYMBOL_UNKNOWN
    )
    by_isin = master.resolve_nse(trade_date=RENAME_DATE, isin="INE758T01015", symbol="ETERNAL")
    assert (by_isin.security_id, by_isin.symbol_agrees) == (sid, True)
    assert master.value(sid, Attr.NAME, on=d("2025-04-08")) == "Zomato Limited"
    assert master.value(sid, Attr.NAME, on=RENAME_DATE) == "Eternal Limited"


def test_series_change_and_back_is_one_security(master: SecurityMaster) -> None:
    sid = _zomato(master)
    notice = dt.datetime(2024, 3, 1, 12, 0, tzinfo=UTC)
    master.set_attr(
        sid,
        Attr.NSE_SERIES,
        "BE",
        valid_from=d("2024-03-04"),
        valid_to=d("2024-06-03"),
        published_at=notice,
    )
    series = [
        (r.value, r.period.start, r.period.end) for r in master.current_rows(sid, Attr.NSE_SERIES)
    ]
    assert series == [
        ("EQ", d("2021-07-23"), d("2024-03-04")),
        ("BE", d("2024-03-04"), d("2024-06-03")),
        ("EQ", d("2024-06-03"), None),
    ]
    in_be = master.resolve_nse(trade_date=d("2024-04-01"), symbol="ZOMATO", series="BE")
    assert in_be.security_id == sid
    assert master.resolve_nse(trade_date=d("2024-04-01"), symbol="ZOMATO", series="EQ").miss is (
        Miss.SERIES_MISMATCH
    )


def test_an_identifier_cannot_point_to_two_securities_at_once(
    master: SecurityMaster, conn: psycopg.Connection[tuple[Any, ...]]
) -> None:
    kotak = _kotak(master)
    other = master.create_security(asset_class="EQUITY")
    when = dt.datetime(2020, 1, 1, tzinfo=UTC)

    for attr, value in ((Attr.ISIN, KOTAK_OLD), (Attr.NSE_SYMBOL, "KOTAKBANK")):
        with pytest.raises(IdentifierConflictError):
            master.set_attr(other, attr, value, valid_from=d("2020-01-01"), published_at=when)
    # The transaction is still usable and nothing was half-written.
    assert master.current_rows(other, Attr.ISIN) == []
    assert master.resolve_nse(trade_date=d("2020-06-01"), isin=KOTAK_OLD).security_id == kotak

    # A symbol can be reused once the first holder has given it up.
    master.end_attr(kotak, Attr.NSE_SYMBOL, valid_to=d("2030-01-01"))
    master.set_attr(
        other, Attr.NSE_SYMBOL, "KOTAKBANK", valid_from=d("2030-01-01"), published_at=when
    )
    master.set_attr(other, Attr.NSE_SERIES, "EQ", valid_from=d("2030-01-01"), published_at=when)
    assert (
        master.resolve_nse(trade_date=d("2029-12-31"), symbol="KOTAKBANK", series="EQ").security_id
        == kotak
    )
    assert (
        master.resolve_nse(trade_date=d("2030-01-01"), symbol="KOTAKBANK", series="EQ").security_id
        == other
    )
    # Non-identifier attributes may repeat across securities.
    master.set_attr(other, Attr.FACE_VALUE, "5", valid_from=d("2020-01-01"), published_at=when)

    # The database itself refuses two values at once, whatever the caller does.
    with pytest.raises(psycopg.errors.ExclusionViolation), conn.transaction():
        conn.execute(
            "INSERT INTO ref.security_attr (security_id, attr, value, valid_period, published_at) "
            "VALUES (%s, 'FACE_VALUE', '2', daterange('2021-01-01', NULL), now())",
            (other,),
        )


def test_rejected_facts(master: SecurityMaster) -> None:
    sid = _kotak(master)
    with pytest.raises(SecurityMasterError, match="valid ISIN"):
        master.set_attr(sid, Attr.ISIN, "INE237A01037", valid_from=KOTAK_EX, published_at=LISTED)
    with pytest.raises(IssuerMismatchError, match="237A -> 758T"):
        master.change_isin(sid, "INE758T01015", effective=KOTAK_EX, published_at=KOTAK_CIRCULAR)
    with pytest.raises(SecurityMasterError, match="asset_class"):
        master.create_security(asset_class="STOCK")
    with pytest.raises(SecurityMasterError, match="4 characters"):
        master.create_issuer(isin_issuer_code="237")
    assert master.current_rows(sid, Attr.ISIN)[0].value == KOTAK_OLD

    confirmed = master.change_isin(
        sid,
        "INE758T01015",
        effective=KOTAK_EX,
        published_at=KOTAK_CIRCULAR,
        allow_issuer_change=True,
    )
    assert not confirmed.is_noop
    issuer = master.create_issuer(isin_issuer_code="ZZ9Z", cin="L00000MH0000PLC000000")
    assert issuer in master.issuers_with_code("ZZ9Z")


def test_bse_only_security_resolves_by_isin_and_by_scrip_code(master: SecurityMaster) -> None:
    # P1-08: a name listed only on BSE has no NSE attributes at all (synthetic identifiers).
    listed = dt.datetime(2016, 4, 1, 4, 0, tzinfo=UTC)
    sid = master.create_security(asset_class="EQUITY", first_trade_date=d("2016-04-01"))
    for attr, value in (
        (Attr.ISIN, "INE0BSE01012"),
        (Attr.BSE_SCRIP, "539999"),
        (Attr.BSE_SYMBOL, "BSEONLY"),
    ):
        master.set_attr(sid, attr, value, valid_from=d("2016-04-01"), published_at=listed)
    kotak = _kotak(master)
    master.set_attr(
        kotak, Attr.BSE_SCRIP, "500247", valid_from=d("2011-01-03"), published_at=LISTED
    )

    by_isin = master.resolve_bse(
        trade_date=d("2024-07-08"), isin="INE0BSE01012", scrip_code="539999"
    )
    assert (by_isin.security_id, by_isin.method, by_isin.symbol_agrees) == (sid, Method.ISIN, True)
    by_scrip = master.resolve_bse(trade_date=d("2024-07-08"), scrip_code="539999")
    assert (by_scrip.security_id, by_scrip.method) == (sid, Method.BSE_SCRIP)
    assert master.resolve_bse(trade_date=d("2016-03-31"), scrip_code="539999").miss is (
        Miss.SCRIP_UNKNOWN
    )
    # The dual-listed name resolves to one security from either exchange's file.
    from_bse = master.resolve_bse(trade_date=d("2024-07-08"), scrip_code="500247")
    from_nse = master.resolve_nse(trade_date=d("2024-07-08"), symbol="KOTAKBANK", series="EQ")
    assert from_bse.security_id == from_nse.security_id == kotak
    # The BSE-only name is unknown to an NSE file.
    assert master.resolve_nse(trade_date=d("2024-07-08"), symbol="BSEONLY", series="EQ").miss is (
        Miss.SYMBOL_UNKNOWN
    )
    # A scrip code cannot point to two securities at once.
    with pytest.raises(IdentifierConflictError):
        master.set_attr(
            kotak, Attr.BSE_SCRIP, "539999", valid_from=d("2020-01-01"), published_at=listed
        )
