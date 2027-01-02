"""The security master filled from the files of each session (migration 0017, P4-03), in a
database of its own: the first session matters."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from decimal import Decimal as D

import psycopg
import pytest

from bt.common.timeutil import IST
from bt.data.master.attach import attach_security_ids
from bt.data.master.identifiers import Attr
from bt.data.master.listings import Change, asset_class, by_security, keep, register
from bt.data.master.security_master import SecurityMaster, SecurityMasterError
from bt.data.parsers.cm_bhavcopy import ParseResult, parse_cm_legacy, parse_cm_udiff
from bt.live.chain import Connection
from tests.integration.test_signal_log import new_database
from tests.unit.data.bhavcopy_fixtures import Truth, legacy_csv, make_isin, udiff_csv

pytestmark = pytest.mark.integration
SERIES = ("EQ", "BE", "BZ", "SM", "ST", "SZ")
MON, TUE, WED = dt.date(2026, 6, 1), dt.date(2026, 6, 2), dt.date(2026, 6, 3)
KOTAK, KOTAK_NEW = "INE237A01028", "INE237A01036"
INFY, ZOMATO, PEER = "INE009A01021", "INE758T01015", make_isin("INE111B0101")
BOND, BOND2 = make_isin("INE237A07AB"), make_isin("INE237A07AC")
RIGHTS, LOAN = make_isin("INE237A2001"), make_isin("IN002024001")
FUND, TRUST = make_isin("INF204KB14I"), make_isin("INE04102501")


def share(symbol: str, isin: str, series: str = "EQ", turnover: int = 1000) -> Truth:
    price = D(100)
    return Truth(symbol, series, isin, price, price, price, price, price, price, 10, D(turnover), 1)


FIRST = (share("KOTAKBANK", KOTAK), share("INFY", INFY), share("ZOMATO", ZOMATO))


def session(day: dt.date, *rows: Truth) -> ParseResult:
    result = parse_cm_udiff(udiff_csv(day, list(rows)).encode(), day)
    assert len(result.rows) == len(rows)
    return result


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def master(conn: Connection) -> SecurityMaster:
    return SecurityMaster(conn)


def take(master: SecurityMaster, day: dt.date, *rows: Truth) -> list[Change]:
    evening = dt.datetime.combine(day, dt.time(18), IST)
    return register(master, session(day, *rows), series_order=SERIES, published_at=evening)


def ids(master: SecurityMaster, day: dt.date) -> dict[str, int]:
    return {
        row.value: row.security_id
        for row in master.rows_as_of([Attr.NSE_SYMBOL])
        if row.period.contains(day)
    }


def said(changes: list[Change]) -> list[tuple[str, str | None, str | None]]:
    return [(change.kind, change.before, change.after) for change in changes]


@pytest.mark.parametrize(
    ("isin", "series", "expected"),
    [
        (INFY, "EQ", "EQUITY"),
        (INFY, "BL", "EQUITY"),
        ("INE237A20018", "BE", "OTHER"),  # rights entitlement
        ("IN9155A01020", "EQ", "OTHER"),  # shares with fewer votes
        ("IN9002A01019", "E1", "OTHER"),  # partly paid
        ("INE237A13011", "W1", "OTHER"),
        ("INE237A04015", "P2", "PREF"),
        ("INE237A07AB1", "N3", "DEBT"),
        ("IN0020240019", "GS", "DEBT"),
        ("INF204KB14I2", "EQ", "ETF"),
        ("INF204KB14I2", "MF", "MF"),
        ("INE041025011", "RR", "REIT"),
        ("INE219X23014", "IV", "INVIT"),
    ],
)
def test_what_kind_of_security_it_is(isin: str, series: str, expected: str) -> None:
    assert asset_class(isin, series) == expected


def test_the_first_session_makes_the_list(master: SecurityMaster, conn: Connection) -> None:
    rows = (
        *FIRST,
        share("KOTAKBANK", BOND, "N1"),
        share("KOTAK-RE", RIGHTS, "BE"),
        share("NIFTYBEES", FUND),
        share("718GS2033", LOAN, "GS"),
        share("EMBASSY", TRUST, "BL", turnover=10**9),
        share("EMBASSY", TRUST, "RR"),
    )
    changes = take(master, MON, *rows)
    assert {(c.kind, c.asset_class, c.after) for c in changes} == {
        ("NEW", "EQUITY", "KOTAKBANK EQ"),
        ("NEW", "EQUITY", "INFY EQ"),
        ("NEW", "EQUITY", "ZOMATO EQ"),
        ("NEW", "DEBT", "KOTAKBANK N1"),
        ("NEW", "OTHER", "KOTAK-RE BE"),
        ("NEW", "ETF", "NIFTYBEES EQ"),
        ("NEW", "DEBT", "718GS2033 GS"),
        ("NEW", "REIT", "EMBASSY RR"),
    }
    report = attach_security_ids(session(MON, *rows), master.identifier_index())
    assert (len(report.attached), report.unattached, report.symbol_disagreements) == (9, (), ())
    # The bond and the rights of a company are securities of their own with its issuer.
    found = {a.row.symbol + a.row.series: a.security_id for a in report.attached}
    assert len(set(found.values())) == 8
    issuers = dict(conn.execute("SELECT security_id, issuer_id FROM ref.security").fetchall())
    kotak = {issuers[found[name]] for name in ("KOTAKBANKEQ", "KOTAKBANKN1", "KOTAK-REBE")}
    assert len(kotak) == 1
    assert issuers[found["718GS2033GS"]] is None
    assert len(set(issuers.values())) == 6
    assert ids(master, MON) == {
        "KOTAKBANK": found["KOTAKBANKEQ"],
        "INFY": found["INFYEQ"],
        "ZOMATO": found["ZOMATOEQ"],
        "NIFTYBEES": found["NIFTYBEESEQ"],
        "EMBASSY": found["EMBASSYRR"],
    }
    # When they first traded is not known, only that they did today.
    days = conn.execute("SELECT DISTINCT first_trade_date, last_trade_date FROM ref.security")
    assert days.fetchall() == [(None, MON)]
    assert take(master, MON, *rows) == []


def test_a_new_name_and_one_that_does_not_trade(master: SecurityMaster, conn: Connection) -> None:
    take(master, MON, *FIRST)
    changes = take(master, TUE, *FIRST[:2], share("PEER", PEER, "BE"))
    assert said(changes) == [("NEW", None, "PEER BE")]
    known = ids(master, TUE)
    assert known.keys() == {"KOTAKBANK", "INFY", "ZOMATO", "PEER"}
    days = {
        row[0]: row[1:]
        for row in conn.execute(
            "SELECT security_id, first_trade_date, last_trade_date FROM ref.security"
        )
    }
    assert days[known["PEER"]] == (TUE, TUE)
    assert days[known["ZOMATO"]] == (None, MON)
    assert master.value(known["PEER"], Attr.NSE_SERIES, on=TUE) == "BE"
    assert "PEER" not in ids(master, MON)


def test_a_split_gives_a_new_isin_to_the_same_share(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    before = ids(master, MON)["KOTAKBANK"]
    changes = take(master, TUE, share("KOTAKBANK", KOTAK_NEW), *FIRST[1:])
    assert changes == [Change("ISIN", before, "EQUITY", KOTAK, KOTAK_NEW)]
    assert ids(master, TUE)["KOTAKBANK"] == before
    assert master.value(before, Attr.ISIN, on=MON) == KOTAK
    assert take(master, WED, share("KOTAKBANK", KOTAK_NEW), *FIRST[1:]) == []


def test_a_split_on_the_day_of_a_new_name(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    before = ids(master, MON)["KOTAKBANK"]
    changes = take(master, TUE, share("KOTAK", KOTAK_NEW), *FIRST[1:])
    assert said(changes) == [("ISIN", KOTAK, KOTAK_NEW), ("SYMBOL", "KOTAKBANK", "KOTAK")]
    assert ids(master, TUE)["KOTAK"] == before


def test_when_a_new_isin_is_a_new_share(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    old = ids(master, MON)["KOTAKBANK"]
    # The old number is still there.
    both = take(master, TUE, *FIRST, share("KOTAKNEW", KOTAK_NEW))
    assert said(both) == [("NEW", None, "KOTAKNEW EQ")]
    # Another company under the same name.
    other = take(master, WED, share("KOTAKBANK", PEER), *FIRST[1:])
    assert said(other) == [("NEW", None, "KOTAKBANK EQ"), ("SYMBOL_LOST", "KOTAKBANK", None)]
    assert ids(master, WED)["KOTAKBANK"] != old
    assert master.value(old, Attr.NSE_SYMBOL, on=TUE) == "KOTAKBANK"
    assert master.value(old, Attr.NSE_SYMBOL, on=WED) is None


def test_a_number_given_up_earlier_is_not_the_one_that_is_gone(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    take(master, TUE, share("KOTAKBANK", KOTAK_NEW), *FIRST[1:])
    third = make_isin("INE237A0104")
    changes = take(master, WED, share("KOTAKBANK", KOTAK_NEW), share("KOTAK2", third))
    assert said(changes) == [("NEW", None, "KOTAK2 EQ")]


def test_each_bond_is_a_security_and_leaves_the_name_to_the_share(master: SecurityMaster) -> None:
    take(master, MON, *FIRST, share("KOTAKBANK", BOND, "N1"))
    before = ids(master, MON)
    changes = take(master, TUE, share("KOTAKBANK", BOND2, "N2"))
    assert said(changes) == [("NEW", None, "KOTAKBANK N2")]
    assert ids(master, TUE) == before


def test_two_shares_under_one_name(master: SecurityMaster) -> None:
    rows = (share("KOTAKBANK", PEER, "BE", turnover=10**9), share("KOTAKBANK", KOTAK))
    take(master, MON, *rows)
    index = master.identifier_index()
    assert index.lookup(Attr.NSE_SYMBOL, "KOTAKBANK", MON) == index.lookup(Attr.ISIN, KOTAK, MON)
    assert not attach_security_ids(session(MON, *rows), index).unattached


@pytest.mark.parametrize(("days", "same"), [(10, True), (11, False)])
def test_after_a_long_break_a_new_isin_is_a_new_share(
    master: SecurityMaster, days: int, same: bool
) -> None:
    take(master, MON, *FIRST)
    old = ids(master, MON)["KOTAKBANK"]
    day = MON + dt.timedelta(days=days)
    changes = take(master, day, share("KOTAKBANK", KOTAK_NEW), *FIRST[1:])
    assert (ids(master, day)["KOTAKBANK"] == old) is same
    assert changes[0].kind == ("ISIN" if same else "NEW")


def test_names_that_pass_on_in_one_day(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    before = ids(master, MON)
    changes = take(
        master, TUE, share("INFY", KOTAK), share("ZOMATO", INFY), share("ETERNAL", ZOMATO)
    )
    assert set(said(changes)) == {
        ("SYMBOL", "KOTAKBANK", "INFY"),
        ("SYMBOL", "INFY", "ZOMATO"),
        ("SYMBOL", "ZOMATO", "ETERNAL"),
    }
    assert ids(master, TUE) == {
        "INFY": before["KOTAKBANK"],
        "ZOMATO": before["INFY"],
        "ETERNAL": before["ZOMATO"],
    }
    assert ids(master, MON) == before


def test_a_name_that_a_share_without_trades_still_had(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    before = ids(master, MON)
    changes = take(master, TUE, share("ZOMATO", INFY))
    assert set(changes) == {
        Change("SYMBOL_LOST", before["ZOMATO"], "EQUITY", "ZOMATO", None),
        Change("SYMBOL", before["INFY"], "EQUITY", "INFY", "ZOMATO"),
    }
    # It gets its new name with its next trade.
    assert said(take(master, WED, share("ETERNAL", ZOMATO))) == []
    assert ids(master, WED)["ETERNAL"] == before["ZOMATO"]


def test_the_series_is_the_one_of_ordinary_trades(master: SecurityMaster) -> None:
    take(master, MON, *FIRST, share("EMBASSY", TRUST, "RR"), share("PEER", PEER, "BL"))
    known = ids(master, MON)
    day = (
        share("INFY", INFY, "BL", turnover=10**9),
        share("INFY", INFY, "BE"),
        share("KOTAKBANK", KOTAK, "BL"),
        share("EMBASSY", TRUST, "BL", turnover=10**9),
        share("PEER", PEER, "EQ"),
        share("ZOMATO", ZOMATO, "BZ"),
        share("ZOMATO", ZOMATO, "EQ", turnover=1),
    )
    assert said(take(master, TUE, *day)) == [("SERIES", "EQ", "BE")]
    series = {name: master.value(sid, Attr.NSE_SERIES, on=TUE) for name, sid in known.items()}
    assert series == {
        "INFY": "BE",
        "KOTAKBANK": "EQ",
        "EMBASSY": "RR",
        "ZOMATO": "EQ",
        "PEER": "EQ",
    }


def test_a_row_without_isin_creates_nothing(master: SecurityMaster) -> None:
    day = dt.date(2015, 6, 30)
    take(master, day - dt.timedelta(days=1), *FIRST)
    text = legacy_csv(day, [*FIRST, share("NOBODY", PEER)]).replace(PEER, "").replace(KOTAK, "")
    result = parse_cm_legacy(text.encode(), day)
    evening = dt.datetime.combine(day, dt.time(18), IST)
    assert register(master, result, series_order=SERIES, published_at=evening) == []
    report = attach_security_ids(result, master.identifier_index())
    assert {a.row.symbol for a in report.attached} == {"KOTAKBANK", "INFY", "ZOMATO"}
    assert report.misses == {"SYMBOL_UNKNOWN": 1}


# ---------------------------------------------------------------------- files without ISINs


def bare(master: SecurityMaster, day: dt.date, *rows: Truth) -> tuple[list[Change], dict[str, int]]:
    """A session of 2011 without the column. What changed, and whose each row is."""
    result = parse_cm_legacy(legacy_csv(day, list(rows), isin=False, trades=False).encode(), day)
    evening = dt.datetime.combine(day, dt.time(18), IST)
    changes = register(master, result, series_order=SERIES, published_at=evening)
    report = attach_security_ids(result, master.identifier_index())
    return changes, {" ".join(a.row.key): a.security_id for a in report.attached}


def full(master: SecurityMaster, day: dt.date, *rows: Truth) -> tuple[list[Change], dict[str, int]]:
    """The first one with it, or one after that."""
    result = parse_cm_legacy(legacy_csv(day, list(rows)).encode(), day)
    evening = dt.datetime.combine(day, dt.time(18), IST)
    changes = register(master, result, series_order=SERIES, published_at=evening)
    report = attach_security_ids(result, master.identifier_index())
    assert report.unattached == ()
    return changes, {" ".join(a.row.key): a.security_id for a in report.attached}


def test_without_isins_a_share_is_its_symbol_until_a_file_has_them(
    master: SecurityMaster, conn: Connection
) -> None:
    friday, monday, tuesday = dt.date(2011, 6, 3), dt.date(2011, 6, 6), dt.date(2011, 6, 7)
    fund, trust = share("NIFTYBEES", FUND), share("EMBASSY", TRUST, "RR")
    bonds = share("KOTAKBANK", BOND, "N1"), share("718GS2033", LOAN, "GS")
    block = share("INFY", INFY, "BL", turnover=10**9)
    changes, first = bare(master, friday, *FIRST, fund, trust, *bonds, block)
    assert {(c.kind, c.asset_class, c.before, c.after) for c in changes} == {
        ("NEW", "EQUITY", None, "KOTAKBANK EQ"),
        ("NEW", "EQUITY", None, "INFY EQ"),
        ("NEW", "EQUITY", None, "ZOMATO EQ"),
        ("NEW", "EQUITY", None, "NIFTYBEES EQ"),  # so far nobody can know better
        ("NEW", "REIT", None, "EMBASSY RR"),
    }
    assert set(first) == {"KOTAKBANK EQ", "INFY EQ", "ZOMATO EQ", "NIFTYBEES EQ", "EMBASSY RR"}
    assert len(set(first.values())) == 5
    assert dict(conn.execute("SELECT security_id, first_trade_date FROM ref.security")) == (
        dict.fromkeys(first.values())  # the history begins with them, not they with it
    )
    # One in another series, and a new one.
    moved = share("ZOMATO", ZOMATO, "BE")
    changes, second = bare(master, monday, *FIRST[:2], moved, fund, trust, share("PEER", PEER))
    assert said(changes) == [("NEW", None, "PEER EQ"), ("SERIES", "EQ", "BE")]
    assert second["ZOMATO BE"] == first["ZOMATO EQ"]
    assert second["KOTAKBANK EQ"] == first["KOTAKBANK EQ"]
    # With the ISINs each stays what it is, only the bonds are new.
    rows = (*FIRST[:2], moved, fund, trust, share("PEER", PEER), *bonds, block)
    changes, third = full(master, tuesday, *rows)
    assert said(changes) == [("NEW", None, "718GS2033 GS"), ("NEW", None, "KOTAKBANK N1")]
    assert {name: third[name] for name in second} == second
    assert third["INFY BL"] == second["INFY EQ"]
    held = {row.value: (row.security_id, row.period) for row in master.rows_as_of([Attr.ISIN])}
    assert {isin: of for isin, (of, _) in held.items()} == {
        KOTAK: third["KOTAKBANK EQ"], INFY: third["INFY EQ"], ZOMATO: third["ZOMATO BE"],
        PEER: third["PEER EQ"], FUND: third["NIFTYBEES EQ"], TRUST: third["EMBASSY RR"],
        BOND: third["KOTAKBANK N1"], LOAN: third["718GS2033 GS"],
    }  # fmt: skip
    assert all((period.start, period.end) == (tuesday, None) for _, period in held.values())
    # That one of them is a fund is known now, and who issued them.
    kinds = {of: kind for of, (kind, _) in master.securities().items()}
    assert kinds[third["NIFTYBEES EQ"]] == "ETF"
    assert kinds[third["EMBASSY RR"]] == "REIT"
    assert kinds[third["KOTAKBANK EQ"]] == kinds[third["PEER EQ"]] == "EQUITY"
    issuers = dict(conn.execute("SELECT security_id, issuer_id FROM ref.security").fetchall())
    assert issuers[third["KOTAKBANK EQ"]] == issuers[third["KOTAKBANK N1"]] is not None
    assert issuers[third["718GS2033 GS"]] is None
    # From then on it is as if they had always been there.
    split = share("KOTAKBANK", KOTAK_NEW)
    changes, last = full(master, dt.date(2011, 6, 8), split, *FIRST[1:2], moved)
    assert said(changes) == [("ISIN", KOTAK, KOTAK_NEW)]
    assert last["KOTAKBANK EQ"] == first["KOTAKBANK EQ"]


def test_a_symbol_without_isin_is_another_share_after_a_long_break(master: SecurityMaster) -> None:
    day = dt.date(2011, 6, 3)
    _, first = bare(master, day, *FIRST)
    bare(master, day + dt.timedelta(days=3), *FIRST[:2])
    # Ten days after its last trade it is the same one still, eleven days after it is not.
    _, later = full(master, day + dt.timedelta(days=13), *FIRST[:1])
    assert later["KOTAKBANK EQ"] == first["KOTAKBANK EQ"]
    changes, last = full(master, day + dt.timedelta(days=14), *FIRST[:2])
    assert said(changes) == [("NEW", None, "INFY EQ"), ("SYMBOL_LOST", "INFY", None)]
    assert last["INFY EQ"] not in first.values()


def test_a_share_that_had_an_isin_keeps_it_through_a_file_without_them(
    master: SecurityMaster,
) -> None:
    day = dt.date(2011, 6, 3)
    _, first = full(master, day, *FIRST)
    changes, second = bare(master, day + dt.timedelta(days=3), *FIRST)
    assert (changes, second) == ([], first)
    # Another ISIN for the same symbol is another share: this one has its own.
    other = share("INFY", PEER)
    changes, third = full(master, day + dt.timedelta(days=4), FIRST[0], other)
    assert said(changes) == [("NEW", None, "INFY EQ"), ("SYMBOL_LOST", "INFY", None)]
    assert third["INFY EQ"] not in first.values()


def test_a_number_that_is_not_an_isin_creates_nothing(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    wrong = PEER[:-1] + str((int(PEER[-1]) + 1) % 10)
    rows = [*FIRST[1:], share("KOTAKBANK", wrong), share("NOBODY", wrong)]
    assert take(master, TUE, *rows) == []
    report = attach_security_ids(session(TUE, *rows), master.identifier_index())
    assert {a.row.symbol for a in report.attached} == {"INFY", "ZOMATO"}
    assert report.misses == {"ISIN_UNKNOWN": 2}


def test_sessions_are_taken_in_order(master: SecurityMaster) -> None:
    take(master, TUE, *FIRST)
    with pytest.raises(SecurityMasterError, match="2026-06-01 comes after 2026-06-02"):
        take(master, MON, *FIRST)


def test_a_daily_list_becomes_dated_facts(master: SecurityMaster) -> None:
    take(master, MON, *FIRST)
    known = ids(master, MON)
    kotak, infy, zomato = known["KOTAKBANK"], known["INFY"], known["ZOMATO"]

    def day(date: dt.date, wanted: dict[int, str], complete: bool = True) -> int:
        when = dt.datetime.combine(date, dt.time(18), IST)
        return keep(master, Attr.PRICE_BAND, wanted, date, published_at=when, complete=complete)

    assert day(MON, {kotak: "0.2", infy: "NONE"}) == 2
    assert day(MON, {kotak: "0.2", infy: "NONE"}) == 0
    assert day(TUE, {kotak: "0.05", zomato: "0.1"}) == 3
    bands = {
        date: {sid: master.value(sid, Attr.PRICE_BAND, on=date) for sid in known.values()}
        for date in (MON, TUE, WED)
    }
    assert bands[MON] == {kotak: "0.2", infy: "NONE", zomato: None}
    assert bands[TUE] == bands[WED] == {kotak: "0.05", infy: None, zomato: "0.1"}
    # A list that is not complete ends nothing. A value can come back.
    assert day(WED, {infy: "NONE"}, complete=False) == 1
    assert master.value(kotak, Attr.PRICE_BAND, on=WED) == "0.05"
    assert master.value(infy, Attr.PRICE_BAND, on=WED) == "NONE"
    with pytest.raises(SecurityMasterError, match="PRICE_BAND: 2026-06-01 comes after 2026-06-03"):
        day(MON, {kotak: "0.2"})


def test_the_row_of_a_share_in_a_list(master: SecurityMaster) -> None:
    first = (*FIRST, share("KOTAKBANK", BOND, "N1"), share("PEER", PEER, "BE"))
    take(master, MON, *first, share("EMBASSY", TRUST, "RR"))
    known = ids(master, MON)
    rows = session(
        MON,
        share("KOTAKBANK", BOND, "N1"),
        share("KOTAKBANK", KOTAK, "BE"),
        share("KOTAKBANK", KOTAK, "EQ"),
        share("INFY", INFY, "BZ"),
        share("INFY", INFY, "BE"),
        share("PEER", PEER, "EQ"),
        share("PEER", PEER, "BE"),
        share("EMBASSY", TRUST, "RR"),
        share("ZOMATO", ZOMATO, "N1"),
        share("NOBODY", KOTAK_NEW),
    ).rows
    found = by_security(rows, master.identifier_index(), MON, series_order=SERIES)
    assert {sid: row.series for sid, row in found.items()} == {
        known["KOTAKBANK"]: "EQ",
        known["INFY"]: "BE",
        known["PEER"]: "BE",
        known["EMBASSY"]: "RR",
    }
