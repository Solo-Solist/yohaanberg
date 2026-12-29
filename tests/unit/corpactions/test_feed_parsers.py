"""P1-09: NSE and BSE corporate-action feed parsers."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from bt.common.timeutil import IST
from bt.data.parsers.corporate_actions import (
    CaFeedError,
    CaReason,
    parse_bse_corporate_actions,
    parse_nse_corporate_actions,
)
from tests.unit.corpactions.ca_fixtures import (
    GENSOL,
    GENSOL_EX,
    KOTAK_EX,
    KOTAK_NEW_ISIN,
    KOTAK_SPLIT,
    bse_record,
    doc,
    nse_record,
)


def test_nse_record_from_the_spec() -> None:
    result = parse_nse_corporate_actions(doc([GENSOL]))
    assert result.reconciles
    assert not result.quarantined
    (a,) = result.announcements
    assert (a.exchange, a.symbol, a.series, a.isin) == ("NSE", "GENSOL", "EQ", "INE06H201014")
    assert (a.subject, a.ex_date, a.record_date) == ("Bonus 2:1", GENSOL_EX, GENSOL_EX)
    assert a.face_value == Decimal(10)
    assert a.company == "Gensol Engineering Limited"
    assert a.broadcast_at is None  # caBroadcastDate is often null
    assert result.stats["unknown_keys"] == {}


def test_nse_broadcast_time_is_read_as_ist() -> None:
    record = nse_record(
        "KOTAKBANK", KOTAK_NEW_ISIN, KOTAK_SPLIT, KOTAK_EX, broadcast="08-Jan-2026 18:05:00"
    )
    (a,) = parse_nse_corporate_actions(doc([record])).announcements
    assert a.broadcast_at == dt.datetime(2026, 1, 8, 18, 5, tzinfo=IST)


def test_nse_unreadable_broadcast_time_is_counted() -> None:
    record = nse_record("X", None, "Bonus 1:1", GENSOL_EX, broadcast="sometime in October")
    result = parse_nse_corporate_actions(doc([record]))
    assert result.announcements[0].broadcast_at is None
    assert result.stats["broadcast_unparsed"] == 1


def test_nse_records_that_cannot_be_used_are_quarantined() -> None:
    records = [
        GENSOL,
        nse_record("NOEX", None, "Annual General Meeting", None),
        nse_record("BADISIN", "INE06H201015", "Bonus 1:1", GENSOL_EX),  # wrong check digit
        {**GENSOL, "subject": "-"},
        {**GENSOL, "symbol": None, "isin": None},
        {**GENSOL, "exDate": "17-Okt-2023"},
        "not a record",
    ]
    result = parse_nse_corporate_actions(doc(records))
    assert result.reconciles
    assert len(result.announcements) == 1
    assert [q.reason for q in result.quarantined] == [
        CaReason.NO_EX_DATE,
        CaReason.BAD_ISIN,
        CaReason.NO_SUBJECT,
        CaReason.NO_IDENTIFIER,
        CaReason.BAD_DATE,
        CaReason.NOT_AN_OBJECT,
    ]
    assert result.stats["quarantine"] == {
        "BAD_DATE": 1, "BAD_ISIN": 1, "NOT_AN_OBJECT": 1, "NO_EX_DATE": 1, "NO_IDENTIFIER": 1,
        "NO_SUBJECT": 1,
    }  # fmt: skip


def test_nse_exact_repeats_are_dropped_and_new_keys_reported() -> None:
    result = parse_nse_corporate_actions(doc([GENSOL, GENSOL, {**GENSOL, "newField": 1}]))
    assert len(result.announcements) == 1
    assert result.duplicates_dropped == 2
    assert result.reconciles
    assert result.stats["unknown_keys"] == {"newField": 1}


def test_nse_document_shapes() -> None:
    assert parse_nse_corporate_actions(json.dumps({"data": [GENSOL]}).encode()).reconciles
    assert parse_nse_corporate_actions(b"[]").announcements == ()
    for bad in (b"<html>blocked</html>", b'{"message": "no data"}', b'"text"'):
        with pytest.raises(CaFeedError):
            parse_nse_corporate_actions(bad)


def test_bse_records() -> None:
    day = dt.date(2023, 10, 25)
    records = [
        bse_record(500209, "INFY", "Interim Dividend - Rs. - 18.0000", day),
        bse_record("520066", "JAYBARMARU", "Stock  Split From Rs.5/- to Rs.2/-", day),
        bse_record(543464, "SPITZE", "Bonus issue 1:1", day),
    ]
    result = parse_bse_corporate_actions(doc(records))
    assert result.reconciles
    assert [(a.scrip_code, a.symbol, a.ex_date) for a in result.announcements] == [
        ("500209", "INFY", day),
        ("520066", "JAYBARMARU", day),
        ("543464", "SPITZE", day),
    ]
    first = result.announcements[0]
    assert (first.exchange, first.isin, first.face_value) == ("BSE", None, None)
    assert first.company == "INFY Ltd."


def test_bse_falls_back_to_the_long_date_and_quarantines_the_rest() -> None:
    day = dt.date(2023, 10, 25)
    long_only = {**bse_record(500209, "INFY", "Bonus issue 1:1", day), "exdate": ""}
    no_code = {**bse_record(500209, "INFY", "Bonus issue 1:1", day), "scrip_code": "INFY"}
    no_date = {**bse_record(500209, "INFY", "Bonus issue 1:1", day), "exdate": "", "Ex_date": ""}
    no_purpose = {**bse_record(500209, "INFY", "", day)}
    result = parse_bse_corporate_actions(doc([long_only, no_code, no_date, no_purpose, 7]))
    assert [a.ex_date for a in result.announcements] == [day]
    assert [q.reason for q in result.quarantined] == [
        CaReason.NO_IDENTIFIER,
        CaReason.NO_EX_DATE,
        CaReason.NO_SUBJECT,
        CaReason.NOT_AN_OBJECT,
    ]
    assert result.reconciles
    wrapped = json.dumps({"Table": [long_only]}).encode()
    assert len(parse_bse_corporate_actions(wrapped).announcements) == 1
