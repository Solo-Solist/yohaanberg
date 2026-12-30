"""P1-08: BSE bhavcopy parsers, BSE attach rule and BSE-only names."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal

import pytest

from bt.common.timeutil import UTC
from bt.data.connectors.config import load_sources
from bt.data.master.attach import attach_security_ids, listing_venues
from bt.data.master.identifiers import IdentifierIndex, Method, Miss
from bt.data.master.timeline import AttrRow, Period
from bt.data.parsers.bse_bhavcopy import (
    parse_bse_bhavcopy,
    parse_bse_legacy,
    parse_bse_udiff,
    route_bse_format,
)
from bt.data.parsers.cm_bhavcopy import (
    BhavcopyFormatError,
    CmFormat,
    Reason,
    WrongTradeDateError,
    parse_cm_bhavcopy,
    parse_cm_udiff,
)
from bt.data.store.canonical import eq_eod_table
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import (
    BSE_LEGACY_HEADER,
    UDIFF_HEADER,
    Truth,
    bse_group,
    bse_legacy_csv,
    bse_legacy_line,
    bse_scrip_code,
    bse_udiff_csv,
    bse_udiff_line,
    make_isin,
    synthetic_day,
    udiff_csv,
    zipped,
)

FRIDAY = dt.date(2024, 7, 5)
MONDAY = dt.date(2024, 7, 8)
TRUTHS = synthetic_day(seed=8, count=40)
LISTED = dt.datetime(2015, 1, 1, tzinfo=UTC)
SINCE = Period(dt.date(2015, 1, 1))


# --- UDiFF -----------------------------------------------------------------------------


def test_parses_a_bse_udiff_file() -> None:
    result = parse_bse_udiff(bse_udiff_csv(MONDAY, TRUTHS).encode(), MONDAY)
    assert result.source_format is CmFormat.BSE_UDIFF
    assert result.reconciles
    assert not result.quarantined
    assert len(result.rows) == len(TRUTHS)
    rows = result.by_key()
    for i, t in enumerate(TRUTHS):
        row = rows[(bse_scrip_code(i), bse_group(t))]
        assert row.exchange == "BSE"
        assert (row.symbol, row.scrip_code, row.series) == (
            t.symbol,
            bse_scrip_code(i),
            bse_group(t),
        )
        assert row.exch_token == int(bse_scrip_code(i))
        assert row.isin == t.isin
        assert (row.open, row.high, row.low, row.close) == (t.open, t.high, t.low, t.close)
        assert (row.volume, row.turnover_inr, row.trades) == (t.volume, t.turnover, t.trades)
    assert set(result.stats["series"]) <= {"A", "T", "Z", "M"}


def test_an_nse_file_is_not_accepted_as_bse_and_the_reverse() -> None:
    with pytest.raises(BhavcopyFormatError, match="WRONG_SEGMENT"):
        parse_bse_udiff(udiff_csv(MONDAY, TRUTHS).encode(), MONDAY)
    with pytest.raises(BhavcopyFormatError, match="WRONG_SEGMENT"):
        parse_cm_udiff(bse_udiff_csv(MONDAY, TRUTHS).encode(), MONDAY)


def test_bse_udiff_row_without_a_scrip_code_is_quarantined() -> None:
    good = bse_udiff_line(MONDAY, TRUTHS[0], scrip_code="500001")
    bad = bse_udiff_line(MONDAY, TRUTHS[1], scrip_code="")
    result = parse_bse_udiff("\n".join([UDIFF_HEADER, good, bad]).encode(), MONDAY)
    assert [q.reason for q in result.quarantined] == [Reason.MISSING_FIELD]
    assert result.reconciles


def test_two_scrips_sharing_a_ticker_are_two_rows() -> None:
    # The scrip code, not the ticker, is the identity within a BSE file.
    twin = replace(TRUTHS[1], symbol=TRUTHS[0].symbol, series=TRUTHS[0].series)
    lines = [
        UDIFF_HEADER,
        bse_udiff_line(MONDAY, TRUTHS[0], scrip_code="500001"),
        bse_udiff_line(MONDAY, twin, scrip_code="500002"),
    ]
    result = parse_bse_udiff("\n".join(lines).encode(), MONDAY)
    assert len(result.rows) == 2
    assert not result.quarantined


# --- legacy ----------------------------------------------------------------------------


def test_parses_a_bse_legacy_file_from_a_zip() -> None:
    payload = zipped("EQ_ISINCODE_050724.CSV", bse_legacy_csv(FRIDAY, TRUTHS))
    result = parse_bse_legacy(payload, FRIDAY)
    assert result.source_format is CmFormat.BSE_LEGACY
    assert result.reconciles
    assert not result.quarantined
    assert result.stats["has_isin"] is True
    assert result.stats["has_trading_date"] is True
    rows = result.by_key()
    for i, t in enumerate(TRUTHS):
        row = rows[(bse_scrip_code(i), bse_group(t))]
        assert (row.exchange, row.scrip_code, row.symbol) == (
            "BSE",
            bse_scrip_code(i),
            bse_scrip_code(i),  # no ticker in the legacy file
        )
        assert row.isin == t.isin
        assert (row.close, row.prev_close, row.last) == (t.close, t.prev_close, t.last)
        assert (row.volume, row.turnover_inr, row.trades) == (t.volume, t.turnover, t.trades)


def test_legacy_file_without_isin_or_date_columns_still_parses() -> None:
    text = bse_legacy_csv(FRIDAY, TRUTHS, isin=False, date=False)
    result = parse_bse_legacy(text.encode(), FRIDAY)
    assert result.reconciles
    assert result.stats["has_isin"] is False
    assert result.stats["has_trading_date"] is False
    assert all(row.isin is None and row.trade_date == FRIDAY for row in result.rows)


def test_legacy_file_for_another_day_is_rejected() -> None:
    with pytest.raises(WrongTradeDateError):
        parse_bse_legacy(bse_legacy_csv(dt.date(2024, 7, 4), TRUTHS).encode(), FRIDAY)


def test_legacy_four_digit_year_is_read_too() -> None:
    text = bse_legacy_csv(FRIDAY, TRUTHS[:3]).replace("05-Jul-24", "05-Jul-2024")
    assert len(parse_bse_legacy(text.encode(), FRIDAY).rows) == 3


def test_legacy_bad_rows_are_quarantined() -> None:
    good = bse_legacy_line(FRIDAY, TRUTHS[0], scrip_code="500001")
    not_a_code = bse_legacy_line(FRIDAY, TRUTHS[1], scrip_code="ABC")
    bad_date = bse_legacy_line(FRIDAY, TRUTHS[2], scrip_code="500003").replace("-Jul-", "-Jly-")
    result = parse_bse_legacy(
        "\n".join([BSE_LEGACY_HEADER, good, not_a_code, bad_date]).encode(), FRIDAY
    )
    assert [q.reason for q in result.quarantined] == [Reason.BAD_NUMBER, Reason.BAD_DATE]
    assert result.reconciles


def test_legacy_unknown_column_is_a_file_error() -> None:
    text = bse_legacy_csv(FRIDAY, TRUTHS).replace("NET_TURNOV", "TURNOVER")
    with pytest.raises(BhavcopyFormatError, match="NET_TURNOV"):
        parse_bse_legacy(text.encode(), FRIDAY)


def test_both_bse_formats_describe_the_same_rows() -> None:
    legacy = parse_bse_legacy(bse_legacy_csv(FRIDAY, TRUTHS).encode(), FRIDAY).by_key()
    udiff = parse_bse_udiff(bse_udiff_csv(FRIDAY, TRUTHS).encode(), FRIDAY).by_key()
    assert set(legacy) == set(udiff)
    for key, row in legacy.items():
        other = udiff[key]
        assert (row.open, row.high, row.low, row.close, row.prev_close) == (
            other.open, other.high, other.low, other.close, other.prev_close,
        )  # fmt: skip
        assert (row.volume, row.turnover_inr, row.isin) == (
            other.volume,
            other.turnover_inr,
            other.isin,
        )


# --- routing and configuration ---------------------------------------------------------


def test_router_and_dispatch() -> None:
    config = load_sources(CONFIG_DIR)
    switch = config.routing.bse_udiff_switch_date
    assert route_bse_format(dt.date(2024, 7, 5), switch) is CmFormat.BSE_LEGACY
    assert route_bse_format(switch, switch) is CmFormat.BSE_UDIFF
    udiff = parse_bse_bhavcopy(bse_udiff_csv(MONDAY, TRUTHS).encode(), MONDAY, CmFormat.BSE_UDIFF)
    legacy = parse_bse_bhavcopy(
        bse_legacy_csv(FRIDAY, TRUTHS).encode(), FRIDAY, CmFormat.BSE_LEGACY
    )
    assert (len(udiff.rows), len(legacy.rows)) == (len(TRUTHS), len(TRUTHS))
    with pytest.raises(ValueError, match="not a BSE"):
        parse_bse_bhavcopy(b"", MONDAY, CmFormat.UDIFF)
    with pytest.raises(ValueError, match="not an NSE"):
        parse_cm_bhavcopy(b"", MONDAY, CmFormat.BSE_UDIFF)


def test_configured_bse_sources() -> None:
    config = load_sources(CONFIG_DIR)
    assert config.url_for("BSE_CM_UDIFF", MONDAY) == (
        "bse_www",
        "/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_20240708_F_0000.CSV",
    )
    assert config.url_for("BSE_CM_LEGACY", FRIDAY) == (
        "bse_www",
        "/download/BhavCopy/Equity/EQ_ISINCODE_050724.zip",
    )
    assert config.hosts["bse_www"].hostname == "www.bseindia.com"
    assert config.hosts["bse_www"].rate_limit == "bse_static"


# --- attach: dual-listed and BSE-only names (P1-08 acceptance) -------------------------


def _master(truths: list[Truth]) -> list[AttrRow]:
    """Securities 1000..: the first 30 listed on both exchanges, the rest on BSE only."""
    rows: list[AttrRow] = []
    for i, t in enumerate(truths):
        sid = 1000 + i
        rows += [
            AttrRow(sid, "ISIN", t.isin, SINCE, LISTED),
            AttrRow(sid, "BSE_SCRIP", bse_scrip_code(i), SINCE, LISTED),
        ]
        if i < 30:
            rows += [
                AttrRow(sid, "NSE_SYMBOL", t.symbol, SINCE, LISTED),
                AttrRow(sid, "NSE_SERIES", t.series, SINCE, LISTED),
            ]
    return rows


def test_bse_only_names_are_in_the_days_universe() -> None:
    index = IdentifierIndex(_master(TRUTHS))
    nse = parse_cm_udiff(udiff_csv(MONDAY, TRUTHS[:30]).encode(), MONDAY)
    bse = parse_bse_udiff(bse_udiff_csv(MONDAY, TRUTHS).encode(), MONDAY)
    nse_report, bse_report = attach_security_ids(nse, index), attach_security_ids(bse, index)
    assert (len(nse_report.attached), len(bse_report.attached)) == (30, 40)
    assert not nse_report.unattached
    assert not bse_report.unattached

    venues = listing_venues(nse_report, bse_report)
    assert sorted(venues) == list(range(1000, 1040))
    assert all(venues[sid] == {"NSE", "BSE"} for sid in range(1000, 1030))
    bse_only = {sid for sid, found in venues.items() if found == {"BSE"}}
    assert bse_only == set(range(1030, 1040))
    # Without the BSE file those ten names would be missing from the universe.
    assert set(listing_venues(nse_report)) == set(range(1000, 1030))

    table = eq_eod_table(
        bse_report.attached,
        source_format=bse.source_format,
        source_doc_id=None,
        published_at=None,
        ingested_at=dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC),
    )
    records = {r["security_id"]: r for r in table.to_pylist()}
    assert records[1035]["exchange"] == "BSE"
    assert records[1035]["source_format"] == "BSE_CM_UDIFF"
    assert records[1035]["close"] == TRUTHS[35].close


def test_bse_rows_attach_by_scrip_code_when_the_file_has_no_isin() -> None:
    index = IdentifierIndex(_master(TRUTHS))
    old = parse_bse_legacy(bse_legacy_csv(FRIDAY, TRUTHS, isin=False).encode(), FRIDAY)
    report = attach_security_ids(old, index)
    assert len(report.attached) == len(TRUTHS)
    row = old.rows[0]
    resolution = index.resolve_bse(trade_date=FRIDAY, scrip_code=row.scrip_code)
    assert resolution.method is Method.BSE_SCRIP
    assert index.resolve_bse(trade_date=FRIDAY, scrip_code="599999").miss is Miss.SCRIP_UNKNOWN
    assert index.resolve_bse(trade_date=FRIDAY).miss is Miss.NO_IDENTIFIER
    assert index.resolve_bse(trade_date=dt.date(2014, 12, 31), scrip_code="500001").miss is (
        Miss.SCRIP_UNKNOWN
    )


def test_unknown_bse_isin_is_quarantined_and_scrip_disagreement_is_flagged() -> None:
    stranger = replace(TRUTHS[0], isin=make_isin("INE999Z0101"))
    lines = [
        UDIFF_HEADER,
        bse_udiff_line(MONDAY, stranger, scrip_code="500001"),  # ISIN the master lacks
        bse_udiff_line(MONDAY, TRUTHS[1], scrip_code="512345"),  # ISIN known, other scrip
        bse_udiff_line(MONDAY, TRUTHS[2], scrip_code="500003"),
    ]
    result = parse_bse_udiff("\n".join(lines).encode(), MONDAY)
    report = attach_security_ids(result, IdentifierIndex(_master(TRUTHS)))
    # Never falls back from an unknown ISIN to the scrip code: that would guess.
    assert report.misses == {"ISIN_UNKNOWN": 1}
    assert sorted(a.security_id for a in report.attached) == [1001, 1002]
    assert [a.security_id for a in report.symbol_disagreements] == [1001]


def test_turnover_multiplier_is_applied() -> None:
    result = parse_bse_legacy(
        bse_legacy_csv(FRIDAY, TRUTHS[:1]).encode(), FRIDAY, turnover_multiplier=Decimal(100000)
    )
    assert result.rows[0].turnover_inr == TRUTHS[0].turnover * 100000
