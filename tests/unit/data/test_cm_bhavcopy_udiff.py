"""P1-05: UDiFF CM bhavcopy parser, the format router and legacy/UDiFF reconciliation."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bt.common.timeutil import IST, UTC
from bt.data.connectors.config import load_sources
from bt.data.master.attach import attach_security_ids
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.timeline import AttrRow, Period
from bt.data.parsers.cm_bhavcopy import (
    UDIFF_COLUMNS,
    BhavcopyFormatError,
    CmFormat,
    ParseResult,
    Reason,
    WrongTradeDateError,
    parse_cm_bhavcopy,
    parse_cm_legacy,
    parse_cm_udiff,
    route_cm_format,
)
from bt.data.quality.reconcile import compare_formats, continuity
from bt.data.store.canonical import EQ_EOD_SCHEMA, eq_eod_table, write_parquet
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import (
    UDIFF_HEADER,
    legacy_csv,
    next_day,
    synthetic_day,
    udiff_csv,
    udiff_line,
    zipped,
)

FRIDAY = dt.date(2024, 7, 5)  # last legacy session
MONDAY = dt.date(2024, 7, 8)  # first UDiFF session
TRUTHS = synthetic_day(seed=2, count=60)


def parse(text: str, day: dt.date = MONDAY) -> ParseResult:
    return parse_cm_udiff(text.encode(), day)


def test_header_is_the_34_documented_columns() -> None:
    names = UDIFF_HEADER.split(",")
    assert len(names) == 34
    assert tuple(names[:30]) == UDIFF_COLUMNS
    assert names[30:] == ["Rsvd1", "Rsvd2", "Rsvd3", "Rsvd4"]


def test_parses_a_udiff_file_from_a_zip() -> None:
    name = "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv"
    result = parse_cm_udiff(zipped(name, udiff_csv(MONDAY, TRUTHS)), MONDAY)

    assert result.source_format is CmFormat.UDIFF
    assert (result.source_rows, len(result.rows), result.quarantined) == (60, 60, ())
    assert result.reconciles
    truth = TRUTHS[3]
    row = result.by_key()[(truth.symbol, truth.series)]
    assert (row.trade_date, row.exchange, row.isin) == (MONDAY, "NSE", truth.isin)
    assert (row.open, row.high, row.low, row.close) == (
        truth.open, truth.high, truth.low, truth.close,
    )  # fmt: skip
    assert (row.last, row.prev_close) == (truth.last, truth.prev_close)
    assert (row.volume, row.trades) == (truth.volume, truth.trades)
    assert row.turnover_inr == truth.turnover  # TtlTrfVal read as INR
    assert (row.exch_token, row.scrip_code) == (4, None)
    assert result.stats["fin_instrm_tp"] == {"STK": 60}
    assert result.stats["ssn_id"] == {"F1": 60}
    assert result.stats["turnover_rounded"] == 0


def test_reserved_columns_may_be_spelled_either_way_and_blanks_are_null() -> None:
    header = UDIFF_HEADER.replace("Rsvd1,Rsvd2,Rsvd3,Rsvd4", "Rsvd01,Rsvd02,Rsvd03,Rsvd04")
    fields = udiff_line(MONDAY, TRUTHS[0]).split(",")
    fields[6] = ""  # ISIN
    fields[18] = ""  # LastPric
    fields[26] = ""  # TtlNbOfTxsExctd
    result = parse(header + "\n" + ",".join(fields) + "\n")
    (row,) = result.rows
    assert (row.isin, row.last, row.trades) == (None, None, None)


def test_turnover_multiplier_is_a_parameter_until_at02_confirms_the_unit() -> None:
    text = udiff_csv(MONDAY, TRUTHS[:1]).encode()
    in_lakhs = parse_cm_udiff(text, MONDAY, turnover_multiplier=Decimal(100000))
    assert in_lakhs.rows[0].turnover_inr == TRUTHS[0].turnover * 100000


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda h: h.replace(",Rsvd4", ""), "expected 34 columns"),
        (lambda h: h + ",Rsvd5", "expected 34 columns"),
        (lambda h: h.replace("TtlTrfVal", "TtlTrfValue"), r"missing columns \['TtlTrfVal'\]"),
        (lambda h: h.replace("Rmks,", "Rmks,Extra,").replace(",Rsvd4", ""), "unknown columns"),
    ],
)
def test_header_drift_is_rejected(mutate, message: str) -> None:  # type: ignore[no-untyped-def]
    text = mutate(UDIFF_HEADER) + "\n" + udiff_line(MONDAY, TRUTHS[0]) + "\n"
    with pytest.raises(BhavcopyFormatError, match=message):
        parse(text)


def test_a_legacy_file_is_not_a_udiff_file_and_vice_versa() -> None:
    with pytest.raises(BhavcopyFormatError, match="missing columns"):
        parse(legacy_csv(MONDAY, TRUTHS))
    with pytest.raises(BhavcopyFormatError, match="missing columns"):
        parse_cm_legacy(udiff_csv(FRIDAY, TRUTHS).encode(), FRIDAY)


def test_other_segments_are_not_cash_market_rows() -> None:
    fo_only = UDIFF_HEADER + "\n" + udiff_line(MONDAY, TRUTHS[0], segment="FO") + "\n"
    with pytest.raises(BhavcopyFormatError, match="no usable rows; first problem: WRONG_SEGMENT"):
        parse(fo_only)

    mixed = udiff_csv(MONDAY, TRUTHS) + udiff_line(MONDAY, TRUTHS[0], segment="FO") + "\n"
    result = parse(mixed)
    assert [q.reason for q in result.quarantined] == [Reason.WRONG_SEGMENT]
    assert result.reconciles


def test_row_problems_and_duplicates() -> None:
    t = TRUTHS[0]
    bad_date = udiff_line(MONDAY, replace(t, symbol="BADDATE")).replace(
        "2024-07-08", "08-07-2024", 1
    )
    conflict = udiff_line(MONDAY, replace(t, close=t.close + 1))
    exact = udiff_line(MONDAY, TRUTHS[1], token=2)
    result = parse_cm_udiff(
        (udiff_csv(MONDAY, TRUTHS) + "\n".join([bad_date, conflict, exact]) + "\n").encode(), MONDAY
    )
    assert sorted(q.reason for q in result.quarantined) == [
        Reason.BAD_DATE,
        Reason.DUPLICATE_CONFLICT,
        Reason.DUPLICATE_CONFLICT,
    ]
    assert result.duplicates_dropped == 1
    assert len(result.rows) == 59
    assert result.reconciles

    with pytest.raises(WrongTradeDateError):
        parse(udiff_csv(MONDAY, TRUTHS), dt.date(2024, 7, 9))


# --- router ----------------------------------------------------------------------------


def test_router_switches_on_the_configured_date() -> None:
    switch = load_sources(CONFIG_DIR).routing.cm_udiff_switch_date
    assert switch == MONDAY
    assert route_cm_format(FRIDAY, switch) is CmFormat.LEGACY
    assert route_cm_format(MONDAY, switch) is CmFormat.UDIFF
    assert route_cm_format(dt.date(2010, 1, 4), switch) is CmFormat.LEGACY
    assert route_cm_format(dt.date(2026, 12, 8), switch) is CmFormat.UDIFF

    legacy = parse_cm_bhavcopy(legacy_csv(FRIDAY, TRUTHS).encode(), FRIDAY, CmFormat.LEGACY)
    udiff = parse_cm_bhavcopy(udiff_csv(MONDAY, TRUTHS).encode(), MONDAY, CmFormat.UDIFF)
    assert (legacy.source_format, udiff.source_format) == (CmFormat.LEGACY, CmFormat.UDIFF)


# --- overlap reconciliation (P1-05 acceptance, on synthetic files) ---------------------


def test_overlap_week_legacy_and_udiff_give_the_same_canonical_rows() -> None:
    day = dt.date(2024, 7, 1)
    for offset in range(5):  # Mon..Fri of the last legacy week
        session = day + dt.timedelta(days=offset)
        truths = synthetic_day(seed=100 + offset, count=250)
        legacy = parse_cm_legacy(legacy_csv(session, truths).encode(), session)
        udiff = parse_cm_udiff(udiff_csv(session, truths).encode(), session)

        report = compare_formats(legacy, udiff)

        assert report.identical
        assert (report.common, report.match_rate) == (250, 1.0)
        assert [(r.content()) for r in legacy.rows] == [(r.content()) for r in udiff.rows]


def test_comparison_reports_every_kind_of_difference() -> None:
    truths = synthetic_day(seed=5, count=10)
    changed = list(truths)
    changed[0] = replace(truths[0], close=truths[0].close + 1, volume=truths[0].volume + 1)
    changed[1] = replace(truths[1], turnover=truths[1].turnover * Decimal("1.0005"))  # in tol
    changed[2] = replace(truths[2], turnover=truths[2].turnover * Decimal("1.01"))  # out of tol
    changed[3] = replace(truths[3], symbol="ONLYUDIFF")
    legacy = parse_cm_legacy(legacy_csv(FRIDAY, truths, isin=False).encode(), FRIDAY)
    udiff = parse_cm_udiff(udiff_csv(FRIDAY, changed).encode(), FRIDAY)

    report = compare_formats(legacy, udiff)

    assert not report.identical
    assert report.common == 9
    assert report.only_left == ((truths[3].symbol, truths[3].series),)
    assert report.only_right == (("ONLYUDIFF", truths[3].series),)
    assert report.by_field == {"close": 1, "turnover_inr": 1, "volume": 1}  # isin None: skipped
    assert report.rows_matching == 7
    assert report.match_rate == pytest.approx(7 / 9)
    first = report.mismatches[0]
    assert (first.symbol, first.field, first.left, first.right) == (
        truths[0].symbol, "close", truths[0].close, truths[0].close + 1,
    )  # fmt: skip
    with pytest.raises(ValueError, match="different sessions"):
        compare_formats(legacy, parse_cm_udiff(udiff_csv(MONDAY, truths).encode(), MONDAY))


def test_at01_previous_close_carries_across_the_format_switch() -> None:
    friday = synthetic_day(seed=9, count=1000)
    monday = next_day(friday, seed=10)
    monday[7] = replace(monday[7], prev_close=monday[7].prev_close / 2)  # a split over the weekend
    legacy = parse_cm_legacy(legacy_csv(FRIDAY, friday).encode(), FRIDAY)
    udiff = parse_cm_udiff(udiff_csv(MONDAY, monday).encode(), MONDAY)

    report = continuity(legacy, udiff, series=("EQ", "BE", "BZ", "SM"))

    assert report.compared == 1000
    assert len(report.breaks) == 1
    assert report.breaks[0][0].symbol == friday[7].symbol
    assert report.pass_rate == 0.999
    eq_only = continuity(legacy, udiff)
    assert eq_only.compared == sum(1 for t in friday if t.series == "EQ")
    with pytest.raises(ValueError, match="chronological"):
        continuity(udiff, legacy)
    empty = continuity(legacy, udiff, series=("ZZ",))
    assert (empty.compared, empty.pass_rate) == (0, 0.0)


# --- attach and canonical table --------------------------------------------------------


def test_attach_then_canonical_parquet_round_trip(tmp_path: Path) -> None:
    truths = synthetic_day(seed=3, count=30)
    listed = dt.datetime(2020, 1, 1, tzinfo=UTC)
    master_rows: list[AttrRow] = []
    for sid, t in enumerate(truths[:28], start=1000):
        symbol = "RENAMED" if sid == 1001 else t.symbol  # master disagrees on one symbol
        master_rows += [
            AttrRow(sid, "ISIN", t.isin, Period(dt.date(2020, 1, 1)), listed),
            AttrRow(sid, "NSE_SYMBOL", symbol, Period(dt.date(2020, 1, 1)), listed),
            AttrRow(sid, "NSE_SERIES", t.series, Period(dt.date(2020, 1, 1)), listed),
        ]
    result = parse_cm_udiff(udiff_csv(MONDAY, truths).encode(), MONDAY)

    report = attach_security_ids(result, IdentifierIndex(master_rows))

    assert len(report.attached) == 28
    assert report.misses == {"ISIN_UNKNOWN": 2}  # unknown ISINs are quarantined, not guessed
    assert [a.security_id for a in report.symbol_disagreements] == [1001]

    published = dt.datetime(2024, 7, 8, 18, 5, tzinfo=IST)
    ingested = dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC)
    table = eq_eod_table(
        report.attached,
        source_format=result.source_format,
        source_doc_id=42,
        published_at=published,
        ingested_at=ingested,
    )
    path = tmp_path / "eq_eod" / "part-0.parquet"
    write_parquet(table, path)
    back = pq.read_table(path)

    assert back.schema.equals(EQ_EOD_SCHEMA)
    assert back.num_rows == 28
    assert back.column("security_id").to_pylist() == list(range(1000, 1028))
    first = back.slice(0, 1).to_pylist()[0]
    truth = truths[0]
    assert first["close"] == truth.close
    assert first["turnover_inr"] == truth.turnover
    assert first["trade_date"] == MONDAY
    assert first["published_at"] == published
    assert first["ingested_at"] == ingested
    assert (first["vwap"], first["deliv_qty"], first["deliv_pct"]) == (None, None, None)
    assert (first["source_format"], first["source_doc_id"]) == ("NSE_CM_UDIFF", 42)
    assert back.column("exch_token").to_pylist()[:3] == [1, 2, 3]
    meta = pq.ParquetFile(path).metadata.row_group(0).column(0)
    assert meta.compression == "ZSTD"

    empty = eq_eod_table(
        [], source_format=CmFormat.UDIFF, source_doc_id=None, published_at=None,
        ingested_at=ingested,
    )  # fmt: skip
    assert empty.num_rows == 0
    assert empty.schema.equals(EQ_EOD_SCHEMA)
