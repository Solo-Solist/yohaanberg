"""P1-04: legacy CM bhavcopy parser (files until 2024-07-05)."""

from __future__ import annotations

import datetime as dt
import io
import random
import zipfile
from dataclasses import replace
from decimal import Decimal

import pytest

from bt.data.parsers import cm_bhavcopy, common
from bt.data.parsers.cm_bhavcopy import (
    BhavcopyFormatError,
    CmFormat,
    Reason,
    WrongTradeDateError,
    parse_cm_legacy,
    read_csv_payload,
)
from tests.unit.data.bhavcopy_fixtures import (
    LEGACY_HEADER,
    legacy_csv,
    legacy_line,
    synthetic_day,
    zipped,
)

DAY = dt.date(2024, 7, 5)
TRUTHS = synthetic_day(seed=1, count=40)


def parse(text: str, day: dt.date = DAY) -> cm_bhavcopy.ParseResult:
    return parse_cm_legacy(text.encode(), day)


def with_lines(*extra: str) -> str:
    return legacy_csv(DAY, TRUTHS) + "".join(line + "\n" for line in extra)


def test_parses_the_documented_layout_from_a_zip() -> None:
    result = parse_cm_legacy(zipped("cm05JUL2024bhav.csv", legacy_csv(DAY, TRUTHS)), DAY)

    assert result.source_format is CmFormat.LEGACY
    assert result.trade_date == DAY
    assert (result.source_rows, len(result.rows), result.quarantined) == (40, 40, ())
    assert result.duplicates_dropped == 0
    assert result.reconciles
    assert result.parser_version == "cm_bhavcopy/1"
    assert [r.key for r in result.rows] == sorted(r.key for r in result.rows)
    truth = TRUTHS[0]
    row = result.by_key()[(truth.symbol, truth.series)]
    assert row.exchange == "NSE"
    assert row.trade_date == DAY
    assert row.isin == truth.isin
    assert (row.open, row.high, row.low, row.close) == (
        truth.open, truth.high, truth.low, truth.close,
    )  # fmt: skip
    assert (row.last, row.prev_close) == (truth.last, truth.prev_close)
    assert (row.volume, row.trades) == (truth.volume, truth.trades)
    assert row.turnover_inr == truth.turnover  # TOTTRDVAL is already INR: no scaling
    assert row.line == 2
    assert result.stats["has_isin"] is True
    assert result.stats["turnover_rounded"] == 0
    assert sum(result.stats["series"].values()) == 40  # type: ignore[attr-defined]


def test_twenty_random_days_reconcile_to_source_row_counts() -> None:
    """Acceptance shape of P1-04 on synthetic files: every line is accounted for."""
    rng = random.Random(20240705)
    for n in range(20):
        day = dt.date(2010, 1, 4) + dt.timedelta(days=rng.randrange(5000))
        truths = synthetic_day(seed=n, count=rng.randint(50, 400))
        text = legacy_csv(day, truths, isin=day >= dt.date(2011, 1, 1))
        lines = text.splitlines()
        bad = rng.randint(0, 3)
        for _ in range(bad):  # damaged lines must be counted, not lost
            lines.insert(rng.randrange(1, len(lines)), "BROKEN,EQ,1,2")
        dupes = rng.randint(0, 2)
        lines.extend(lines[1 + i] for i in range(0, dupes * 7, 7) if "BROKEN" not in lines[1 + i])
        source_rows = len(lines) - 1

        result = parse("\n".join(lines) + "\n", day)

        assert result.source_rows == source_rows
        assert result.reconciles
        assert len(result.quarantined) == bad
        assert len(result.rows) == len(truths)
        assert len(result.rows) + len(result.quarantined) + result.duplicates_dropped == source_rows


def test_oldest_layout_without_isin_and_trades() -> None:
    result = parse(legacy_csv(DAY, TRUTHS, isin=False, trades=False))
    assert result.reconciles
    assert {r.isin for r in result.rows} == {None}
    assert {r.trades for r in result.rows} == {None}
    assert result.stats["has_isin"] is False
    assert result.stats["has_trades"] is False


def test_columns_are_found_by_name_and_whitespace_is_stripped() -> None:
    t = TRUTHS[0]
    text = (
        " ISIN , SERIES,SYMBOL ,TIMESTAMP,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL\n"
        f" {t.isin} , {t.series} , {t.symbol} ,05-Jul-2024, {t.open} ,{t.high},{t.low},"
        f"{t.close},{t.last},{t.prev_close}, {t.volume}.0 ,{t.turnover}\n"
        "\n"
        "  ,  \n"
    )
    result = parse(text)
    (row,) = result.rows
    assert (row.symbol, row.series, row.isin) == (t.symbol, t.series, t.isin)
    assert (row.open, row.volume) == (t.open, t.volume)
    assert result.source_rows == 1  # blank lines are not data


@pytest.mark.parametrize(
    ("mutate", "reason", "detail"),
    [
        (lambda t: "X,EQ,1,2,3", Reason.FIELD_COUNT, "5 fields"),
        (lambda t: legacy_line(DAY, replace(t, symbol="")), Reason.MISSING_FIELD, "SYMBOL"),
        (lambda t: legacy_line(DAY, replace(t, series=" ")), Reason.MISSING_FIELD, "SERIES"),
        (lambda t: legacy_line(DAY, t).replace(str(t.open), "abc", 1), Reason.BAD_NUMBER, "OPEN"),
        (lambda t: legacy_line(DAY, replace(t, close=Decimal("-1"))), Reason.BAD_NUMBER, "CLOSE"),
        (lambda t: legacy_line(DAY, replace(t, high=Decimal("NaN"))), Reason.BAD_NUMBER, "HIGH"),
        (
            lambda t: legacy_line(DAY, replace(t, low=Decimal("1.23456"))),
            Reason.BAD_NUMBER,
            "more than 4 decimals",
        ),
        (lambda t: legacy_line(DAY, replace(t, volume=-5)), Reason.BAD_NUMBER, "TOTTRDQTY"),
        (
            lambda t: legacy_line(DAY, t).replace(f",{t.volume},", ",10.5,", 1),
            Reason.BAD_NUMBER,
            "not a whole number",
        ),
        (lambda t: legacy_line(DAY, t).replace("05-JUL-2024", "2024-07-05"), Reason.BAD_DATE, ""),
        (lambda t: legacy_line(DAY, t).replace("05-JUL-2024", "05-XXX-2024"), Reason.BAD_DATE, ""),
        (lambda t: legacy_line(DAY, t).replace("05-JUL-2024", "31-FEB-2024"), Reason.BAD_DATE, ""),
        (lambda t: legacy_line(DAY, replace(t, isin="INE123")), Reason.BAD_ISIN, "INE123"),
        (
            lambda t: legacy_line(dt.date(2024, 7, 4), t),
            Reason.DATE_MISMATCH,
            "2024-07-04",
        ),
    ],
)
def test_bad_rows_are_quarantined_with_a_reason(mutate, reason: Reason, detail: str) -> None:  # type: ignore[no-untyped-def]
    extra = replace(TRUTHS[0], symbol="EXTRA")
    result = parse(with_lines(mutate(extra)))

    (bad,) = result.quarantined
    assert bad.reason is reason
    assert detail in bad.detail
    assert bad.line == 42
    assert bad.raw  # the original fields are kept for the quarantine record
    assert len(result.rows) == 40
    assert result.reconciles
    assert result.stats["quarantine"] == {reason.value: 1}


def test_conflicting_duplicates_are_both_quarantined_exact_ones_collapse() -> None:
    t = TRUTHS[0]
    conflicting = legacy_line(DAY, replace(t, close=t.close + 1))
    exact = legacy_line(DAY, TRUTHS[1])

    result = parse(with_lines(conflicting, exact, exact))

    assert (t.symbol, t.series) not in result.by_key()  # never "take the last one"
    assert [(q.reason, q.line) for q in result.quarantined] == [
        (Reason.DUPLICATE_CONFLICT, 2),
        (Reason.DUPLICATE_CONFLICT, 42),
    ]
    assert "on lines 2, 42" in result.quarantined[0].detail
    assert result.duplicates_dropped == 2
    assert len(result.rows) == 39
    assert result.reconciles


def test_stale_copy_for_another_session_is_a_file_error() -> None:
    text = legacy_csv(DAY, TRUTHS)
    with pytest.raises(WrongTradeDateError) as err:
        parse(text, dt.date(2024, 7, 6))
    assert (err.value.expected, err.value.found) == (dt.date(2024, 7, 6), DAY)


def test_turnover_beyond_paise_is_rounded_and_counted() -> None:
    lines = [
        legacy_line(DAY, replace(TRUTHS[0], turnover=Decimal("100.125"))),
        legacy_line(DAY, replace(TRUTHS[1], turnover=Decimal("100.135"))),
        legacy_line(DAY, replace(TRUTHS[2], turnover=Decimal("2.5E+3"))),
    ]
    result = parse(LEGACY_HEADER + "\n" + "\n".join(lines) + "\n")
    values = {r.symbol: r.turnover_inr for r in result.rows}
    assert values == {
        TRUTHS[0].symbol: Decimal("100.12"),  # half-even
        TRUTHS[1].symbol: Decimal("100.14"),
        TRUTHS[2].symbol: Decimal("2500.00"),
    }
    assert result.stats["turnover_rounded"] == 2


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty file"),
        ("\n \n", "empty file"),
        (LEGACY_HEADER + "\n", "header only"),
        (LEGACY_HEADER.replace(",CLOSE,", ",") + "\nA,EQ\n", r"missing columns \['CLOSE'\]"),
        (LEGACY_HEADER + "VWAP\nA,EQ\n", r"unknown columns \['VWAP'\]"),
        (LEGACY_HEADER + "SYMBOL\nA,EQ\n", "appears twice"),
        (LEGACY_HEADER + '\nA,"EQ\n', "malformed CSV"),
        (LEGACY_HEADER + "\nA,EQ,1\nB,EQ,1\n", "no usable rows; first problem: FIELD_COUNT"),
    ],
)
def test_files_that_are_not_a_legacy_bhavcopy_are_rejected(text: str, message: str) -> None:
    with pytest.raises(BhavcopyFormatError, match=message):
        parse(text)


def test_archive_problems_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    text = legacy_csv(DAY, TRUTHS)
    two = io.BytesIO()
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a.csv", text)
        archive.writestr("b.csv", text)
    with pytest.raises(BhavcopyFormatError, match="one file in the archive, found 2"):
        parse_cm_legacy(two.getvalue(), DAY)
    with pytest.raises(BhavcopyFormatError, match="corrupt zip"):
        parse_cm_legacy(b"PK\x03\x04 this is not a zip", DAY)
    with pytest.raises(BhavcopyFormatError, match="not UTF-8"):
        parse_cm_legacy(b"SYMBOL,SERIES\n\xff\xfe\n", DAY)

    assert read_csv_payload(b"\xef\xbb\xbfSYMBOL\n") == "SYMBOL\n"  # BOM is dropped
    with_dir = io.BytesIO()
    with zipfile.ZipFile(with_dir, "w") as archive:
        archive.writestr("folder/", "")
        archive.writestr("folder/a.csv", text)
    assert parse_cm_legacy(with_dir.getvalue(), DAY).reconciles

    monkeypatch.setattr(common, "MAX_UNCOMPRESSED_BYTES", 100)
    with pytest.raises(BhavcopyFormatError, match="would unpack to"):
        parse_cm_legacy(zipped("a.csv", text), DAY)
    with pytest.raises(BhavcopyFormatError, match="exceeds the size limit"):
        parse_cm_legacy(text.encode(), DAY)
