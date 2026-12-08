"""P1-06: sec_bhavdata_full (VWAP and delivery) parser."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal

import pytest

from bt.common.timeutil import UTC
from bt.data.connectors.config import load_sources
from bt.data.master.attach import AttachedRow
from bt.data.parsers.cm_bhavcopy import parse_cm_udiff
from bt.data.parsers.cm_delivery import (
    COLUMNS,
    TURNOVER_RESOLUTION_INR,
    implied_delivery_pct,
    parse_cm_delivery,
)
from bt.data.parsers.common import BhavcopyFormatError, Reason, WrongTradeDateError
from bt.data.quality.reconcile import compare_rows
from bt.data.store.canonical import eq_eod_table
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import (
    DELIVERY_HEADER,
    NO_DELIVERY_SERIES,
    delivered_qty,
    delivery_csv,
    delivery_line,
    delivery_pct,
    synthetic_day,
    udiff_csv,
    vwap,
)

DAY = dt.date(2024, 7, 8)
TRUTHS = synthetic_day(seed=6, count=80)


def test_header_has_the_15_documented_columns_with_spaces() -> None:
    assert tuple(name.strip() for name in DELIVERY_HEADER.split(",")) == COLUMNS
    assert DELIVERY_HEADER.split(",")[1] == " SERIES"


def test_delivery_percent_matches_the_source() -> None:
    result = parse_cm_delivery(delivery_csv(DAY, TRUTHS).encode(), DAY)

    assert (result.source_rows, len(result.rows), result.quarantined) == (80, 80, ())
    assert result.reconciles
    assert result.parser_version == "cm_delivery/1"
    by_key = result.by_key()
    checked = 0
    for truth in TRUTHS:
        row = by_key[(truth.symbol, truth.series)]
        assert row.trade_date == DAY
        assert row.vwap == vwap(truth)
        assert (row.close, row.prev_close, row.volume, row.trades) == (
            truth.close, truth.prev_close, truth.volume, truth.trades,
        )  # fmt: skip
        if truth.series in NO_DELIVERY_SERIES:
            assert (row.deliv_qty, row.deliv_pct) == (None, None)  # "-" placeholders
        else:
            assert row.deliv_qty == delivered_qty(truth)
            assert row.deliv_pct == delivery_pct(truth)  # exactly as published
            implied = implied_delivery_pct(row.deliv_qty, row.volume)
            assert implied is not None
            assert abs(implied - row.deliv_pct) <= Decimal("0.01")
            checked += 1
    assert checked == result.stats["with_delivery"] > 0
    assert result.stats["without_delivery"] == 80 - checked > 0
    assert result.stats["deliv_pct_inconsistent"] == 0
    assert result.stats["deliv_exceeds_volume"] == 0


def test_turnover_lakhs_become_rupees() -> None:
    truth = replace(TRUTHS[0], series="EQ", turnover=Decimal("123456789.00"))
    result = parse_cm_delivery(delivery_csv(DAY, [truth]).encode(), DAY)
    (row,) = result.rows
    assert "1234.57" in delivery_line(DAY, truth)  # the file says lakhs, two decimals
    assert row.turnover_inr == Decimal("123457000.00")
    assert result.stats["turnover_rounded"] == 0


def test_at02_turnover_agrees_with_udiff_within_tolerance() -> None:
    """Unit check: UDiFF TtlTrfVal in INR equals TURNOVER_LACS x 1e5 within 0.1%."""
    udiff = parse_cm_udiff(udiff_csv(DAY, TRUTHS).encode(), DAY)
    delivery = parse_cm_delivery(delivery_csv(DAY, TRUTHS).encode(), DAY)

    # TURNOVER_LACS has two decimals, so small rows can differ by up to Rs 500.
    report = compare_rows(
        udiff.by_key(), delivery.eod_rows(), turnover_abs_tol=TURNOVER_RESOLUTION_INR
    )
    assert report.common == 80
    assert report.identical
    strict = compare_rows(udiff.by_key(), delivery.eod_rows())
    assert set(strict.by_field) <= {"turnover_inr"}  # only resolution noise on small rows

    wrong_unit = parse_cm_udiff(
        udiff_csv(DAY, TRUTHS).encode(), DAY, turnover_multiplier=Decimal(100000)
    )
    off = compare_rows(
        wrong_unit.by_key(), delivery.eod_rows(), turnover_abs_tol=TURNOVER_RESOLUTION_INR
    )
    assert off.by_field == {"turnover_inr": 80}  # a wrong unit cannot pass this check


def test_delivery_fills_the_canonical_table() -> None:
    truths = [replace(t, series="EQ") for t in TRUTHS[:3]]
    eod = parse_cm_udiff(udiff_csv(DAY, truths).encode(), DAY)
    delivery = parse_cm_delivery(delivery_csv(DAY, truths[:2]).encode(), DAY)
    attached = [AttachedRow(row, 500 + i) for i, row in enumerate(eod.rows)]
    now = dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC)

    table = eq_eod_table(
        attached,
        source_format=eod.source_format,
        source_doc_id=1,
        published_at=None,
        ingested_at=now,
        delivery=delivery.by_key(),
    )

    rows = table.to_pylist()
    assert [r["vwap"] for r in rows] == [vwap(truths[0]), vwap(truths[1]), None]
    assert [r["deliv_qty"] for r in rows] == [
        delivered_qty(truths[0]), delivered_qty(truths[1]), None,
    ]  # fmt: skip
    assert rows[0]["deliv_pct"] == pytest.approx(float(delivery_pct(truths[0])))
    assert rows[2]["deliv_pct"] is None

    other_day = parse_cm_delivery(
        delivery_csv(dt.date(2024, 7, 9), truths).encode(), dt.date(2024, 7, 9)
    )
    with pytest.raises(ValueError, match="dated 2024-07-09"):
        eq_eod_table(
            attached,
            source_format=eod.source_format,
            source_doc_id=1,
            published_at=None,
            ingested_at=now,
            delivery=other_day.by_key(),
        )


def _with(line: str) -> bytes:
    return (delivery_csv(DAY, TRUTHS) + line + "\n").encode()


def test_quirks_and_bad_rows() -> None:
    extra = replace(TRUTHS[0], symbol="EXTRA", series="EQ")
    good = delivery_line(DAY, extra)
    pct = str(delivery_pct(extra))

    blank_optional = good.split(", ")
    blank_optional[7] = " "  # LAST_PRICE
    blank_optional[12] = "-"  # NO_OF_TRADES
    row = parse_cm_delivery(_with(", ".join(blank_optional)), DAY).by_key()[("EXTRA", "EQ")]
    assert (row.last, row.trades) == (None, None)

    cases = {
        good.replace(pct, "100.50"): (Reason.BAD_NUMBER, "DELIV_PER"),
        good.replace(pct, "12.345"): (Reason.BAD_NUMBER, "DELIV_PER"),
        good.replace(pct, "n/a"): (Reason.BAD_NUMBER, "DELIV_PER"),
        good.replace("08-Jul-2024", "2024/07/08"): (Reason.BAD_DATE, "2024/07/08"),
        good.rsplit(", ", 1)[0]: (Reason.FIELD_COUNT, "14 fields"),
    }
    for line, (reason, detail) in cases.items():
        result = parse_cm_delivery(_with(line), DAY)
        (bad,) = result.quarantined
        assert (bad.reason, detail in bad.detail) == (reason, True)
        assert result.reconciles

    odd = good.split(", ")
    odd[13] = str(extra.volume + 1)  # delivered more than traded: kept, flagged for DQ
    flagged = parse_cm_delivery(_with(", ".join(odd)), DAY)
    assert flagged.quarantined == ()
    assert flagged.stats["deliv_exceeds_volume"] == 1
    assert flagged.stats["deliv_pct_inconsistent"] == 1

    conflict = parse_cm_delivery(
        _with(delivery_line(DAY, replace(TRUTHS[0], close=Decimal(1)))), DAY
    )
    assert [q.reason for q in conflict.quarantined] == [Reason.DUPLICATE_CONFLICT] * 2
    assert implied_delivery_pct(5, 0) is None


def test_stale_copy_and_wrong_files_are_rejected() -> None:
    holiday = dt.date(2024, 7, 9)
    with pytest.raises(WrongTradeDateError) as err:
        parse_cm_delivery(delivery_csv(DAY, TRUTHS).encode(), holiday)
    assert err.value.found == DAY
    with pytest.raises(BhavcopyFormatError, match="missing columns"):
        parse_cm_delivery(udiff_csv(DAY, TRUTHS).encode(), DAY)
    with pytest.raises(BhavcopyFormatError, match="unknown columns"):
        parse_cm_delivery((DELIVERY_HEADER + ", EXTRA\n").encode(), DAY)


def test_source_is_configured() -> None:
    config = load_sources(CONFIG_DIR)
    assert config.url_for("NSE_SEC_BHAVDATA", DAY) == (
        "nse_archives",
        "/products/content/sec_bhavdata_full_08072024.csv",
    )
    assert config.sources["NSE_SEC_BHAVDATA"].ext == "csv"
