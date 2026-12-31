"""The tables of index levels and market values (P4-03)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal as D
from pathlib import Path

from bt.common.timeutil import IST, UTC, FixedClock
from bt.data.parsers.nse_daily import IndexRow, SizeRow
from bt.data.store.canonical import Origin, eq_size_table, index_eod_table
from bt.data.store.publish import EQ_SIZE, INDEX_EOD, publish
from bt.data.store.release import LakeReader, LocalReleaseCatalog, ReleaseBuilder

DAY = dt.date(2026, 6, 1)
SEEN = dt.datetime(2026, 6, 1, 20, 0, tzinfo=IST)
ORIGIN = Origin(4, dt.datetime(2026, 6, 1, 18, 0, tzinfo=IST), SEEN)
FROM = {
    "source_doc_id": 4,
    "published_at": dt.datetime(2026, 6, 1, 12, 30, tzinfo=UTC),
    "ingested_at": dt.datetime(2026, 6, 1, 14, 30, tzinfo=UTC),
}


def test_index_levels_by_code() -> None:
    nifty = IndexRow(
        DAY, "Nifty 50", D(1), D(3), D("0.5"), D(2), 9, D("12.50"), D("22.5"), D("3.6"), D("1.2"), 2
    )
    vix = IndexRow(DAY, "India VIX", None, None, None, D("14.25"), *[None] * 5, line=3)
    table = index_eod_table({"NIFTY50": nifty, "INDIAVIX": vix}, ORIGIN)
    assert table.to_pylist() == [
        {
            "trade_date": DAY, "exchange": "NSE", "index_code": "INDIAVIX", "open": None,
            "high": None, "low": None, "close": D("14.25"), "volume": None, "turnover_inr": None,
            "price_earnings": None, "price_book": None, "dividend_yield": None, **FROM,
        },
        {
            "trade_date": DAY, "exchange": "NSE", "index_code": "NIFTY50", "open": 1, "high": 3,
            "low": D("0.5"), "close": 2, "volume": 9, "turnover_inr": D("12.50"),
            "price_earnings": 22.5, "price_book": 3.6, "dividend_yield": 1.2, **FROM,
        },
    ]  # fmt: skip


def size(face: str, shares: int, mcap: str) -> SizeRow:
    return SizeRow(DAY, "X", "EQ", "X Limited", D(face), shares, D(5), D(mcap), 2)


def test_market_values_by_security() -> None:
    sizes = {8: size("10", 100, "500"), 3: size("2", 7, "35.5"), 5: size("1", 1, "5")}
    table = eq_size_table(sizes, {"HIGH": {3}, "LOW": [8, 99]}, ORIGIN)
    assert table.to_pylist() == [
        {
            "trade_date": DAY, "exchange": "NSE", "security_id": sid, "face_value": face,
            "shares": shares, "mcap_inr": mcap, "upper_band_hit": up, "lower_band_hit": down,
            **FROM,
        }
        for sid, face, shares, mcap, up, down in (
            (3, 2, 7, D("35.5"), True, False),
            (5, 1, 1, 5, False, False),
            (8, 10, 100, 500, False, True),
        )
    ]  # fmt: skip
    unknown = eq_size_table(sizes, None, Origin(None, None, SEEN)).to_pylist()
    assert {(r["upper_band_hit"], r["lower_band_hit"], r["published_at"]) for r in unknown} == {
        (None, None, None)
    }


def test_they_have_files_per_exchange_and_year(tmp_path: Path) -> None:
    level = IndexRow(DAY, "Nifty 50", None, None, None, D(2), *[None] * 5, line=2)
    catalog = LocalReleaseCatalog(tmp_path)
    with ReleaseBuilder(tmp_path, catalog, "daily", "x", clock=FixedClock(SEEN)) as builder:
        publish(builder, INDEX_EOD, index_eod_table({"NIFTY50": level}, ORIGIN))
        publish(builder, EQ_SIZE, eq_size_table({3: size("1", 1, "5")}, None, ORIGIN))
        release = builder.commit()
    assert [file.path for file in release.files] == [
        "canonical/eq_size/exchange=NSE/year=2026/part-1-0.parquet",
        "canonical/index_eod/exchange=NSE/year=2026/part-1-0.parquet",
    ]
    assert LakeReader(tmp_path).load("index_eod", 1, start=DAY, end=DAY).num_rows == 1
