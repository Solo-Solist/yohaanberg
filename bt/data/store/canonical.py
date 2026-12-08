"""Canonical ``eq_eod`` table (spec 02 s5.2): schema and the builder from parsed rows.

Partitioned release files are written by the release step (P1-19); this module fixes the
column types so every producer and reader agrees on them.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bt.common.timeutil import to_utc
from bt.data.master.attach import AttachedRow
from bt.data.parsers.cm_bhavcopy import CmFormat
from bt.data.parsers.cm_delivery import DeliveryRow

_PRICE = pa.decimal128(18, 4)
_TS = pa.timestamp("us", tz="UTC")

EQ_EOD_SCHEMA = pa.schema(
    [
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("exchange", pa.string(), nullable=False),
        pa.field("security_id", pa.int64(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("series", pa.string(), nullable=False),
        pa.field("isin", pa.string()),
        pa.field("open", _PRICE, nullable=False),
        pa.field("high", _PRICE, nullable=False),
        pa.field("low", _PRICE, nullable=False),
        pa.field("close", _PRICE, nullable=False),
        pa.field("last", _PRICE),
        pa.field("prev_close", _PRICE, nullable=False),
        pa.field("vwap", _PRICE),  # from sec_bhavdata_full (P1-06)
        pa.field("volume", pa.int64(), nullable=False),
        pa.field("turnover_inr", pa.decimal128(24, 2), nullable=False),
        pa.field("trades", pa.int64()),
        pa.field("deliv_qty", pa.int64()),  # P1-06
        pa.field("deliv_pct", pa.float64()),  # P1-06
        pa.field("source_format", pa.string(), nullable=False),
        pa.field("source_doc_id", pa.int64()),
        pa.field("published_at", _TS),
        pa.field("ingested_at", _TS, nullable=False),
    ]
)

PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 6


def eq_eod_table(
    rows: Sequence[AttachedRow],
    *,
    source_format: CmFormat,
    source_doc_id: int | None,
    published_at: dt.datetime | None,
    ingested_at: dt.datetime,
    delivery: Mapping[tuple[str, str], DeliveryRow] | None = None,
) -> pa.Table:
    """Rows sorted by ``(security_id, trade_date, series)`` in the canonical schema.

    ``delivery`` (the same session's ``sec_bhavdata_full`` rows by ``(symbol, series)``)
    fills ``vwap``, ``deliv_qty`` and ``deliv_pct``; rows it does not cover stay null.
    """
    ordered = sorted(rows, key=lambda a: (a.security_id, a.row.trade_date, a.row.series))
    count = len(ordered)
    extra = [(delivery or {}).get(a.row.key) for a in ordered]
    for attached, more in zip(ordered, extra, strict=True):
        if more is not None and more.trade_date != attached.row.trade_date:
            raise ValueError(
                f"delivery row for {attached.row.key} is dated {more.trade_date}, "
                f"not {attached.row.trade_date}"
            )
    published = to_utc(published_at) if published_at else None
    columns = {
        "trade_date": [a.row.trade_date for a in ordered],
        "exchange": [a.row.exchange for a in ordered],
        "security_id": [a.security_id for a in ordered],
        "symbol": [a.row.symbol for a in ordered],
        "series": [a.row.series for a in ordered],
        "isin": [a.row.isin for a in ordered],
        "open": [a.row.open for a in ordered],
        "high": [a.row.high for a in ordered],
        "low": [a.row.low for a in ordered],
        "close": [a.row.close for a in ordered],
        "last": [a.row.last for a in ordered],
        "prev_close": [a.row.prev_close for a in ordered],
        "vwap": [d.vwap if d else None for d in extra],
        "volume": [a.row.volume for a in ordered],
        "turnover_inr": [a.row.turnover_inr for a in ordered],
        "trades": [a.row.trades for a in ordered],
        "deliv_qty": [d.deliv_qty if d else None for d in extra],
        "deliv_pct": [float(d.deliv_pct) if d and d.deliv_pct is not None else None for d in extra],
        "source_format": [source_format.value] * count,
        "source_doc_id": [source_doc_id] * count,
        "published_at": [published] * count,
        "ingested_at": [to_utc(ingested_at)] * count,
    }
    return pa.Table.from_pydict(columns, schema=EQ_EOD_SCHEMA)


def write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
        use_dictionary=["symbol", "series", "exchange", "source_format"],
    )
