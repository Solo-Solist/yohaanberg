"""Canonical ``eq_eod`` and ``fo_eod`` tables (spec 02 s5.2): schemas and builders.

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
from bt.data.parsers.fo_bhavcopy import ContractKey, FoEodRow, FoFormat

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

FO_EOD_SCHEMA = pa.schema(
    [
        pa.field("trade_date", pa.date32(), nullable=False),
        pa.field("exchange", pa.string(), nullable=False),
        pa.field("contract_id", pa.int64(), nullable=False),
        pa.field("underlying_security_id", pa.int64()),  # null for index underlyings
        pa.field("underlying_symbol", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
        pa.field("expiry_date", pa.date32(), nullable=False),
        pa.field("strike", _PRICE),
        pa.field("option_type", pa.string()),
        pa.field("open", _PRICE, nullable=False),
        pa.field("high", _PRICE, nullable=False),
        pa.field("low", _PRICE, nullable=False),
        pa.field("close", _PRICE, nullable=False),
        pa.field("settle_price", _PRICE, nullable=False),
        pa.field("underlying_price", _PRICE),
        pa.field("contracts", pa.int64()),
        pa.field("quantity", pa.int64()),
        pa.field("lot_size", pa.int32()),
        pa.field("turnover_inr", pa.decimal128(24, 2), nullable=False),
        pa.field("oi", pa.int64(), nullable=False),
        pa.field("oi_change", pa.int64(), nullable=False),
        pa.field("exch_token", pa.int64()),
        pa.field("source_format", pa.string(), nullable=False),
        pa.field("source_doc_id", pa.int64()),
        pa.field("published_at", _TS),
        pa.field("ingested_at", _TS, nullable=False),
    ]
)

PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 6
_DICTIONARY_COLUMNS = (
    "symbol", "series", "exchange", "source_format", "underlying_symbol", "instrument_type",
    "option_type",
)  # fmt: skip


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


def fo_eod_table(
    rows: Sequence[FoEodRow],
    contract_ids: Mapping[ContractKey, int],
    *,
    source_format: FoFormat,
    source_doc_id: int | None,
    published_at: dt.datetime | None,
    ingested_at: dt.datetime,
    underlying_security_ids: Mapping[str, int] | None = None,
) -> pa.Table:
    """Rows sorted by ``(contract_id, trade_date)`` in the canonical schema.

    ``contract_ids`` is what ``FoContractMaster.ingest_day`` returned for the same rows;
    a row without an id is an error, never a silent drop.
    """
    missing = [row.key for row in rows if row.key not in contract_ids]
    if missing:
        raise ValueError(f"{len(missing)} rows without a contract_id, first: {missing[0]}")
    ordered = sorted(rows, key=lambda r: (contract_ids[r.key], r.trade_date))
    count = len(ordered)
    underlying = underlying_security_ids or {}
    published = to_utc(published_at) if published_at else None
    columns = {
        "trade_date": [r.trade_date for r in ordered],
        "exchange": [r.exchange for r in ordered],
        "contract_id": [contract_ids[r.key] for r in ordered],
        "underlying_security_id": [underlying.get(r.underlying_symbol) for r in ordered],
        "underlying_symbol": [r.underlying_symbol for r in ordered],
        "instrument_type": [r.instrument_type for r in ordered],
        "expiry_date": [r.expiry_date for r in ordered],
        "strike": [r.strike for r in ordered],
        "option_type": [r.option_type for r in ordered],
        "open": [r.open for r in ordered],
        "high": [r.high for r in ordered],
        "low": [r.low for r in ordered],
        "close": [r.close for r in ordered],
        "settle_price": [r.settle_price for r in ordered],
        "underlying_price": [r.underlying_price for r in ordered],
        "contracts": [r.contracts for r in ordered],
        "quantity": [r.quantity for r in ordered],
        "lot_size": [r.lot_size for r in ordered],
        "turnover_inr": [r.turnover_inr for r in ordered],
        "oi": [r.oi for r in ordered],
        "oi_change": [r.oi_change for r in ordered],
        "exch_token": [r.exch_token for r in ordered],
        "source_format": [source_format.value] * count,
        "source_doc_id": [source_doc_id] * count,
        "published_at": [published] * count,
        "ingested_at": [to_utc(ingested_at)] * count,
    }
    return pa.Table.from_pydict(columns, schema=FO_EOD_SCHEMA)


def write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
        use_dictionary=[name for name in _DICTIONARY_COLUMNS if name in table.column_names],
    )
