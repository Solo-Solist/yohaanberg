"""Small ``eq_eod`` tables and corporate-action events for the adjustment tests."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pyarrow as pa

from bt.common.timeutil import IST, UTC
from bt.data.adjust.config import AdjustmentConfig, load_adjustment
from bt.data.adjust.engine import Event
from bt.data.corpactions.store import CaRecord
from bt.data.corpactions.subject import CaType
from bt.data.store.canonical import EQ_EOD_SCHEMA
from tests.conftest import CONFIG_DIR

D = Decimal
CONFIG: AdjustmentConfig = load_adjustment(CONFIG_DIR)
INGESTED = dt.datetime(2026, 12, 8, 6, 0, tzinfo=UTC)

# Reliance around the Jio Financial demerger: 2841.85 is the close of 2023-07-19 and
# 2580.00 the price discovered in the special pre-open session of 2023-07-20 (ADR 0025).
# The other closes are placeholders.
RIL = 103
RIL_EX = dt.date(2023, 7, 20)
RIL_CUM_CLOSE, RIL_DISCOVERED = D("2841.85"), D("2580.00")
RIL_PREOPEN_DONE = dt.datetime(2023, 7, 20, 10, 0, tzinfo=IST)


def row(
    day: dt.date,
    security_id: int,
    close: str | Decimal,
    prev_close: str | Decimal | None = None,
    *,
    exchange: str = "NSE",
    series: str = "EQ",
    volume: int = 1000,
    opened: str | None = None,
) -> dict[str, Any]:
    price = D(close)
    return {
        "trade_date": day,
        "exchange": exchange,
        "security_id": security_id,
        "symbol": f"S{security_id}",
        "series": series,
        "isin": None,
        "open": D(opened or price),
        "high": price,
        "low": price,
        "close": price,
        "last": None,
        "prev_close": D(prev_close) if prev_close is not None else price,
        "vwap": None,
        "volume": volume,
        "turnover_inr": (price * volume).quantize(D("0.01")),
        "trades": None,
        "deliv_qty": None,
        "deliv_pct": None,
        "source_format": "TEST",
        "source_doc_id": None,
        "published_at": None,
        "ingested_at": INGESTED,
    }


def eod(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=EQ_EOD_SCHEMA)


def closes(
    security_id: int, start: dt.date, prices: list[str], **options: Any
) -> list[dict[str, Any]]:
    """Consecutive calendar days from ``start``, one close each."""
    return [
        row(start + dt.timedelta(days=i), security_id, price, **options)
        for i, price in enumerate(prices)
    ]


def event(
    security_id: int,
    ca_type: CaType,
    ex_date: dt.date,
    *,
    r: str | Decimal | None = None,
    m: str | Decimal | None = None,
    cash: str | None = None,
    status: str = "auto",
    published_at: dt.datetime | None = None,
) -> Event:
    return Event(
        security_id=security_id,
        ca_type=ca_type,
        ex_date=ex_date,
        published_at=published_at
        or dt.datetime.combine(ex_date - dt.timedelta(days=7), dt.time(12), tzinfo=IST),
        status=status,
        price_factor=None if r is None else D(r),
        share_factor=None if m is None else D(m),
        cash_per_share=None if cash is None else D(cash),
    )


def record(
    security_id: int, ca_type: CaType, ex_date: dt.date, status: str = "auto", **fields: Any
) -> CaRecord:
    return CaRecord(
        security_id=security_id,
        ca_type=ca_type,
        ex_date=ex_date,
        factor_status=status,
        exchange="NSE",
        published_at=dt.datetime.combine(ex_date - dt.timedelta(days=7), dt.time(12), tzinfo=IST),
        published_basis="BROADCAST",
        **fields,
    )


def end_of_day(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(23, 59), tzinfo=IST)
