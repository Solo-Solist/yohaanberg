"""Clean sessions for the data-quality tests; each test injects one bad row."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pyarrow as pa

from bt.data.quality.config import DqConfig, load_dq
from bt.data.store.canonical import EQ_EOD_SCHEMA, FO_EOD_SCHEMA
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import INGESTED, row

D = Decimal
CONFIG: DqConfig = load_dq(CONFIG_DIR)
PREV, DAY = dt.date(2024, 3, 5), dt.date(2024, 3, 6)
EXPIRY = dt.date(2024, 3, 28)


def eq_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=EQ_EOD_SCHEMA)


def eq_row(day: dt.date, security_id: int, close: str, prev_close: str | None = None, **more: Any):
    """A row whose open, high and low bracket the close; ``more`` overrides any column."""
    options = {k: more.pop(k) for k in ("exchange", "series", "volume") if k in more}
    base = row(day, security_id, close, prev_close, **options)
    price = D(close)
    base.update(open=price - 1, high=price + 2, low=price - 2)
    base.update(more)
    return base


def clean_previous() -> list[dict[str, Any]]:
    return [eq_row(PREV, sid, close) for sid, close in ((1, "100.00"), (2, "200.00"), (3, "50.00"))]


def clean_day() -> list[dict[str, Any]]:
    return [
        eq_row(DAY, 1, "101.00", "100.00", deliv_qty=400, deliv_pct=40.0),
        eq_row(DAY, 2, "198.00", "200.00", deliv_qty=1000, deliv_pct=100.0),
        eq_row(DAY, 3, "50.50", "50.00"),
        eq_row(DAY, 1, "101.20", "100.10", exchange="BSE", series="A"),
    ]


def fo_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=FO_EOD_SCHEMA)


def fo_row(
    contract_id: int,
    instrument_type: str,
    close: str,
    *,
    day: dt.date = DAY,
    underlying: str = "NIFTY",
    expiry: dt.date = EXPIRY,
    strike: str | None = None,
    option_type: str | None = None,
    underlying_price: str | None = "22000.00",
    oi: int = 1000,
    oi_change: int = 0,
    contracts: int | None = 10,
) -> dict[str, Any]:
    price = D(close)
    return {
        "trade_date": day,
        "exchange": "NSE",
        "contract_id": contract_id,
        "underlying_security_id": None,
        "underlying_symbol": underlying,
        "instrument_type": instrument_type,
        "expiry_date": expiry,
        "strike": None if strike is None else D(strike),
        "option_type": option_type,
        "open": price,
        "high": price,
        "low": price,
        "close": price,
        "settle_price": price,
        "underlying_price": None if underlying_price is None else D(underlying_price),
        "contracts": contracts,
        "quantity": 500,
        "lot_size": 50,
        "turnover_inr": D("1.00"),
        "oi": oi,
        "oi_change": oi_change,
        "exch_token": None,
        "source_format": "TEST",
        "source_doc_id": None,
        "published_at": None,
        "ingested_at": INGESTED,
    }


def clean_fo_previous() -> list[dict[str, Any]]:
    return [
        fo_row(1, "FUTIDX", "22050.00", day=PREV, oi=900),
        fo_row(2, "OPTIDX", "300.00", day=PREV, strike="22000", option_type="CE", oi=500),
    ]


def clean_fo_day() -> list[dict[str, Any]]:
    """Nifty near-month future at 22100 with an at-the-money pair that satisfies parity."""
    return [
        fo_row(1, "FUTIDX", "22100.00", oi=1000, oi_change=100),
        fo_row(2, "OPTIDX", "330.00", strike="22100", option_type="CE", oi=600, oi_change=100),
        fo_row(3, "OPTIDX", "330.00", strike="22100", option_type="PE"),
        fo_row(4, "OPTIDX", "900.00", strike="21500", option_type="CE"),
        fo_row(5, "OPTIDX", "310.00", strike="21500", option_type="PE"),
        fo_row(6, "FUTSTK", "1010.00", underlying="INFY", underlying_price="1000.00"),
    ]
