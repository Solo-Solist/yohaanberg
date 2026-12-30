"""P4-07: reading Zerodha's tradebook."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal as D

import pytest

from bt.common.rules.models import Side
from bt.common.timeutil import IST
from bt.live.executions import ExecutionError, Trade, read_tradebook

HEAD = (
    "symbol,isin,trade_date,exchange,segment,series,trade_type,auction,quantity,price,"
    "trade_id,order_id,order_execution_time"
)
SHARE = (
    "M&M,INE101A01026,2026-06-02,NSE,EQ,EQ,sell,false,15001,2984.55,71,1100000000000001,"
    "2026-06-02T09:21:07"
)
FUTURE = (
    "INFY26JUNFUT,,2026-06-02,NSE,FO,,buy,false,400.000,1500.05,71,1100000000000002,"
    "2026-06-02T14:31:59"
)


def test_a_tradebook_is_read() -> None:
    assert read_tradebook("\n".join((HEAD, SHARE, FUTURE)) + "\n") == [
        Trade(
            "M&M", Side.SELL, 15001, D("2984.55"),
            dt.datetime(2026, 6, 2, 9, 21, 7, tzinfo=IST), "NSE-2026-06-02-71",
        ),
        Trade(
            "INFY26JUNFUT", Side.BUY, 400, D("1500.05"),
            dt.datetime(2026, 6, 2, 14, 31, 59, tzinfo=IST), "NFO-2026-06-02-71",
        ),
    ]  # fmt: skip
    assert read_tradebook("\n".join((HEAD, FUTURE.replace("NSE", "NFO")))) == read_tradebook(
        "\n".join((HEAD, FUTURE))
    )
    # other columns and another order of them do not matter
    names = (
        "trade_id,price,quantity,trade_type,segment,exchange,trade_date,symbol,order_execution_time"
    )
    row = "71,2984.55,15001,sell,EQ,NSE,2026-06-02,M&M,2026-06-02T09:21:07"
    assert read_tradebook(f"{names}\n{row}\n") == read_tradebook(f"{HEAD}\n{SHARE}\n")
    assert read_tradebook(HEAD + "\n") == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("sell", "sold"), "line 3 of the tradebook: 'SOLD' is not a valid Side"),
        (("15001", "0"), "line 3 of the tradebook: quantity 0"),
        (("15001", "15001.5"), "line 3 of the tradebook: quantity 15001.5"),
        (("15001", ""), "line 3"),
        (("2984.55", "2,984.55"), "line 3"),
        # a date in another format could be read the wrong way round
        (("2026-06-02,NSE", "02-06-2026,NSE"), "line 3 of the tradebook: Invalid isoformat"),
        (("2026-06-02,NSE", "2026-06-03,NSE"), "order_execution_time is not on trade_date"),
        (("09:21:07", "09:21:07+00:00"), "order_execution_time is not on trade_date"),
        ((",71,1100000000000001,2026-06-02T09:21:07", ""), "line 3"),
        (("M&M", "M&M"), "the tradebook has trade NSE-2026-06-02-71 twice"),
    ],
)
def test_nothing_is_read_from_a_file_that_is_not_understood(
    change: tuple[str, str], message: str
) -> None:
    text = "\n".join((HEAD, SHARE, SHARE.replace(*change)))
    with pytest.raises(ExecutionError, match=message):
        read_tradebook(text)


def test_a_file_without_a_column() -> None:
    with pytest.raises(ExecutionError, match="no column price, trade_id"):
        read_tradebook(HEAD.replace("price,trade_id,", "") + "\n")
    with pytest.raises(ExecutionError, match="no column exchange, order_execution_time"):
        read_tradebook("")


@pytest.mark.parametrize("text", ["PK\3\4\0\r\0\n", f"{HEAD}\n{'x' * 200_000}\n"])
def test_an_excel_file(text: str) -> None:
    with pytest.raises(ExecutionError, match=r"^the tradebook is not a CSV file: "):
        read_tradebook(text)
