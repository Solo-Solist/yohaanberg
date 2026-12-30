"""P4-05: the answers of Zerodha's command line program."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from bt.common.rules.models import Side
from bt.common.timeutil import IST
from bt.live.broker import COMMANDS, BrokerError, ask_kite, held, trades_of_today
from bt.live.executions import Trade, read_tradebook
from tests.unit.live.test_executions import FUTURE, HEAD, SHARE


def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    kite = tmp_path / "kite"
    kite.write_text(f"#!/bin/sh\n{body}\n")
    kite.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_only_these_commands_are_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program(tmp_path, monkeypatch, 'echo "$@"')
    assert {what: ask_kite(what) for what in COMMANDS} == {
        "holdings": "--json portfolio holdings\n",
        "positions": "--json portfolio positions\n",
        "trades": "--json orders trades\n",
    }


def test_no_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program(tmp_path, monkeypatch, "echo half an answer; echo 'log in again' >&2; exit 1")
    with pytest.raises(BrokerError, match=r"^kite --json orders trades: log in again$"):
        ask_kite("trades")
    monkeypatch.setenv("PATH", "/nowhere")
    with pytest.raises(BrokerError, match=r"kite --json orders trades: .*No such file"):
        ask_kite("trades")


def holding(symbol: str, **parts: Any) -> dict[str, Any]:
    names = ("quantity", "used_quantity", "t1_quantity", "collateral_quantity")
    return {"tradingsymbol": symbol, "exchange": "BSE"} | dict.fromkeys(names, 0) | parts


def test_what_is_held() -> None:
    free = {"mtf": {"quantity": 0, "used_quantity": 0}}
    holdings = [
        holding("CARRIED", quantity=100, **free),
        holding("SOLD_PART", quantity=60, used_quantity=40),
        holding("SOLD_AND_BOUGHT", quantity=60, used_quantity=40),
        holding("SOLD_ALL", quantity=0, used_quantity=50),
        # https://forum.kite.trade/t/14512: 30 shares, half of them not delivered yet
        holding("NEW", quantity=15, t1_quantity=15),
        holding("PLEDGED", quantity=5, collateral_quantity=200),
        holding("MARGIN", quantity=1, mtf={"quantity": 6, "used_quantity": 4}),
    ]
    net = {
        "SOLD_PART": -40, "SOLD_AND_BOUGHT": 30 - 40, "SOLD_ALL": -50, "MARGIN": -4,
        "BOUGHT": 25, "INFY26JUNFUT": -400, "CLOSED26JUNFUT": 0,
    }  # fmt: skip
    rows = [{"tradingsymbol": symbol, "quantity": quantity} for symbol, quantity in net.items()]
    rows.append({"tradingsymbol": "INFY26JUNFUT", "quantity": 1200})  # another product
    positions = {"net": rows, "day": [{"tradingsymbol": "BOUGHT", "quantity": 7}]}
    assert held(json.dumps(holdings), json.dumps(positions)) == {
        "CARRIED": 100, "SOLD_PART": 60, "SOLD_AND_BOUGHT": 90, "NEW": 30, "PLEDGED": 205,
        "MARGIN": 7, "BOUGHT": 25, "INFY26JUNFUT": 800,
    }  # fmt: skip
    assert held("[]", '{"net": [], "day": []}') == {}


@pytest.mark.parametrize(
    ("holdings", "positions"),
    [
        ("", '{"net": []}'),
        ("null", '{"net": []}'),
        ('{"status": "error"}', '{"net": []}'),
        ('[{"tradingsymbol": "INFY", "quantity": 1, "used_quantity": 0}]', '{"net": []}'),
        ("[]", "[]"),
        ("[]", '{"day": []}'),
        ("[]", '{"net": [{"tradingsymbol": "INFY", "quantity": null}]}'),
    ],
)
def test_an_answer_that_is_not_understood(holdings: str, positions: str) -> None:
    with pytest.raises(BrokerError, match="holdings or positions are not as documented"):
        held(holdings, positions)


TRADE = {
    "trade_id": "71", "order_id": "260602000000001", "exchange": "NSE", "tradingsymbol": "M&M",
    "instrument_token": 519937, "product": "CNC", "average_price": 2984.55, "quantity": 15001,
    "transaction_type": "SELL", "exchange_order_id": "1100000000000001",
    "fill_timestamp": "2026-06-02 09:21:07", "order_timestamp": "09:21:07",
    "exchange_timestamp": "2026-06-02 09:21:07",
}  # fmt: skip


def test_the_trades_of_today() -> None:
    future = TRADE | {
        "exchange": "NFO", "tradingsymbol": "INFY26JUNFUT", "average_price": 1500.05,
        "quantity": 400, "transaction_type": "BUY", "fill_timestamp": "2026-06-02 14:31:59",
    }  # fmt: skip
    trades = trades_of_today(json.dumps([TRADE, future]))
    at = dt.datetime(2026, 6, 2, 9, 21, 7, tzinfo=IST)
    assert trades[0] == Trade("M&M", Side.SELL, 15001, D("2984.55"), at, "NSE-2026-06-02-71")
    # the same trades in the tradebook of a later day are not recorded a second time
    assert trades == read_tradebook("\n".join((HEAD, SHARE, FUTURE)))
    assert trades_of_today("[]") == []


@pytest.mark.parametrize(
    "change",
    [{"transaction_type": "sold"}, {"fill_timestamp": "09:21:07"}, {"average_price": None}],
)
def test_trades_that_are_not_understood(change: dict[str, Any]) -> None:
    with pytest.raises(BrokerError, match="trades are not as documented"):
        trades_of_today(json.dumps([TRADE | change]))
    with pytest.raises(BrokerError, match="KeyError"):
        trades_of_today(json.dumps([{"trade_id": "71"}]))
