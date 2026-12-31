"""P4-05: the answers of Zerodha's command line program."""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from bt.common.rules.models import Side
from bt.common.timeutil import IST
from bt.live.broker import (
    COMMANDS,
    BrokerError,
    Question,
    Quote,
    ask_kite,
    held,
    quotes,
    trades_of_today,
)
from bt.live.executions import Trade, read_tradebook
from tests.unit.live.test_executions import FUTURE, HEAD, SHARE


def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    kite = tmp_path / "kite"
    kite.write_text(f"#!/bin/sh\n{body}\n")
    kite.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_only_these_commands_are_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program(tmp_path, monkeypatch, "printf '%s|' \"$@\"")
    assert {what: ask_kite(what) for what in COMMANDS} == {
        "holdings": "--json|portfolio|holdings|",
        "positions": "--json|portfolio|positions|",
        "trades": "--json|orders|trades|",
        "quotes": "--json|market|quote|",
    }
    names = ("NSE:M&M", "NFO:BAJAJ-AUTO26JUNFUT", "NSE:INDIA VIX")
    assert ask_kite("quotes", *names) == f"--json|market|quote|{'|'.join(names)}|"
    for odd in ("--help", "INFY", "nse:INFY", "NSE:", "NSE:INFY\n", "NSE:$HOME", ""):
        with pytest.raises(BrokerError, match="is not the name of an instrument"):
            ask_kite("quotes", "NSE:INFY", odd)


def test_no_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # with --json the program writes most errors to standard output
    program(tmp_path, monkeypatch, "echo '{\"error\":'; echo '\"log in\"}'; echo old >&2; exit 1")
    text = 'kite --json orders trades: old {"error": "log in"}'
    with pytest.raises(BrokerError, match=f"^{re.escape(text)}$"):
        ask_kite("trades")
    monkeypatch.setenv("PATH", "/nowhere")
    with pytest.raises(BrokerError, match="cannot be started on this machine: No such file"):
        ask_kite("trades")

    def asleep(*_: object, timeout: float, **__: object) -> None:
        raise subprocess.TimeoutExpired("kite", timeout)

    monkeypatch.setattr(subprocess, "run", asleep)
    with pytest.raises(BrokerError, match=r"^kite --json market quote: no answer in a minute$"):
        ask_kite("quotes", "NSE:INFY")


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


# https://kite.trade/docs/connect/v3/market-quotes
QUOTE = {
    "instrument_token": 408065, "timestamp": "2026-06-02 10:15:31",
    "last_trade_time": "2026-06-02 10:15:30", "last_price": 1412.95, "last_quantity": 5,
    "average_price": 1412.47, "volume": 7360198, "oi": 0,
    "ohlc": {"open": 1396, "high": 1421.75, "low": 1395.55, "close": 1389.65},
    "lower_circuit_limit": 1250.7, "upper_circuit_limit": 1528.6, "depth": {"buy": [], "sell": []},
}  # fmt: skip
# an index is not traded and has no price band
INDEX = {
    "instrument_token": 264969, "timestamp": "2026-06-02 10:15:29", "last_price": 14.5,
    "ohlc": {"open": 10, "high": 14.5, "low": 10, "close": 10},
}  # fmt: skip


def test_quotes() -> None:
    asked = []
    answer = {
        "NSE:INFY": QUOTE,
        "NSE:INDIA VIX": INDEX,
        "NSE:ZERO": QUOTE | {"last_price": 0},
        "NSE:NEW": QUOTE | {"lower_circuit_limit": 0, "upper_circuit_limit": 0},
        "NSE:NEVER": QUOTE | {"last_trade_time": None},
    }

    def ask(what: Question, *names: str) -> str:
        asked.append((what, names))
        return json.dumps(answer)

    def at(second: int) -> dt.datetime:
        return dt.datetime(2026, 6, 2, 10, 15, second, tzinfo=IST)

    infy = Quote(D("1412.95"), D("1389.65"), at(31), at(30), (D("1250.7"), D("1528.6")), 1594)
    assert quotes(ask, {*answer, "NSE:GONE"}) == {
        "NSE:INFY": infy,
        "NSE:INDIA VIX": Quote(D("14.5"), D(10), at(29), at(29), None, 1035),
        "NSE:NEW": replace(infy, band=None),
        "NSE:NEVER": replace(infy, traded_at=at(31)),
    }
    assert asked == [("quotes", tuple(sorted([*answer, "NSE:GONE"])))]


def test_many_quotes() -> None:
    asked = []

    def ask(_: Question, *names: str) -> str:
        asked.append(len(names))
        return json.dumps(dict.fromkeys(names, QUOTE))

    names = [f"NSE:N{i}" for i in range(1001)]
    assert quotes(ask, names).keys() == set(names)
    assert asked == [500, 500, 1]  # Kite answers no more at once
    assert quotes(ask, []) == {}
    assert len(asked) == 3


@pytest.mark.parametrize(
    "answer", ["", "null", "[]", '{"NSE:INFY": null}', '{"NSE:INFY": {"last_price": 1412.95}}']
)
def test_quotes_that_are_not_understood(answer: str) -> None:
    with pytest.raises(BrokerError, match="quotes are not as documented"):
        quotes(lambda *_: answer, ["NSE:INFY"])
