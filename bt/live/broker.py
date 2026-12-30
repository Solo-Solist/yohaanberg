"""What the broker says: Zerodha's own command line program, read only (README R21; P4-05,
P4-09).

`Kite CLI <https://zerodha.com/z-connect/business-updates/introducing-kite-cli>`_ is free and
answers with the JSON of Zerodha's API. The trader logs in with ``kite auth login``, which
lasts until about 06:00 the next morning; no password or token comes near this code. The
program can also trade. That is why its commands are fixed here and take nothing from
outside but names of instruments, and why ``tools/grep_gate.py`` refuses the words that
would send an order.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from itertools import batched
from typing import Any, Literal, Protocol

from bt.common.errors import BTError
from bt.common.rules.models import Side
from bt.common.timeutil import IST
from bt.live.executions import Trade

Question = Literal["holdings", "positions", "trades", "quotes"]
COMMANDS: dict[Question, tuple[str, str]] = {
    "holdings": ("portfolio", "holdings"),
    "positions": ("portfolio", "positions"),
    "trades": ("orders", "trades"),
    "quotes": ("market", "quote"),
}
MOST_QUOTES = 500  # in one command
# With the exchange in front, a name cannot be an option of the program.
_NAME = re.compile(r"[A-Z]{3}:[A-Z0-9& -]+")


class Ask(Protocol):
    def __call__(self, what: Question, *names: str) -> str: ...


class BrokerError(BTError):
    """The broker did not answer, or not in the way it is documented."""


def ask_kite(what: Question, *names: str) -> str:
    """The answer of one command, as JSON. ``names``: of the quotes, like NSE:INFY."""
    if odd := [name for name in names if not _NAME.fullmatch(name)]:
        raise BrokerError(f"{odd[0]!r} is not the name of an instrument")
    command = ["kite", "--json", *COMMANDS[what]]
    try:
        done = subprocess.run(  # noqa: S603
            [*command, *names], capture_output=True, text=True, timeout=60
        )
    except subprocess.TimeoutExpired as error:
        raise BrokerError(f"{' '.join(command)}: no answer in a minute") from error
    except OSError as error:
        text = f"the program kite cannot be started on this machine: {error.strerror}"
        raise BrokerError(text) from error
    if done.returncode:  # with --json most errors are on standard output
        text = " ".join((done.stderr + done.stdout).split())
        raise BrokerError(f"{' '.join(command)}: {text}")
    return done.stdout


def held(holdings: str, positions: str) -> dict[str, int]:
    """Shares and futures in the account at this moment, by trading symbol.

    The holdings are what was carried overnight, in parts: free, sold today, not yet
    delivered, pledged, bought on margin. The net positions are all futures and what today's
    trades in shares add up to (https://kite.trade/docs/connect/v3/portfolio)."""
    total = Counter[str]()
    try:
        for row in json.loads(holdings):
            for part in (row, row.get("mtf") or {"quantity": 0, "used_quantity": 0}):
                total[row["tradingsymbol"]] += part["quantity"] + part["used_quantity"]
            total[row["tradingsymbol"]] += row["t1_quantity"] + row["collateral_quantity"]
        for row in json.loads(positions)["net"]:
            total[row["tradingsymbol"]] += row["quantity"]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise BrokerError(f"holdings or positions are not as documented: {error!r}") from error
    return {symbol: quantity for symbol, quantity in total.items() if quantity}


def _trade(row: dict[str, Any]) -> Trade:
    traded_at = dt.datetime.fromisoformat(row["fill_timestamp"]).replace(tzinfo=IST)
    return Trade(
        row["tradingsymbol"],
        Side(row["transaction_type"]),
        row["quantity"],
        Decimal(row["average_price"]),
        traded_at,
        f"{row['exchange']}-{traded_at:%Y-%m-%d}-{row['trade_id']}",
    )


def trades_of_today(trades: str) -> list[Trade]:
    """All trades of the account today (https://kite.trade/docs/connect/v3/orders)."""
    try:
        return [_trade(row) for row in json.loads(trades, parse_float=Decimal)]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise BrokerError(f"trades are not as documented: {error!r}") from error


@dataclass(frozen=True)
class Quote:
    price: Decimal  # of the last trade; of an index its level
    close: Decimal  # of the session before
    at: dt.datetime  # last change of price or order book
    traded_at: dt.datetime
    band: tuple[Decimal, Decimal] | None  # price band of the day
    token: int  # number of the instrument at the exchange


def _quote(row: dict[str, Any]) -> Quote:
    def when(text: str) -> dt.datetime:
        return dt.datetime.fromisoformat(text).replace(tzinfo=IST)

    low, high = row.get("lower_circuit_limit"), row.get("upper_circuit_limit")
    return Quote(
        Decimal(row["last_price"]),
        Decimal(row["ohlc"]["close"]),
        when(row["timestamp"]),
        when(row.get("last_trade_time") or row["timestamp"]),
        (Decimal(low), Decimal(high)) if low and high else None,
        row["instrument_token"] >> 8,  # the last byte is the exchange
    )


def quotes(ask: Ask, names: Iterable[str]) -> dict[str, Quote]:
    """By name, like ``NSE:INFY``. What the broker has no price for is missing
    (https://kite.trade/docs/connect/v3/market-quotes)."""
    found = dict[str, Quote]()
    for some in batched(sorted(names), MOST_QUOTES):
        answer = ask("quotes", *some)
        try:
            rows = json.loads(answer, parse_float=Decimal).items()
            found |= {name: _quote(row) for name, row in rows if row["last_price"]}
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise BrokerError(f"quotes are not as documented: {error!r}") from error
    return found
