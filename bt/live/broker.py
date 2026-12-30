"""What the broker says: Zerodha's own command line program, read only (README R21; P4-05).

`Kite CLI <https://zerodha.com/z-connect/business-updates/introducing-kite-cli>`_ is free and
answers with the JSON of Zerodha's API. The trader logs in with ``kite auth login``, which
lasts until about 06:00 the next morning; no password or token comes near this code. The
program can also trade. That is why its commands are fixed here and take nothing from
outside, and why ``tools/grep_gate.py`` refuses the words that would send an order.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal

from bt.common.errors import BTError
from bt.common.rules.models import Side
from bt.common.timeutil import IST
from bt.live.executions import Trade

Question = Literal["holdings", "positions", "trades"]
Ask = Callable[[Question], str]
COMMANDS: dict[Question, tuple[str, str]] = {
    "holdings": ("portfolio", "holdings"),
    "positions": ("portfolio", "positions"),
    "trades": ("orders", "trades"),
}


class BrokerError(BTError):
    """The broker did not answer, or not in the way it is documented."""


def ask_kite(what: Question) -> str:
    """The answer of one command, as JSON."""
    command = ["kite", "--json", *COMMANDS[what]]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)  # noqa: S603
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BrokerError(f"{' '.join(command)}: {error}") from error
    if done.returncode:
        raise BrokerError(f"{' '.join(command)}: {done.stderr.strip()}")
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
