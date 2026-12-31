"""What each form of the terminal does (ticket P4-12). Every one of them calls a function that
the jobs of the command line call too."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from bt.common.numbers import grouped
from bt.common.rules.models import Side
from bt.common.timeutil import ist_datetime
from bt.jobs.alarms import tell, to_trade
from bt.live import nav
from bt.live.alarms import Alarm, resume
from bt.live.broker import trades_of_today
from bt.live.chain import LOGS, verify_chain
from bt.live.executions import (
    Trade,
    adopt,
    import_trades,
    log_fill,
    override,
    read_tradebook,
    take_back,
)
from bt.live.reconcile import by_hand, compare
from bt.live.ticket_export import kite_baskets
from bt.terminal import data, text
from bt.terminal.text import InputError
from bt.terminal.views import Context

Typed = Mapping[str, str]


class Unsure(InputError):
    """It can be right, but is more often a slip: the trader has to confirm the numbers."""


@dataclass(frozen=True)
class Answer:
    """The page the browser goes to, or with ``shown`` the page as it is and that in it."""

    query: Mapping[str, str] = field(default_factory=dict)
    shown: Mapping[str, Any] | None = None


def _lock(at: Context, log: str) -> None:
    """Nobody else writes to ``log`` until this form is done (``live.chain_row``)."""
    at.conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [log])


def _once(at: Context, typed: Typed, log: Literal["live.money", "live.fills"]) -> None:
    """Refuses a second click: it finds that something was written down since its page was
    made."""
    _lock(at, log)
    if typed.get("written") != str(data.written(at.conn, at.book, log)):
        raise InputError(
            f"something was written down for {at.book} in the meantime: look whether this is "
            "there already. Nothing was added now"
        )


# ------------------------------------------------------------------------------- tickets


def _ticket(at: Context, typed: Typed) -> data.Row:
    """The ticket and its result, when nobody has written anything about it since the page was
    made."""
    _lock(at, "live.fills")
    query = f"""
        SELECT r.*, t.low, t.high, (t.instrument ->> 'lot')::int AS lot, {data.WRITTEN} AS written
          FROM live.ticket_results AS r JOIN live.tickets AS t USING (ticket_id)
         WHERE r.ticket_id = %s AND r.book = %s
    """  # noqa: S608
    ticket = typed.get("ticket", "")
    found = data.rows(at.conn, query, [ticket, at.book])
    if not found:
        raise InputError(f"there is no ticket {ticket!r} in {at.book}")
    [row] = found
    if typed.get("written") != str(row["written"]):
        raise InputError(
            f"something was written down for {row['symbol']} in the meantime: "
            f"{grouped(row['filled'])} of {grouped(row['quantity'])} are filled. "
            "Nothing was added now"
        )
    return row


def fill(at: Context, typed: Typed) -> Answer:
    row = _ticket(at, typed)
    quantity = text.whole(typed.get("quantity", ""), "the quantity")
    price = text.number(typed.get("price", ""), "the price")
    time = text.clock(typed.get("time", ""))
    if ist_datetime(row["session"], time) > at.now:
        raise InputError(f"{time:%H:%M} is still to come")
    left = row["quantity"] - row["filled"]
    doubts = []
    if not row["low"] <= price <= row["high"]:
        low, high = grouped(row["low"], 2), grouped(row["high"], 2)
        doubts.append(f"{grouped(price, 2)} is outside the limits, {low} to {high}")
    if quantity > left:
        doubts.append(f"{grouped(quantity)} are more than the {grouped(left)} left")
    if quantity % row["lot"]:
        doubts.append(f"{grouped(quantity)} are not whole lots of {grouped(row['lot'])}")
    if doubts and typed.get("sure") != f"{typed['quantity']} at {typed['price']}":
        raise Unsure(" and ".join(doubts))
    log_fill(at.conn, row["ticket_id"], quantity, price, time)
    return Answer({"session": str(row["session"]), "done": row["ticket_id"]})


def skip(at: Context, typed: Typed) -> Answer:
    row = _ticket(at, typed)
    override(at.conn, row["ticket_id"], text.words(typed.get("reason", ""), "the reason"))
    return Answer({"session": str(row["session"]), "done": row["ticket_id"]})


# -------------------------------------------------------------------------------- trades


def back(at: Context, typed: Typed) -> Answer:
    row = text.whole(typed.get("row", ""), "the row")
    mine = data.rows(
        at.conn, "SELECT source FROM live.trades WHERE seq = %s AND book = %s", [row, at.book]
    )
    if not mine:
        raise InputError("this trade is taken back already")
    if mine[0]["source"] == "tradebook":  # it would never come in again
        raise InputError(
            "this trade comes from the broker, so it was made. If the file was that of another "
            f"account: trades take-back {row} REASON"
        )
    take_back(at.conn, row, text.words(typed.get("note", ""), "the reason"))
    return Answer({"session": typed.get("session", ""), "back": str(row)})


def kite(at: Context, _: Typed) -> Answer:
    done = import_trades(at.conn, at.book, trades_of_today(at.ask("trades")))
    return Answer(shown={"imported": done})


def book(at: Context, typed: Typed) -> Answer:
    done = import_trades(at.conn, at.book, read_tradebook(typed.get("file", "")))
    return Answer(shown={"imported": done})


def take_in(at: Context, typed: Typed) -> Answer:
    """The trades of today that have no ticket."""
    note = text.words(typed.get("note", ""), "the reason")
    done = import_trades(at.conn, at.book, trades_of_today(at.ask("trades")))
    if not done.no_ticket:
        out = ", ".join(f"{t.side} {grouped(t.quantity)} {t.symbol}" for t in done.taken_back)
        raise InputError(
            f"{out} was taken out of the book with trades take-back and cannot come in again: "
            "compare by hand today, and enter it on POS tomorrow"
            if out
            else "every trade of today is in the book"
        )
    adopt(at.conn, at.book, done.no_ticket, note)
    return reconcile(at, typed)


def adjust(at: Context, typed: Typed) -> Answer:
    """Shares of a corporate action or a first balance; below zero they go out."""
    symbol = text.words(typed.get("symbol", ""), "the symbol").upper()
    size = typed.get("quantity", "").strip().replace("\N{MINUS SIGN}", "-")
    side = Side.SELL if size.startswith("-") else Side.BUY
    quantity = text.whole(size.lstrip("-+"), "the number of shares")
    price = typed.get("price", "").strip()
    paid = Decimal(0) if price in ("", "0") else text.number(price, "the price")
    note = text.words(typed.get("note", ""), "the reason")
    trade = Trade(symbol, side, quantity, paid, ist_datetime(at.day, dt.time()))
    _once(at, typed, "live.fills")
    adopt(at.conn, at.book, [trade], note)
    return Answer({"added": symbol})


# -------------------------------------------------------------------------------- broker


def reconcile(at: Context, _: Typed) -> Answer:
    compare(at.conn, at.book, at.day, at.ask)
    return Answer({"compared": "yes"})


def agree(at: Context, typed: Typed) -> Answer:
    by_hand(at.conn, at.book, text.words(typed.get("note", ""), "what you compared"))
    return Answer({"compared": "yes"})


# --------------------------------------------------------------------------- money, stops


def money(at: Context, typed: Typed) -> Answer:
    amount = text.number(typed.get("amount", ""), "the amount")
    kind, note = typed.get("kind", ""), text.words(typed.get("note", ""), "the note")
    if kind not in ("in", "out", "income"):
        raise InputError("say whether the money came in, went out or is a dividend")
    _once(at, typed, "live.money")
    nav.pay_in(
        at.conn, at.book, -amount if kind == "out" else amount, note, income=kind == "income"
    )
    return Answer({"paid": "yes"})


def stop(at: Context, typed: Typed) -> Answer:
    note = text.words(typed.get("note", ""), "the reason")
    alarm = Alarm("K5", "by hand", note, "everything")
    tell(at.conn, at.book, at.now, None, [alarm], at.desk, at.send)
    return Answer({"stopped": "yes"})


def go_on(at: Context, typed: Typed) -> Answer:
    resume(at.conn, at.book, text.words(typed.get("note", ""), "the reason"))
    return Answer({"stopped": "no"})


def left(at: Context, typed: Typed) -> Answer:
    """The trades that are left to cut or close the book."""
    everything = typed.get("all") == "yes"
    way = to_trade(at.conn, at.book, at.now, at.ask, at.desk, close_all=everything)
    baskets = len(kite_baskets(way))
    return Answer(shown={"left": way, "everything": everything, "baskets": baskets})


def logs(at: Context, _: Typed) -> Answer:
    return Answer(shown={"chains": [verify_chain(at.conn, log) for log in LOGS]})


FORMS: Mapping[tuple[str, str], Callable[[Context, Typed], Answer]] = {
    ("TKT", "fill"): fill,
    ("TKT", "skip"): skip,
    ("EXEC", "back"): back,
    ("EXEC", "kite"): kite,
    ("EXEC", "file"): book,
    ("POS", "adjust"): adjust,
    ("PNL", "money"): money,
    ("RISK", "stop"): stop,
    ("RISK", "resume"): go_on,
    ("RISK", "left"): left,
    ("RECON", "compare"): reconcile,
    ("RECON", "agree"): agree,
    ("RECON", "adopt"): take_in,
    ("HLTH", "logs"): logs,
}
