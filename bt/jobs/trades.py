"""The trader's log of the tickets, and the check at the end of the day (ticket P4-07).

    python -m bt.jobs.trades fill E1-20260602-1-03 5000 1000.20 14:52
    python -m bt.jobs.trades override E1-20260602-1-04 "results tomorrow"
    python -m bt.jobs.trades import E1
    python -m bt.jobs.trades import E1 --file tradebook.csv
    python -m bt.jobs.trades adopt E1 "bought from the phone"
    python -m bt.jobs.trades adjust E1 INFY 100 0 "bonus 1:1"
    python -m bt.jobs.trades take-back 17 "wrong quantity"
    python -m bt.jobs.trades day

``fill`` takes the average price and the time of the last fill. ``import`` asks Kite for
the trades of today, or reads the tradebook of Zerodha's Console for earlier days, and names
the trades that have no ticket; ``adopt`` takes those into the book (``--file`` works there
too). ``adjust`` is for the first balance and for corporate actions; a
quantity below zero takes shares out. ``day`` prints what became of the tickets of today
and sends a P2 alert, with exit code 1, when one of them has no result yet.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging
from bt.common.numbers import grouped
from bt.common.rules.models import Side
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date, ist_datetime
from bt.live.broker import Ask, ask_kite, trades_of_today
from bt.live.chain import Connection
from bt.live.executions import (
    Trade,
    adopt,
    import_trades,
    log_fill,
    override,
    read_tradebook,
    take_back,
)
from bt.live.notifier import Alert, Severity, send_alert

Row = dict[str, Any]


def results(conn: Connection, session: dt.date) -> list[Row]:
    """Without those that a new sheet has replaced before anything was traded."""
    query = """
        SELECT * FROM live.ticket_results
         WHERE session = %s AND (reason IS DISTINCT FROM 'new sheet' OR filled > 0)
         ORDER BY book, number, rank
    """
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(query, [session]).fetchall()


def line(row: Row) -> str:
    price = "" if row["price"] is None else f" at {grouped(row['price'], 2)}"
    text = (
        f"{row['ticket_id']} {row['side']} {row['symbol']}: "
        f"{grouped(row['filled'])} of {grouped(row['quantity'])}{price}, {row['status']}"
    )
    if row["reason"]:
        text += f" ({row['reason']})"
    if row["outside_limits"]:
        text += ", outside its price limits"
    return text


def summary(book: str, session: dt.date, rows: Sequence[Row]) -> Alert:
    """P2 while a ticket has no result. Otherwise how many are done, and the rest by name."""
    count = Counter(row["status"] for row in rows)
    if count["open"]:
        title = f"{book}: tickets of {session:%a %d %b} without a result: {count['open']}"
        body = [line(row) for row in rows if row["status"] == "open"]
        return Alert(f"tickets:{book}", Severity.P2, title, "\n".join(body), "trades")
    odd = [
        line(row)
        for row in rows
        if row["status"] != "done" or row["outside_limits"] or row["filled"] > row["quantity"]
    ]
    body = [", ".join(f"{number} {status}" for status, number in sorted(count.items())), *odd]
    title = f"{book}: every ticket of {session:%a %d %b} has a result"
    return Alert(f"tickets:{book}", Severity.P3, title, "\n".join(body), "trades")


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.trades")
    commands = parser.add_subparsers(dest="command", required=True)
    fill = commands.add_parser("fill", help="a ticket was traded, all of it or a part")
    fill.add_argument("ticket")
    fill.add_argument("quantity", type=int)
    fill.add_argument("price", type=Decimal, help="average price")
    fill.add_argument("time", type=dt.time.fromisoformat, help="HH:MM in India")
    stop = commands.add_parser("override", help="a ticket is not traded, or not the rest of it")
    stop.add_argument("ticket")
    stop.add_argument("reason")
    back = commands.add_parser("take-back", help="a row of live.fills was wrong")
    back.add_argument("row", type=int)
    back.add_argument("note")
    adjust = commands.add_parser("adjust", help="a first balance or a corporate action")
    adjust.add_argument("book")
    adjust.add_argument("symbol")
    adjust.add_argument("quantity", type=int)
    adjust.add_argument("price", type=Decimal, help="0 for new shares")
    adjust.add_argument("note")
    for name, text in (
        ("import", "record the broker's trades"),
        ("adopt", "and take in those without a ticket"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("book")
        if name == "adopt":
            command.add_argument("note")
        command.add_argument("--file", type=Path, help="a tradebook instead of today's trades")
    day = commands.add_parser("day", help="what became of the tickets")
    day.add_argument("book", nargs="?", help="all of them if not given")
    day.add_argument("--session", type=dt.date.fromisoformat)
    return parser.parse_args(argv)


def run(conn: Connection, args: argparse.Namespace, today: dt.date, ask: Ask) -> str:
    match args.command:
        case "fill":
            log_fill(conn, args.ticket, args.quantity, args.price, args.time)
        case "override":
            override(conn, args.ticket, args.reason)
        case "take-back":
            take_back(conn, args.row, args.note)
            return f"row {args.row} is taken back"
        case "adjust":
            side = Side.BUY if args.quantity > 0 else Side.SELL
            morning = ist_datetime(today, dt.time())
            trade = Trade(args.symbol, side, abs(args.quantity), args.price, morning)
            adopt(conn, args.book, [trade], args.note)
            return f"{args.book}: {args.quantity:+,} {args.symbol}"
        case _:
            if args.file:
                found = read_tradebook(args.file.read_text(encoding="utf-8-sig"))
            else:
                found = trades_of_today(ask("trades"))
            done = import_trades(conn, args.book, found)
            lines = [f"{done.recorded} trades recorded, {done.known} were on record"]
            if args.command == "adopt":
                adopt(conn, args.book, done.no_ticket, args.note)
            without = "adopted" if args.command == "adopt" else "no ticket"
            for what, trades in ((without, done.no_ticket), ("taken back", done.taken_back)):
                lines += [
                    f"{what}: {t.side} {grouped(t.quantity)} {t.symbol} {t.ref}" for t in trades
                ]
            for ticket_id, (typed, traded) in done.fewer.items():
                counts = f"{grouped(typed)} typed but {grouped(traded)} traded"
                lines.append(f"not recorded: {ticket_id}, {counts}")
            return "\n".join(lines)
    query = "SELECT * FROM live.ticket_results WHERE ticket_id = %s"
    with conn.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(query, [args.ticket]).fetchone()
    assert row is not None
    return line(row)


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
    ask: Ask = ask_kite,
) -> int:
    args = arguments(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="trades")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    today = ist_date((clock or SystemClock()).now())
    try:
        with psycopg.connect(str(settings.postgres_dsn)) as conn:
            if args.command == "day":
                rows = [
                    row
                    for row in results(conn, args.session or today)
                    if args.book in (None, row["book"])
                ]
            else:
                text = run(conn, args, today, ask)
    except (BTError, psycopg.errors.IntegrityError) as error:
        sys.stderr.write(f"not recorded: {error}\n")
        return 1
    if args.command != "day":
        sys.stdout.write(f"{text}\n")
        return 0
    alerts = []
    for book in sorted({row["book"] for row in rows}):
        mine = [row for row in rows if row["book"] == book]
        sys.stdout.write("".join(f"{line(row)}\n" for row in mine))
        alerts.append(summary(book, args.session or today, mine))
        send(alerts[-1], settings)
    return int(any(alert.severity is Severity.P2 for alert in alerts))


if __name__ == "__main__":
    sys.exit(main())
