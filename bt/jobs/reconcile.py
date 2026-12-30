"""Compare a book with the broker (ticket P4-08), at 08:20, 15:45 and 16:20.

    python -m bt.jobs.reconcile E1
    python -m bt.jobs.reconcile E1 --by-hand "same as in the Kite app, 43 positions"

Needs Zerodha's Kite CLI on this machine and the trader's login of the day (``kite auth
login``). A difference, or no answer, is a P1 alert and exit code 1. New tickets wait until a
comparison is clean; ``--by-hand`` is the way out when the program is not available.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import psycopg

from bt.common.errors import ConfigError
from bt.common.logging import configure_logging
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date
from bt.live.broker import Ask, BrokerError, ask_kite
from bt.live.notifier import Alert, Severity, send_alert
from bt.live.reconcile import ACTIONS, Difference, by_hand, compare


def alert(book: str, found: Sequence[Difference]) -> Alert:
    title = f"{book}: differences with the broker: {len(found)}, no new tickets"
    kinds = dict.fromkeys(difference.kind for difference in found)
    body = [*map(str, found), *(f"{kind}: {ACTIONS[kind]}" for kind in kinds)]
    return Alert(f"recon:{book}", Severity.P1, title, "\n".join(body), "reconcile")


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
    ask: Ask = ask_kite,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.reconcile")
    parser.add_argument("book")
    parser.add_argument("--by-hand", metavar="NOTE", help="the trader has compared the two")
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="reconcile")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    today = ist_date((clock or SystemClock()).now())
    try:
        with psycopg.connect(str(settings.postgres_dsn)) as conn:
            if args.by_hand:
                by_hand(conn, args.book, args.by_hand)
                found = []
            else:
                found = compare(conn, args.book, today, ask)
    except BrokerError as error:
        title = f"{args.book} was not compared with the broker"
        send(Alert(f"recon:{args.book}", Severity.P1, title, str(error), "reconcile"), settings)
        return 1
    if found:
        send(alert(args.book, found), settings)
    sys.stdout.write("".join(f"{difference}\n" for difference in found) or "no difference\n")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
