"""Before the day (spec 11 s4.1; ticket P4-13), at 05:30.

    python -m bt.jobs.preflight

One P2 message, and exit code 1, with everything that the page HLTH calls wrong for the books
at the broker and on paper, or for the machine when there is no book yet.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

import psycopg

from bt.common.errors import ConfigError
from bt.common.logging import configure_logging
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock
from bt.jobs.alarms import Desk
from bt.live import schedule
from bt.live.broker import ask_kite
from bt.live.notifier import Alert, Severity, send_alert
from bt.terminal.data import paper_books
from bt.terminal.views import Context, health


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
) -> int:
    argparse.ArgumentParser(prog="python -m bt.jobs.preflight").parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="preflight")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    now, desk = (clock or SystemClock()).now(), Desk.load(settings.config_dir)
    wrong: dict[str, list[str]] = {}  # the books for each line
    with psycopg.connect(str(settings.postgres_dsn)) as conn:
        books = [*schedule.books(conn), *paper_books(conn)] or [""]
        for book in books:
            at = Context(conn, book, now, desk, settings, ask_kite, lambda _: None)
            for check in health(at):
                if check.good is False:
                    line = f"{check.name}: {check.text} ({check.advice})"
                    wrong.setdefault(line, []).append(book)
    lines = [
        line if whose == books else f"{', '.join(whose)}: {line}" for line, whose in wrong.items()
    ]
    if lines:
        title = f"Before the day: {len(lines)} to look at"
        send(Alert("preflight", Severity.P2, title, "\n".join(lines), "preflight"), settings)
    sys.stdout.write("\n".join(lines or ["all is well"]) + "\n")
    return int(bool(lines))


if __name__ == "__main__":
    sys.exit(main())
