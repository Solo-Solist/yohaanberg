"""Before the day: whether everything came back from the copy of the last night (spec 11 s4.8;
ticket P4-15).

    python -m bt.jobs.backup

docker/backup/backup.sh makes the copy at 02:00 and reads it back into a server of its own
(``BT_BACKUP_HOST``). Here that server is compared with what was counted in the database, and
its logs are checked. A P1 message and exit code 1 when the copy failed or something is not in
it; exit code 3 as long as it is not there.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import class_row

from bt.common.errors import ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, format_ist, ist_date, ist_datetime
from bt.jobs import WAIT
from bt.live.chain import LOGS, Connection, check_anchors, read_anchors, verify_chain
from bt.live.notifier import Alert, Severity, send_alert

NIGHTLY = dt.time(2)
# Until when every change of the database was copied (the service wal).
LAST_CHANGE = """
SELECT CASE WHEN active THEN now() ELSE inactive_since END FROM pg_replication_slots
 WHERE slot_name = 'backup'
"""

ANOTHER_DISK = """
SELECT 1 FROM ops.backup AS old, ops.backup AS last
 WHERE NOT old.same_disk AND old.started_at > last.started_at - interval '7 days'
   AND last.id = (SELECT max(id) FROM ops.backup) LIMIT 1
"""

log = get_logger(__name__)


@dataclass(frozen=True)
class Copy:
    """A row of ``ops.backup``."""

    id: int
    started_at: dt.datetime
    ended_at: dt.datetime | None
    same_disk: bool
    bytes: int | None
    rows: dict[str, int] | None
    problem: str | None


def last_copy(conn: Connection) -> Copy | None:
    with conn.cursor(row_factory=class_row(Copy)) as cursor:
        return cursor.execute("SELECT * FROM ops.backup ORDER BY id DESC LIMIT 1").fetchone()


def last_night(now: dt.datetime) -> dt.datetime:
    """When the last copy had to begin."""
    return ist_datetime(ist_date(now - dt.timedelta(hours=NIGHTLY.hour)), NIGHTLY)


def compare(copy: Copy, conn: Connection, anchors: Path) -> list[str]:
    """What is not as it was in the server into which the copy was read back."""
    row = conn.execute("SELECT ops.row_counts()").fetchone()
    found, then = row[0] if row else {}, copy.rows or {}
    wrong = [
        f"{table}: {found.get(table, 'no')} rows instead of {then.get(table, 'none')}"
        for table in sorted(found | then)
        if found.get(table) != then.get(table)
    ]
    for name in LOGS:
        # a head that was stored later cannot be in it
        heads = [a for a in read_anchors(anchors, name) if a.date < ist_date(copy.started_at)]
        for broken in (verify_chain(conn, name).breaks + check_anchors(conn, name, heads))[:1]:
            wrong.append(f"{name}: row {broken.seq} {broken.problem}")
    return wrong


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
) -> int:
    argparse.ArgumentParser(prog="python -m bt.jobs.backup").parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="backup")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    with psycopg.connect(str(settings.postgres_dsn)) as conn:
        copy = last_copy(conn)
        moved = copy is not None and copy.same_disk and conn.execute(ANOTHER_DISK).fetchone()
    if copy is None or copy.started_at < last_night((clock or SystemClock()).now()):
        sys.stdout.write("no copy was made since 02:00\n")
        return WAIT
    if copy.problem:
        wrong = [copy.problem]
    else:
        host, _, port = settings.backup_host.rpartition(":")
        try:
            back = psycopg.connect(
                make_conninfo(str(settings.postgres_dsn), host=host, port=port, connect_timeout=5)
            )
        except psycopg.OperationalError:
            log.exception("no_answer", host=settings.backup_host)
            sys.stdout.write("the server into which it is read back does not answer\n")
            return WAIT
        with back:
            if copy.ended_at is None or last_copy(back) != copy:
                sys.stdout.write("the copy is not read back yet\n")
                return WAIT
            wrong = compare(copy, back, settings.anchor_root)
    if moved:
        wrong.append(
            "It is on the disk of the database. A few nights ago the copies were on another one: "
            "is that disk there (BT_BACKUP_DIR)?"
        )
    if wrong:
        title, help_ = "The copy of the night is not good", "What to do: docs/recovery.md"
        send(Alert("backup", Severity.P1, title, "\n".join([*wrong, help_]), "backup"), settings)
        return 1
    rows = sum((copy.rows or {}).values())
    sys.stdout.write(f"all {rows} rows are in the copy of {format_ist(copy.started_at)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
