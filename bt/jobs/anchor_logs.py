"""Nightly: check the append-only logs and store their heads outside the database (spec 11
s4.2; ticket P4-02).

    python -m bt.jobs.anchor_logs

A P1 alert and exit code 1 when a log was changed or its head could not be stored. Do not
trade on a log that fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import sys
from collections.abc import Callable, Sequence

import psycopg

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date
from bt.data.store.raw import BlobBackend, LocalBackend
from bt.data.store.s3 import S3Backend
from bt.live.chain import (
    LOGS,
    Anchor,
    Connection,
    check_anchors,
    read_anchors,
    verify_chain,
    write_anchor,
)
from bt.live.notifier import Alert, Severity, send_alert

RETENTION = dt.timedelta(days=6 * 366)

log = get_logger(__name__)


class LogChanged(BTError):
    """A log does not hold what was written to it."""


def anchor_stores(settings: Settings) -> list[BlobBackend]:
    """A directory, and the S3 bucket with Object Lock when there is one."""
    stores: list[BlobBackend] = [LocalBackend(settings.anchor_root)]
    if settings.anchor_s3_bucket:
        try:
            boto3 = importlib.import_module("boto3")
        except ImportError as exc:
            raise ConfigError("BT_ANCHOR_S3_BUCKET needs boto3: uv sync --extra s3") from exc
        client = boto3.client("s3")
        stores.append(S3Backend(client, settings.anchor_s3_bucket, retention=RETENTION))
    return stores


def anchor_log(
    conn: Connection, name: str, settings: Settings, stores: Sequence[BlobBackend], clock: Clock
) -> str:
    """Check one log and store its head. Returns a line that says so."""
    chain = verify_chain(conn, name)
    earlier = read_anchors(settings.anchor_root, name)
    breaks = chain.breaks + check_anchors(conn, name, earlier)
    if breaks:
        raise LogChanged(
            f"{len(breaks)} breaks. The first: row {breaks[0].seq} {breaks[0].problem}. "
            "Stop trading on it and compare with the stored heads."
        )
    if chain.head is None:
        return f"{name}: empty"
    seq, row_hash = chain.head
    write_anchor(stores, Anchor(name, ist_date(clock.now()), seq, row_hash.hex()))
    return f"{name}: {seq} rows, head {row_hash.hex()}"


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
) -> int:
    argparse.ArgumentParser(prog="python -m bt.jobs.anchor_logs").parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="anchor_logs")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set; there is no log to check")
    heads: list[str] = []
    for name in LOGS:
        try:
            with psycopg.connect(str(settings.postgres_dsn)) as conn:
                stores = anchor_stores(settings)
                heads.append(anchor_log(conn, name, settings, stores, clock or SystemClock()))
        except Exception as exc:  # whatever it is, the head of today is not stored
            log.exception("anchor_failed", log=name)
            title, body = f"{name} was not checked and stored", type(exc).__name__
            if isinstance(exc, LogChanged):
                title, body = f"{name} was changed", str(exc)
            send(Alert(f"chain:{name}", Severity.P1, title, body, "anchor_logs"), settings)
    if heads:
        summary = Alert("chain", Severity.P3, "Logs unchanged", "\n".join(heads), "anchor_logs")
        send(summary, settings)
    sys.stdout.write(f"{len(heads)} of {len(LOGS)} logs are unchanged and stored\n")
    return int(len(heads) < len(LOGS))


if __name__ == "__main__":
    sys.exit(main())
