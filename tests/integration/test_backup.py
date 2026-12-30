"""The check of the copy that was made in the night (P4-15), and what the page HLTH says of it.
Here the database is its own copy; how a copy is made and brought back is in test_core_stack.py."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from bt.common.settings import Settings
from bt.common.timeutil import FixedClock
from bt.data.store.raw import LocalBackend
from bt.jobs import WAIT, backup
from bt.live.chain import Anchor, verify_chain, write_anchor
from bt.live.notifier import Alert, Severity
from tests.integration.test_alarms import begin
from tests.integration.test_executions import SESSION, clock, own
from tests.integration.test_signal_log import new_database

pytestmark = pytest.mark.integration
__all__ = ["own"]
YESTERDAY = SESSION - dt.timedelta(days=1)


def server(dsn: str) -> str:
    parts = conninfo_to_dict(dsn)
    return f"{parts['host']}:{parts['port']}"


def began(dsn: str, when: dt.datetime, same_disk: bool = False) -> None:
    with psycopg.connect(dsn) as conn:
        query = "INSERT INTO ops.backup (started_at, same_disk) VALUES (%s, %s)"
        conn.execute(query, [when, same_disk])


def copied(
    dsn: str, when: dt.datetime, problem: str | None = None, same_disk: bool = False
) -> None:
    """What docker/backup/backup.sh writes down."""
    began(dsn, when, same_disk)
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE ops.backup SET ended_at = started_at + interval '9 seconds', "
            "bytes = 68351049, rows = ops.row_counts(), problem = %s WHERE ended_at IS NULL",
            [problem],
        )


def check(
    dsn: str, now: dt.datetime, anchors: Path = Path("/nowhere"), host: str = ""
) -> tuple[int, list[Alert]]:
    sent: list[Alert] = []
    settings = Settings(
        _env_file=None, env="test", postgres_dsn=dsn, anchor_root=anchors,
        backup_host=host or server(dsn),
    )  # fmt: skip
    code = backup.main([], settings, lambda alert, _: sent.append(alert), FixedClock(now))
    return code, sent


def test_all_of_it_is_there(own: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    begin(own)
    copied(own, clock(2))
    with psycopg.connect(own) as conn:
        head = verify_chain(conn, "live.fills").head
        assert head is not None
        counted = conn.execute(
            "SELECT ops.row_counts() -> 'live.fills', sum(value::int) "
            "FROM jsonb_each(ops.row_counts())"
        ).fetchone()
    assert counted is not None
    assert counted[0] == head[0]
    stores = [LocalBackend(tmp_path)]
    write_anchor(stores, Anchor("live.fills", YESTERDAY, head[0], head[1].hex()))
    # one that was stored after the copy was made
    write_anchor(stores, Anchor("live.fills", SESSION, head[0] + 1, "0" * 64))
    assert check(own, clock(5, 20), tmp_path) == (0, [])
    said = capsys.readouterr().out.splitlines()[-1]
    assert said == f"all {counted[1]} rows are in the copy of 2026-06-02T02:00:00+05:30"


def test_what_is_not_as_it_was(own: str, tmp_path: Path) -> None:
    begin(own)
    copied(own, clock(2))
    write_anchor([LocalBackend(tmp_path)], Anchor("live.fills", YESTERDAY, 1, "0" * 64))
    with psycopg.connect(own) as conn:
        conn.execute("ALTER TABLE live.money DISABLE TRIGGER USER")
        conn.execute("UPDATE live.money SET amount = amount + 1")
        conn.execute("INSERT INTO ops.heartbeat VALUES ('x', now())")
        conn.execute("CREATE TABLE ops.x ()")
        conn.execute("DROP TABLE live.minutes CASCADE")
    code, (alert,) = check(own, clock(5, 20), tmp_path)
    assert (code, alert.key, alert.severity) == (1, "backup", Severity.P1)
    assert alert.title == "The copy of the night is not good"
    assert alert.body.splitlines() == [
        "live.minutes: no rows instead of 0",
        "ops.heartbeat: 1 rows instead of 0",
        "ops.x: 0 rows instead of none",
        "live.fills: row 1 is not the head that was stored on 2026-06-01",
        "live.money: row 1 is not what was written",
        "What to do: docs/recovery.md",
    ]


def test_a_copy_that_failed(own: str) -> None:
    copied(own, clock(2), "pg_basebackup: error: No space left on device")
    code, (alert,) = check(own, clock(5, 20), host="127.0.0.1:1")
    assert (code, alert.severity) == (1, Severity.P1)
    assert alert.body.splitlines() == [
        "pg_basebackup: error: No space left on device",
        "What to do: docs/recovery.md",
    ]
    copied(own, clock(3))  # the next try
    assert check(own, clock(5, 20)) == (0, [])
    with pytest.raises(psycopg.errors.CheckViolation):
        copied(own, clock(4), "")


def test_the_other_disk_is_not_there(own: str) -> None:
    """Docker makes an empty folder in its place. It is told for a week, unless it was meant."""
    copied(own, clock(2, day=SESSION - dt.timedelta(days=7)))
    copied(own, clock(2, 1, day=SESSION - dt.timedelta(days=7)), same_disk=True)
    copied(own, clock(2), same_disk=True)
    assert check(own, clock(5, 20)) == (0, [])
    copied(own, clock(2, 1), same_disk=False)
    assert check(own, clock(5, 20)) == (0, [])
    copied(own, clock(2, 2), same_disk=True)
    code, (alert,) = check(own, clock(5, 20))
    assert (code, alert.severity) == (1, Severity.P1)
    assert alert.body.splitlines() == [
        "It is on the disk of the database. A few nights ago the copies were on another one: "
        "is that disk there (BT_BACKUP_DIR)?",
        "What to do: docs/recovery.md",
    ]


def test_it_waits_for_the_copy(
    own: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The schedule sends a message when it is not there by 09:00."""

    def said(now: dt.datetime, host: str = "") -> str:
        assert check(own, now, host=host) == (WAIT, [])
        return capsys.readouterr().out.splitlines()[-1]

    assert said(clock(5, 20)) == "no copy was made since 02:00"
    copied(own, clock(2, day=YESTERDAY))
    assert said(clock(2)) == "no copy was made since 02:00"
    assert check(own, clock(1, 59)) == (0, [])
    began(own, clock(2))
    assert said(clock(2)) == "the copy is not read back yet"
    copied(own, clock(2, 1))
    silent = "the server into which it is read back does not answer"
    assert said(clock(2, 2), "127.0.0.1:1") == silent
    with new_database() as other:
        monkeypatch.setattr(backup, "make_conninfo", lambda *_, **__: other)
        assert said(clock(2, 2)) == "the copy is not read back yet"
