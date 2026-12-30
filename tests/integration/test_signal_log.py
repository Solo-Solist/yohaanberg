"""The signal log (migration 0010, P4-02; spec 11 AT-04) in a database of its own: rows of an
append-only log cannot be taken away again."""

from __future__ import annotations

import atexit
import datetime as dt
import itertools
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from bt.common.settings import Settings
from bt.common.timeutil import UTC, FixedClock
from bt.jobs import anchor_logs
from bt.live.chain import Anchor, Connection, check_anchors, read_anchors, verify_chain
from bt.live.notifier import Alert, Severity
from bt.live.signal_log import SIGNAL_LOG, Signal, append_signals
from tests.conftest import REPO
from tests.integration.test_core_stack import _dsn

pytestmark = pytest.mark.integration
AS_OF = dt.datetime(2026, 12, 28, 14, 15, tzinfo=UTC)
BODY = "to_jsonb(t) - '{seq,prev_hash,row_hash}'::text[]"


def alembic(dsn: str, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", *command],
        env={**os.environ, "BT_POSTGRES_DSN": dsn},
        cwd=REPO,
        capture_output=True,
        text=True,
    )


def admin(statement: str) -> None:
    with psycopg.connect(_dsn(), autocommit=True) as conn:
        conn.execute(statement)


def address(name: str) -> str:
    return f"{_dsn().rsplit('/', 1)[0]}/{name}"


@cache
def migrated() -> str:
    """A database that the others are copied from: the migrations take two seconds."""
    name = f"bt_test_{uuid4().hex[:12]}"
    admin(f"CREATE DATABASE {name}")
    atexit.register(admin, f"DROP DATABASE {name} WITH (FORCE)")
    done = alembic(address(name), "upgrade", "head")
    assert done.returncode == 0, done.stderr
    return name


@contextmanager
def new_database() -> Iterator[str]:
    template, name = migrated(), f"bt_test_{uuid4().hex[:12]}"
    admin(f"CREATE DATABASE {name} TEMPLATE {template}")
    try:
        yield address(name)
    finally:
        admin(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def database() -> Iterator[str]:
    with new_database() as dsn:
        yield dsn


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    """For tests that end with a rollback."""
    with new_database() as dsn:
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def signals(count: int, **changes: Any) -> list[Signal]:
    fields = {
        "as_of": AS_OF,
        "strategy_id": "E1",
        "strategy_version": "1",
        "code_git_sha": "a" * 40,
        "data_snapshot_id": "release-7",
        "signal_name": "score",
        "value": 0.1,
    }
    return [Signal(**{**fields, "symbol": f"NAME{i}", **changes}) for i in range(count)]


def head(conn: Connection) -> Anchor:
    found = verify_chain(conn, SIGNAL_LOG).head
    assert found is not None
    return Anchor(SIGNAL_LOG, dt.date(2026, 12, 29), found[0], found[1].hex())


def test_rows_are_chained_in_order(conn: Connection) -> None:
    assert verify_chain(conn, SIGNAL_LOG).head is None
    run = uuid4()
    append_signals(conn, run, signals(3, target_weight=1e-7, feature_refs=("F01", "F02")))
    append_signals(conn, uuid4(), signals(2, value=None, security_id=7, payload={"p": 0.3}))
    rows = conn.execute(
        "SELECT seq, run_id, symbol, as_of, value, target_weight, security_id, feature_refs, "
        "payload, created_at, prev_hash, row_hash FROM live.signal_log ORDER BY seq"
    ).fetchall()
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5]
    assert [row[2] for row in rows] == ["NAME0", "NAME1", "NAME2", "NAME0", "NAME1"]
    assert rows[0][1] == run
    assert rows[0][3:9] == (AS_OF, 0.1, 1e-7, None, ["F01", "F02"], {})
    assert rows[4][3:9] == (AS_OF, None, None, 7, [], {"p": 0.3})
    assert all(a[9] < b[9] and a[11] == b[10] for a, b in itertools.pairwise(rows))
    chain = verify_chain(conn, SIGNAL_LOG)
    assert (chain.rows, chain.head, chain.breaks) == (5, (5, rows[4][11]), ())
    tail = verify_chain(conn, SIGNAL_LOG, first=4)
    assert (tail.rows, tail.head, tail.breaks) == (2, chain.head, ())


def test_database_and_check_agree_on_any_content(conn: Connection) -> None:
    rng = random.Random(3)

    def anything(depth: int) -> Any:
        kind = rng.randrange(9 if depth else 7)
        if kind < 3:
            return rng.uniform(-1, 1) * 10.0 ** rng.randint(-25, 25)
        if kind == 3:
            return rng.choice([0, 1, -(2**63), 10**20, 10**21, 10**22, 1e-6, 1e-7, 5e-324, 1e300])
        if kind == 4:
            return rng.choice([None, True, False])
        if kind < 7:
            return "".join(
                rng.choice('a"\\/\n\t\x01\x1f\x7f\u00e9\u20b9\ufb33\U0001f600') for _ in range(5)
            )
        if kind == 7:
            return [anything(depth - 1) for _ in range(rng.randrange(4))]
        return {rng.choice("abcXYZ_-. ~") * rng.randrange(4): anything(depth - 1) for _ in range(4)}

    made = [
        signals(1, value=rng.gauss(0, 1), payload={"x": [anything(3) for _ in range(5)]})[0]
        for _ in range(300)
    ]
    for signal in made:
        append_signals(conn, uuid4(), [signal])
    chain = verify_chain(conn, SIGNAL_LOG)
    assert (chain.rows, chain.breaks) == (300, ())
    kept = conn.execute("SELECT value FROM live.signal_log ORDER BY seq").fetchall()
    assert kept == [(signal.value,) for signal in made]


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE live.signal_log SET value = 1",
        "DELETE FROM live.signal_log",
        "TRUNCATE live.signal_log",
    ],
)
@pytest.mark.parametrize("role", ["origin", "replica"])
def test_even_the_superuser_cannot_change_a_row(
    conn: Connection, statement: str, role: str
) -> None:
    append_signals(conn, uuid4(), signals(2))
    conn.execute(f"SET LOCAL session_replication_role = {role}")
    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"),
        conn.transaction(),
    ):
        conn.execute(statement)
    assert verify_chain(conn, SIGNAL_LOG).rows == 2


REHASH = f"""
UPDATE live.signal_log t SET row_hash =
  sha256(prev_hash || convert_to(live.canonical_json({BODY}), 'UTF8')) WHERE seq = 3
"""


@pytest.mark.parametrize(
    ("statements", "breaks"),
    [
        (["SET value = 0.1000000000000001 WHERE seq = 3"], {3: "is not what was written"}),
        (["SET created_at = created_at - interval '1 day' WHERE seq = 3"], {3: "is not what"}),
        # a digit that no double can hold
        (["SET payload = '{\"x\": 0.12345678901234567891}' WHERE seq = 5"], {5: "is not what"}),
        (["SET value = 5 WHERE seq = 3", REHASH], {4: "does not follow"}),
        (
            ["DELETE FROM live.signal_log WHERE seq IN (3, 4)"],
            {3: "rows 3 to 4 are missing", 5: "does not"},
        ),
        (
            ["DELETE FROM live.signal_log WHERE seq = 1"],
            {1: "rows 1 to 1 are missing", 2: "does not"},
        ),
        (
            [
                "SET seq = -seq WHERE seq IN (2, 3)",
                "SET seq = CASE seq WHEN -2 THEN 3 ELSE 2 END WHERE seq < 0",
            ],
            {2: "does not", 3: "does not", 4: "does not"},
        ),
    ],
)
def test_a_changed_log_is_found(
    conn: Connection, statements: list[str], breaks: dict[int, str]
) -> None:
    append_signals(conn, uuid4(), signals(4))
    conn.execute(
        "SELECT live.append_signals(gen_random_uuid(), (SELECT jsonb_agg((to_jsonb(t) - 'seq') || "
        '\'{"payload": {"x": 0.12345678901234567890}}\') FROM live.signal_log t WHERE seq = 1))'
    )
    append_signals(conn, uuid4(), signals(1))
    assert verify_chain(conn, SIGNAL_LOG).breaks == ()
    conn.execute("SET LOCAL timezone = 'UTC'")
    conn.execute("ALTER TABLE live.signal_log DISABLE TRIGGER ALL")
    for text in statements:
        conn.execute(text if "live." in text else f"UPDATE live.signal_log {text}")
    found = verify_chain(conn, SIGNAL_LOG).breaks
    assert [b.seq for b in found] == list(breaks)
    assert all(b.problem.startswith(breaks[b.seq]) for b in found)


def test_only_the_stored_head_shows_a_log_that_was_written_anew(conn: Connection) -> None:
    append_signals(conn, uuid4(), signals(3))
    early = head(conn)
    append_signals(conn, uuid4(), signals(2))
    late = head(conn)
    assert check_anchors(conn, SIGNAL_LOG, [early, late]) == ()
    conn.execute("ALTER TABLE live.signal_log DISABLE TRIGGER append_only")
    conn.execute("DELETE FROM live.signal_log WHERE seq > 3")
    cut = check_anchors(conn, SIGNAL_LOG, [early, late])
    assert [(b.seq, b.problem) for b in cut] == [
        (5, "is not the head that was stored on 2026-12-29")
    ]
    append_signals(conn, uuid4(), signals(2, value=0.9))
    assert verify_chain(conn, SIGNAL_LOG).breaks == ()
    assert check_anchors(conn, SIGNAL_LOG, [early, late]) == cut


def test_a_role_can_append_and_nothing_else(conn: Connection) -> None:
    conn.execute("CREATE ROLE bt_test_writer")
    conn.execute("GRANT USAGE ON SCHEMA live TO bt_test_writer")
    conn.execute("GRANT SELECT ON live.signal_log TO bt_test_writer")
    conn.execute("SET LOCAL ROLE bt_test_writer")
    denied = psycopg.errors.InsufficientPrivilege
    with pytest.raises(denied, match="function append_signals"), conn.transaction():
        append_signals(conn, uuid4(), signals(1))
    conn.execute("RESET ROLE")
    conn.execute("GRANT EXECUTE ON FUNCTION live.append_signals TO bt_test_writer")
    conn.execute("SET LOCAL ROLE bt_test_writer")
    append_signals(conn, uuid4(), signals(1))
    for statement in (
        "INSERT INTO live.signal_log SELECT * FROM live.signal_log",
        "UPDATE live.signal_log SET value = 1",
        "DELETE FROM live.signal_log",
        "TRUNCATE live.signal_log",
        "ALTER TABLE live.signal_log DISABLE TRIGGER ALL",
    ):
        with pytest.raises(denied), conn.transaction():
            conn.execute(statement)
    assert verify_chain(conn, SIGNAL_LOG).rows == 1


def test_what_the_log_refuses(conn: Connection) -> None:
    run = uuid4()
    append_signals(conn, run, signals(1))
    late = dt.datetime.now(UTC) + dt.timedelta(minutes=1)
    for error, rows in (
        (psycopg.errors.UniqueViolation, (run, signals(1))),
        (psycopg.errors.CheckViolation, (uuid4(), signals(1, as_of=late))),
        (psycopg.errors.CheckViolation, (uuid4(), signals(1, symbol=""))),
        (psycopg.errors.RaiseException, (uuid4(), signals(1, payload={"\u00e9": 1}))),
        (ValueError, (uuid4(), signals(1, value=float("nan")))),
        (ValueError, (uuid4(), signals(1, as_of=AS_OF.replace(tzinfo=None)))),
    ):
        with pytest.raises(error), conn.transaction():
            append_signals(conn, *rows)
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute(
            "SELECT live.append_signals(gen_random_uuid(), (SELECT jsonb_agg(to_jsonb(t) || "
            '\'{"value": "NaN"}\') FROM live.signal_log t))'
        )
    # all or none
    with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
        append_signals(conn, uuid4(), signals(2) + signals(1))
    assert verify_chain(conn, SIGNAL_LOG).rows == 1


def test_writers_at_the_same_time_make_one_chain(database: str) -> None:
    def write(worker: int) -> None:
        with psycopg.connect(database) as conn:
            for _ in range(20):
                append_signals(conn, uuid4(), signals(3, strategy_id=f"S{worker}"))
                conn.commit()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, range(4)))
    with psycopg.connect(database) as conn:
        chain = verify_chain(conn, SIGNAL_LOG)
        assert (chain.rows, chain.breaks) == (240, ())
        times = conn.execute("SELECT created_at FROM live.signal_log ORDER BY seq").fetchall()
        assert times == sorted(times)
    # and a downgrade must not take the record away
    refused = alembic(database, "downgrade", "0009")
    assert refused.returncode != 0
    assert "holds rows" in refused.stderr


def test_every_log_of_the_schema_is_protected_and_checked(conn: Connection) -> None:
    query = """
        SELECT c.oid::regclass::text,
               array(SELECT tgname::text FROM pg_trigger
                      WHERE tgrelid = c.oid AND tgenabled = 'A' ORDER BY tgname),
               array(SELECT privilege_type
                       FROM aclexplode(coalesce(c.relacl, acldefault('r', c.relowner)))
                      WHERE privilege_type IN ('UPDATE', 'DELETE', 'TRUNCATE'))
          FROM pg_class AS c
         WHERE c.relnamespace = 'live'::regnamespace AND c.relkind = 'r'
           AND c.relname <> 'minutes' ORDER BY 1  -- no log: forgotten after a month (ADR 0064)
    """
    assert conn.execute(query).fetchall() == [
        (log, ["append_only", "chain"], []) for log in sorted(anchor_logs.LOGS)
    ]


def test_the_nightly_job(
    database: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(anchor_logs, "LOGS", (SIGNAL_LOG,))
    settings = Settings(
        _env_file=None, env="test", postgres_dsn=database, anchor_root=tmp_path / "anchors"
    )

    def run(day: int, **changes: Any) -> tuple[int, Alert]:
        sent: list[Alert] = []
        code = anchor_logs.main(
            [],
            settings.model_copy(update=changes),
            lambda alert, _: sent.append(alert),
            FixedClock(dt.datetime(2026, 12, day, 18, 0, tzinfo=UTC)),
        )
        (alert,) = sent
        return code, alert

    code, alert = run(28)
    assert (code, alert.severity, alert.body) == (0, Severity.P3, "live.signal_log: empty")
    assert capsys.readouterr().out == "1 of 1 logs are unchanged and stored\n"
    with psycopg.connect(database) as conn:
        append_signals(conn, UUID(int=1), signals(4))
    for _ in range(2):  # a repeated run changes nothing
        code, alert = run(29)
        assert (code, alert.severity) == (0, Severity.P3)
    (stored,) = (tmp_path / "anchors" / SIGNAL_LOG).glob("*.json")
    assert stored.name.startswith("2026-12-29-4-")
    (anchor,) = read_anchors(tmp_path / "anchors", SIGNAL_LOG)
    assert alert.body == f"live.signal_log: 4 rows, head {anchor.last_row_hash}"

    code, alert = run(30, anchor_root=stored)  # a file where the directory should be
    assert (code, alert.severity) == (1, Severity.P1)
    assert alert.title == "live.signal_log was not checked and stored"

    with psycopg.connect(database) as conn:
        conn.execute("ALTER TABLE live.signal_log DISABLE TRIGGER append_only")
        conn.execute("DELETE FROM live.signal_log WHERE seq = 4")
    code, alert = run(30)
    assert (code, alert.severity, alert.title) == (1, Severity.P1, "live.signal_log was changed")
    assert "row 4 is not the head that was stored on 2026-12-29" in alert.body
    with psycopg.connect(database) as conn:
        conn.execute("UPDATE live.signal_log SET value = 2 WHERE seq = 2")
    code, alert = run(30)
    assert (code, alert.severity) == (1, Severity.P1)
    assert "row 2 is not what was written" in alert.body
    assert [path.name for path in stored.parent.iterdir()] == [stored.name]


def test_the_nightly_job_goes_on_after_a_broken_log(
    database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(anchor_logs, "LOGS", ("live.nothing", SIGNAL_LOG))
    settings = Settings(_env_file=None, env="test", postgres_dsn=database, anchor_root=tmp_path)
    sent: list[Alert] = []
    assert anchor_logs.main([], settings, lambda alert, _: sent.append(alert)) == 1
    assert [(alert.severity, alert.title) for alert in sent] == [
        (Severity.P1, "live.nothing was not checked and stored"),
        (Severity.P3, "Logs unchanged"),
    ]
    assert sent[1].body == "live.signal_log: empty"
