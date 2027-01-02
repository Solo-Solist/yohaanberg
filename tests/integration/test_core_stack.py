"""Integration tests against `docker compose --profile core up` (make up).

Run with `make integration`. They read the local dev DSN from .secrets/ and reach
Postgres and Caddy on loopback.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from uuid import uuid4

import psycopg
import pytest
import yaml

from bt.common.calendars import TradingCalendar
from bt.common.settings import Settings
from bt.common.timeutil import to_ist
from bt.jobs import backup
from bt.jobs.seed_calendar import seed_calendar, seed_rows
from bt.live.notifier import Alert
from bt.terminal.login import STEP, code
from tests.conftest import CALENDARS_DIR, CONFIG_DIR, REPO

pytestmark = [pytest.mark.integration, pytest.mark.shared]

HTTP = f"http://127.0.0.1:{os.environ.get('BT_HTTP_PORT', '8080')}"
SECRETS = Path(os.environ.get("BT_SECRETS_DIR", REPO / ".secrets"))


def _dsn() -> str:
    port = os.environ.get("BT_POSTGRES_PORT", "5432")
    dsn = (SECRETS / "bt_postgres_dsn").read_text().strip()
    return dsn.replace("@postgres:5432/", f"@127.0.0.1:{port}/")


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None, env="test", postgres_dsn=_dsn(), config_dir=CONFIG_DIR
    )


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


def _get(path: str) -> tuple[int, dict[str, object]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(HTTP + path, timeout=5) as response:
        return response.status, json.loads(response.read())


def test_health_through_caddy() -> None:
    status, body = _get("/api/v1/health")
    assert (status, body["status"], body["service"]) == (200, "ok", "api")
    status, deps = _get("/api/v1/health/deps")
    assert status == 200
    assert deps == {
        "status": "ok",
        "deps": {
            "postgres": {**deps["deps"]["postgres"], "status": "ok"},  # type: ignore[index]
            "redis": {**deps["deps"]["redis"], "status": "ok"},  # type: ignore[index]
        },
    }


def test_the_terminal_asks_for_a_code_through_caddy() -> None:
    """Whoever comes through a proxy is not on this machine, wherever the proxy runs."""
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor()
    )
    with pytest.raises(HTTPError, match="401"):
        opener.open(f"{HTTP}/new", timeout=5)
    key = base64.b32decode((SECRETS / "bt_login_key").read_text())
    typed = urlencode({"code": code(key, int(time.time()) // STEP), "then": "/new"}).encode()
    login = urllib.request.Request(f"{HTTP}/login", typed, {"Origin": HTTP})
    with opener.open(login, timeout=5) as page:
        assert page.url == f"{HTTP}/new"
        assert "A new book" in page.read().decode()
    with opener.open(f"{HTTP}/api/v1/books", timeout=5) as books:
        assert isinstance(json.loads(books.read()), list)


def test_postgres_17_with_required_extensions(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    version = conn.execute("SHOW server_version_num").fetchone()
    assert version is not None
    assert 170000 <= int(str(version[0])) < 180000
    extensions = {r[0] for r in conn.execute("SELECT extname FROM pg_extension")}
    assert {"btree_gist", "vector"} <= extensions


def test_a_health_check_that_was_cut_off_ends_no_connection(
    conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    """Docker cuts it off after 3 s. What is left of it ends with code 2 (ADR 0095)."""
    _compose("exec", "-T", "postgres", "sh", "-c", "(sleep 1; exit 2) > /dev/null 2>&1 &")
    time.sleep(2)
    assert conn.execute("SELECT 1").fetchone() == (1,)


def test_bitemporal_exclusion_constraints_and_vectors_work(
    conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    """The two features the extensions exist for (spec 02 s5.1, spec 11 D2)."""
    conn.execute(
        """
        CREATE TEMP TABLE t (
          id INT, valid DATERANGE,
          EXCLUDE USING gist (id WITH =, valid WITH &&)
        )
        """
    )
    conn.execute("INSERT INTO t VALUES (1, '[2026-01-01,2026-06-01)')")
    conn.execute("INSERT INTO t VALUES (1, '[2026-06-01,2027-01-01)')")
    with pytest.raises(psycopg.errors.ExclusionViolation), conn.transaction():
        conn.execute("INSERT INTO t VALUES (1, '[2026-05-01,2026-07-01)')")
    distance = conn.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone()
    assert distance == (1.0,)


def test_calendar_table_matches_seed_and_reseeding_is_idempotent(
    settings: Settings, conn: psycopg.Connection[tuple[object, ...]]
) -> None:
    total, _ = seed_calendar(settings)
    assert total == len(seed_rows(settings))
    assert seed_calendar(settings) == (total, 0)

    nse = TradingCalendar.from_seed(CALENDARS_DIR, "NSE")
    rows = conn.execute(
        """
        SELECT session_date FROM ref.trading_calendar
         WHERE exchange = 'NSE' AND segment = 'CM' AND session_type <> 'HOLIDAY_NO_TRADE'
         ORDER BY session_date
        """
    ).fetchall()
    assert tuple(r[0] for r in rows) == nse.sessions_in_range(nse.coverage_start, nse.coverage_end)
    count = conn.execute("SELECT count(*) FROM ref.trading_calendar").fetchone()
    assert count == (total,)


def test_bhavcopy_evidence_is_never_overwritten_by_the_seed(settings: Settings) -> None:
    key = ("NSE", "CM", dt.date(2026, 1, 26))  # Republic Day in the seed
    with psycopg.connect(_dsn()) as connection:
        connection.execute(
            """
            UPDATE ref.trading_calendar SET session_type = 'SPECIAL', evidence = 'BHAVCOPY_PRESENT'
             WHERE (exchange, segment, session_date) = (%s, %s, %s)
            """,
            key,
        )
    try:
        assert seed_calendar(settings)[1] == 0
        with psycopg.connect(_dsn()) as connection:
            row = connection.execute(
                """
                SELECT session_type, evidence FROM ref.trading_calendar
                 WHERE (exchange, segment, session_date) = (%s, %s, %s)
                """,
                key,
            ).fetchone()
        assert row == ("SPECIAL", "BHAVCOPY_PRESENT")
    finally:
        with psycopg.connect(_dsn()) as connection:
            connection.execute(
                """
                UPDATE ref.trading_calendar
                   SET session_type = 'HOLIDAY_NO_TRADE', evidence = 'HOLIDAY_MASTER'
                 WHERE (exchange, segment, session_date) = (%s, %s, %s)
                """,
                key,
            )


def test_check_constraints_reject_unknown_values(
    conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    for column, row in (
        ("session_type", ("X", "CM", "2030-01-01", "HALF_DAY", "CIRCULAR")),
        ("evidence", ("X", "CM", "2030-01-01", "REGULAR", "GUESS")),
    ):
        with pytest.raises(psycopg.errors.CheckViolation, match=column), conn.transaction():
            conn.execute("INSERT INTO ref.trading_calendar VALUES (%s, %s, %s, %s, %s)", row)


def _compose(*words: str | Path, code: int = 0, **more: str | Path) -> str:
    done = subprocess.run(
        ["docker", "compose", *map(str, words)],
        cwd=REPO, env={**os.environ, **{name: str(value) for name, value in more.items()}},
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == code, done.stdout + done.stderr
    return done.stdout + done.stderr * bool(code)


def _check_the_copy(settings: Settings) -> tuple[int, list[Alert]]:
    sent: list[Alert] = []
    if port := os.environ.get("BT_RESTORED_PORT"):
        settings = settings.model_copy(update={"backup_host": f"127.0.0.1:{port}"})
    return backup.main([], settings, lambda alert, _: sent.append(alert)), sent


def _backup(*words: str, code: int = 0) -> str:
    return _compose("exec", "-T", "backup", "bash", "/backup.sh", *words, code=code)


def _look(command: str) -> list[str]:
    """In the container that makes the copies."""
    said = _compose("exec", "-T", "-u", "postgres", "backup", "sh", "-ec", command)
    return said.splitlines()


def test_the_copy_of_the_stack_was_read_back(
    settings: Settings, conn: psycopg.Connection[tuple[object, ...]]
) -> None:
    """The first one is made as soon as the stack runs, and from then on every change is copied."""
    assert _check_the_copy(settings) == (0, [])
    since = conn.execute(backup.LAST_CHANGE).fetchone()
    assert since == conn.execute("SELECT now()").fetchone()
    # Prometheus hears of it, and tells it when nobody copies (rules.yml)
    query = 'time() - bt_heartbeat_timestamp_seconds{name="backup"} < 60'
    words = ("promtool", "query", "instant", "http://127.0.0.1:9090", query)
    until = time.monotonic() + 30
    while "backup" not in _compose("exec", "-T", "prometheus", *words):
        assert time.monotonic() < until, "nobody has asked the API for it"
        time.sleep(1)


def test_rows_that_come_while_the_copy_is_made(settings: Settings) -> None:
    """A computer that is switched on in the morning makes its copy while the schedule writes down
    the jobs of the day. The copy is as the database was when its rows were counted."""
    done = threading.Event()

    def write() -> None:
        with psycopg.connect(_dsn(), autocommit=True) as conn:
            while not done.wait(0.1):
                conn.execute("INSERT INTO ops.heartbeat VALUES (%s, now())", [f"copy {uuid4()}"])
            conn.execute("DELETE FROM ops.heartbeat WHERE name LIKE 'copy %'")

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        _backup("now")
    finally:
        done.set()
        writer.join()
    assert _check_the_copy(settings) == (0, [])


def test_seven_copies_are_kept() -> None:
    """And every change since the oldest of them."""
    copies = _look("ls /backup/base")
    older = [f"2001-01-0{day}T020000" for day in range(1, 9)]
    _look(
        f"cd /backup/base; mkdir {' '.join(older)}; touch ../wal/000000010000000000000000;"
        f"for one in {' '.join(older)}; do cp {copies[-1]}/backup_label $one; done"
    )
    try:
        _backup("now")
        kept = _look("ls /backup/base")
        assert kept == sorted([*older, *copies, kept[-1]])[-7:]
        assert kept[-1] > copies[-1]
        label = "\n".join(_look(f"cat /backup/base/{kept[0]}/backup_label"))
        first = label.partition("(file ")[2].partition(")")[0]
        assert _look("ls /backup/wal")[0].removesuffix(".partial") == first
    finally:
        _look("rm -rf /backup/base/2001-*")


def test_new_files_are_copied_and_all_are_compared(settings: Settings) -> None:
    """Every minute, and every night. With a file that is not as it was, the copy of the night
    does not count."""
    lake, copy = "/data/lake/of a test/x.json", "/backup/files/lake/of a test/x.json"

    def change(command: str) -> None:
        _compose("run", "--rm", "-T", "--no-deps", "--entrypoint", "sh", "restore", "-c", command)

    try:
        change(f"mkdir -p '{Path(lake).parent}' && echo 1 > '{lake}' && echo 2 > '{lake}.tmp'")
        for _ in range(2):
            _backup("files", "compare")
        assert _look(f"cat '{copy}'; ls '{Path(copy).parent}'") == ["1", "x.json"]
        original, copied = _look(f"stat --format %y '{lake}' '{copy}'")
        assert original == copied
        change(f"echo 3 > '{copy}'")
        _backup("files")
        copies = _look("ls /backup/base")
        wrong = f"lake/of a test/x.json {copy} differ"
        assert wrong in _backup("now", code=1)
        assert _look("ls /backup/base") == copies
        code, (alert,) = _check_the_copy(settings)
        assert code == 1
        assert alert.body.startswith(wrong)
    finally:
        change(f"rm -r '{Path(lake).parent}' '{Path(copy).parent}'")
        _backup("now")


def test_the_way_back(tmp_path: Path) -> None:
    """Acceptance of P4-15: a machine with nothing on it but the program, the folder with the
    copies and secrets of its own (docs/recovery.md). All is as it was before somebody made a
    mistake, with what had been written since the last full copy."""
    row = f"drill {uuid4()}"
    with psycopg.connect(_dsn(), autocommit=True) as conn:
        conn.execute("INSERT INTO ops.heartbeat VALUES (%s, now())", [row])
        time.sleep(1)
        before = conn.execute("SELECT clock_timestamp()").fetchone()
        assert before is not None
        assert isinstance(before[0], dt.datetime)
        conn.execute("DELETE FROM ops.heartbeat WHERE name = %s", [row])
        written = conn.execute("SELECT pg_current_wal_flush_lsn()").fetchone()
        assert written is not None
        query = "SELECT restart_lsn >= %s FROM pg_replication_slots WHERE slot_name = 'backup'"
        until = time.monotonic() + 10
        while conn.execute(query, written).fetchone() != (True,):
            assert time.monotonic() < until, "the change is not copied"
            time.sleep(0.1)
    # a full copy from after that moment is of no use
    _backup("now")
    copies, secrets = tmp_path / "copies", tmp_path / "secrets"
    _compose("cp", "backup:/backup", copies)
    full = sorted(path.name for path in (copies / "base").iterdir())
    (copies / "base" / "new").mkdir()  # the machine broke while it made one
    lake = copies / "files" / "lake" / "a folder"
    lake.mkdir(parents=True)
    for name, seconds in (("before.json", -1), ("after.json", 1)):
        (lake / name).write_text(name)
        written_at = before[0].replace(microsecond=0).timestamp() + seconds
        os.utime(lake / name, (written_at, written_at))
    subprocess.run(
        [REPO / "scripts" / "dev-secrets.sh"],
        env={**os.environ, "BT_SECRETS_DIR": str(secrets)}, check=True, capture_output=True,
    )  # fmt: skip
    machine = {
        "COMPOSE_PROJECT_NAME": f"{os.environ.get('COMPOSE_PROJECT_NAME', 'bt')}drill",
        "BT_BACKUP_DIR": copies,
        "BT_SECRETS_DIR": secrets,
        "BT_POSTGRES_PORT": "0",
    }
    moment = f"{to_ist(before[0]):%Y-%m-%d %H:%M:%S}"
    data = tmp_path / "data"
    folder = {"BT_DATA_DIR": data, "BT_USER": "1234:1234"}
    try:
        # its disk is not there, and Docker makes no empty folder in its place
        said = _compose("run", "--rm", "-T", "restore", code=1, **machine, **folder)
        assert f"{data}/" in said
        assert "no such file or directory" in said
        assert not data.exists()
        for name in ("lake", "raw", "anchors"):
            (data / name).mkdir(parents=True)
        said = _compose("run", "--rm", "-T", "restore", **machine, **folder)
        assert said.partition("The last change that came back: ")[2][:19] >= moment
        came = [path.stat() for path in (data / "lake" / "a folder").iterdir()]
        assert [(stat.st_uid, stat.st_gid) for stat in came] == [(1234, 1234)] * 2
        _compose("--profile", "restore", "down", "-v", **machine)
        for wrong, why in (
            ("yesterday", "the time has to look like this"),
            ("2026-12-01 10:00", "there is no copy from before 2026-12-01 10:00"),
            ("2999-12-31 10:00", "recovery ended before configured recovery target was reached"),
        ):
            said = _compose("run", "--rm", "-T", "restore", wrong, code=1, **machine)
            assert why in said
        said = _compose("run", "--rm", "-T", "restore", moment, **machine)
        assert "The last change that came back: " in said
        _compose("--profile", "core", "up", "-d", "--wait", "wal", **machine)
        # from here on the changes are those of another database
        aside = max(copies.glob("before-*")) / "base"
        assert sorted(path.name for path in aside.iterdir()) == [*full, "new"]
        assert list((copies / "wal").glob("*.partial"))
        port = _compose("port", "postgres", "5432", **machine).rpartition(":")[2].strip()
        password = (secrets / "postgres_password").read_text()
        with psycopg.connect(
            host="127.0.0.1", port=port, dbname="bt", user="bt", password=password
        ) as conn:
            query = "SELECT count(*) FROM ops.heartbeat WHERE name = %s"
            assert conn.execute(query, [row]).fetchone() == (1,)
        found = _compose("run", "--rm", "-T", "--entrypoint", "find", "restore",
                         "/data/lake/a folder", "-printf", "%f %U\\n", **machine)  # fmt: skip
        assert found == "a folder 10001\nbefore.json 10001\n"
        # nothing is written over
        said = _compose("run", "--rm", "-T", "restore", **machine, code=1)
        assert "there is a database already" in said
    finally:
        _compose("--profile", "core", "--profile", "restore", "down", "-v", **machine)


def test_each_rule_of_the_monitoring_fires_on_its_fault() -> None:
    """Acceptance of P4-14, with Prometheus's own tool."""
    folder = REPO / "docker" / "prometheus"
    image = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]["prometheus"]
    done = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{folder}:/p:ro", "--entrypoint", "promtool",
         image["image"], "test", "rules", "/p/rules_test.yml"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    rules, faults = (
        yaml.safe_load((folder / name).read_text()) for name in ("rules.yml", "rules_test.yml")
    )
    fired = {
        case["alertname"]
        for test in faults["tests"]
        for case in test["alert_rule_test"]
        if case.get("exp_alerts")
    }
    assert fired == {rule["alert"] for group in rules["groups"] for rule in group["rules"]}
