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
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode

import psycopg
import pytest
import yaml

from bt.common.calendars import TradingCalendar
from bt.common.settings import Settings
from bt.jobs.seed_calendar import seed_calendar, seed_rows
from bt.terminal.login import STEP, code
from tests.conftest import CALENDARS_DIR, CONFIG_DIR, REPO

pytestmark = pytest.mark.integration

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
