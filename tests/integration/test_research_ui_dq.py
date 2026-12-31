"""The data-validation page's queries against Postgres (``ops.dq_result``).

Every test runs in one transaction that is rolled back, so the database is left as found.
"""

from __future__ import annotations

import datetime as dt
import os
import urllib.request
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from bt.common.timeutil import UTC
from bt.data.quality.result import CheckResult, Severity
from bt.data.quality.store import DqStore
from bt.research_ui import data
from tests.integration.test_core_stack import _dsn

pytestmark = [pytest.mark.integration, pytest.mark.shared]
# Far in the future, so that no other test's rows share these dates.
DAY, NEXT = dt.date(2099, 3, 6), dt.date(2099, 3, 9)
EARLY = dt.datetime(2099, 3, 6, 14, 0, tzinfo=UTC)
LATE = dt.datetime(2099, 3, 6, 15, 30, tzinfo=UTC)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
    with psycopg.connect(_dsn()) as connection:
        yield connection
        connection.rollback()


def check(
    check_id: str, severity: Severity, n_fail: int, n_checked: int, day: dt.date = DAY
) -> CheckResult:
    note = "no history" if n_checked == 0 and n_fail == 0 else None
    return CheckResult(check_id, "eq_eod", day, severity, n_fail, n_checked, note=note)


def test_the_page_shows_the_latest_run_of_each_rule(
    conn: psycopg.Connection[tuple[Any, ...]],
) -> None:
    """Q01 failed in the first run and passed in the re-run: the page shows the re-run.
    Failures come first, blocking before warnings; an unjudged rule is not a pass."""
    store = DqStore(conn)
    store.write(
        [
            check("Q01", Severity.BLOCK, 4, 1800),
            check("Q02", Severity.BLOCK, 2, 1800),
            check("Q07", Severity.WARN, 3, 1800),
            check("Q09", Severity.INFO, 0, 1800),
            check("Q13", Severity.WARN, 0, 0),
        ],
        run_at=EARLY,
    )
    store.write([check("Q01", Severity.BLOCK, 0, 1800)], run_at=LATE)
    store.write([check("Q01", Severity.BLOCK, 0, 1790, NEXT)], run_at=LATE)

    rows = data.dq_latest(conn, DAY)
    assert [(r.check_id, r.outcome, r.severity) for r in rows] == [
        ("Q02", "FAIL", "BLOCK"),
        ("Q07", "FAIL", "WARN"),
        ("Q13", "NOT JUDGED", "WARN"),
        ("Q01", "PASS", "BLOCK"),
        ("Q09", "PASS", "INFO"),
    ]
    q01 = next(r for r in rows if r.check_id == "Q01")
    assert (q01.n_fail, q01.run_at) == (0, LATE)
    assert rows[2].note == "no history"

    assert data.dq_dates(conn, limit=2) == [NEXT, DAY]
    overview = {row["business date"]: row for row in data.dq_overview(conn, limit=2)}
    assert list(overview) == [NEXT, DAY]
    assert overview[DAY] == {
        "business date": DAY,
        "rules run": 5,
        "blocking failures": 1,  # Q02; Q01's failure was superseded
        "warnings": 1,
        "not judged": 1,
    }
    assert overview[NEXT]["rules run"] == 1
    assert data.dq_latest(conn, dt.date(2098, 1, 1)) == []


def test_the_research_ui_service_answers() -> None:
    """The container of the research profile serves the app (ticket P2-16: "opens")."""
    port = os.environ.get("BT_RESEARCH_UI_PORT", "8501")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/_stcore/health", timeout=5) as response:
        assert response.status == 200
    with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as response:
        assert b"<title>" in response.read()
