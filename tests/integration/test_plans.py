"""The log of the plans (migration 0018, P4-03) and what the alarms take from it."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal as D
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from bt.live import nav, plans
from bt.live.chain import Connection, verify_chain
from bt.live.plans import Level, Made, Position, Report, Run
from bt.portfolio.limits import Limit
from bt.portfolio.sizing import Exposure
from tests.integration.test_executions import SESSION, clock, set_clock, with_clock
from tests.integration.test_signal_log import alembic, new_database
from tests.unit.live.test_ticket_export import SHEET

pytestmark = pytest.mark.integration
MONDAY, WEDNESDAY = dt.date(2026, 6, 1), dt.date(2026, 6, 3)  # SESSION is the day between
RELEASE = "release-00000007:abc"
REPORT = Report(
    Exposure(0.9, 1.0, 0.8, 0.95),
    (
        Position("INFY", 11, 100, 120, 0.15, 0.18, 0.06, 0.012),
        Position("GONE", 99, 5, 0, None, 0.0, 0.0, None, "no trade today"),
    ),
    tuple(
        map(
            Level.of,
            (
                Limit("gross_hard", "", 0.97, None, 1.0),
                Limit("days_to_liquidate_name", "GONE", float("inf"), 3.0, 5.0),
            ),
        )
    ),
    ("H6",),
    {21: {"MOM_12_1": 0.3}},
    SHEET,
)
MADE = Made("rebalance", 1e7, 0.006, 0.011, REPORT)


def run_of(evening: dt.date, release: str = RELEASE) -> Run:
    return Run(uuid4(), clock(20, day=evening), "E2", "1", "a" * 40, release)


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        with_clock(dsn)
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def write(
    conn: Connection, session: dt.date, plan: Made | str = MADE, book: str = "E2", **more: Any
) -> None:
    """On the evening before ``session``."""
    evening = session - dt.timedelta(days=3 if session.weekday() == 0 else 1)
    set_clock(conn, clock(20, 1, day=evening))
    run = replace(run_of(evening, more.pop("release", RELEASE)), **more.pop("of", {}))
    plans.write(conn, run, book, session, plan, **{"paper": False, **more})


def test_a_plan_comes_back_as_it_was(conn: Connection) -> None:
    write(conn, SESSION)
    [row] = conn.execute("SELECT kind, nav, volatility, var, problem FROM live.plans").fetchall()
    assert row == ("rebalance", 1e7, 0.006, 0.011, None)
    [(stored,)] = conn.execute("SELECT report FROM live.plans").fetchall()
    limits = (REPORT.limits[0], replace(REPORT.limits[1], value=None))
    assert plans.read(stored) == replace(REPORT, limits=limits)
    assert [level.action for level in plans.read(stored).limits] == ["none", "block"]
    assert verify_chain(conn, "live.plans").breaks == ()


def test_a_limit_is_held_against_the_level_it_is_over() -> None:
    level = Level("days_to_liquidate_name", "INFY", 4.0, 3.0, 5.0, "alert")
    assert str(level) == "days to sell INFY 4.0 (at most 3.0)"
    assert str(replace(level, value=6.0, action="block")) == "days to sell INFY 6.0 (at most 5.0)"
    assert (
        str(replace(level, value=None, hard=None)) == "days to sell INFY without end (at most 3.0)"
    )
    assert str(replace(level, soft=None, action="block")) == "days to sell INFY 4.0 (at most 5.0)"


def test_what_the_next_evening_asks(conn: Connection) -> None:
    assert plans.before(conn, "E2", SESSION) == (None, None)
    assert plans.made_from(conn, "E2", SESSION) == set()
    write(conn, MONDAY)
    later = replace(MADE, kind="risk", report=replace(REPORT, exposure=Exposure(0.5, 1.0, 1.0)))
    write(conn, SESSION, later)
    write(conn, SESSION, later, book="other")
    write(conn, SESSION, later, release="release-00000008:abc")
    assert plans.made_from(conn, "E2", SESSION) == {RELEASE, "release-00000008:abc"}
    assert plans.made_from(conn, "E2", MONDAY) == {RELEASE}
    # A second run of the same evening asks for what was before both.
    assert plans.before(conn, "E2", SESSION) == (REPORT.exposure, MONDAY)
    assert plans.before(conn, "E2", WEDNESDAY) == (later.report.exposure, MONDAY)
    write(conn, WEDNESDAY, replace(MADE, kind="build"))
    assert plans.before(conn, "E2", WEDNESDAY) == (later.report.exposure, MONDAY)
    assert plans.last(conn, "E2") == WEDNESDAY
    write(conn, dt.date(2026, 6, 4), "the data is not in")
    assert (plans.last(conn, "E2"), plans.last(conn, "E3")) == (WEDNESDAY, None)
    assert plans.before(conn, "E2", dt.date(2026, 6, 5)) == (REPORT.exposure, WEDNESDAY)
    assert plans.made_from(conn, "E2", dt.date(2026, 6, 4)) == set()


def test_a_plan_is_the_forecast_of_its_day(conn: Connection) -> None:
    from tests.integration.test_alarms import Market, see

    set_clock(conn, clock(8, day=MONDAY))
    nav.pay_in(conn, "E1", D(1_000_000), "start", income=False)

    def forecast() -> tuple[float | None, float | None]:
        worth = see(conn, SESSION, Market())
        return worth.volatility, worth.var

    write(conn, MONDAY, book="E1")  # the day before
    write(conn, SESSION, book="E3")
    write(conn, SESSION, book="E1", paper=True)
    write(conn, SESSION, "the data is not in", book="E1")
    assert forecast() == (None, None)
    write(conn, SESSION, replace(MADE, volatility=0.01, var=0.02), book="E1")
    write(conn, SESSION, replace(MADE, volatility=0.008, var=0.019), book="E1")
    write(conn, SESSION, "no more", book="E1")
    assert forecast() == (0.008, 0.019)  # the last plan
    for values in ((0.008, 0.019), (0.0, 0.0)):
        worth = replace(see(conn, SESSION, Market()), volatility=values[0], var=values[1])
        with conn.transaction(force_rollback=True):
            set_clock(conn, clock(16))
            nav.close(conn, "E1", SESSION, worth)
            row = conn.execute("SELECT volatility, var FROM live.nav_daily").fetchall()
        assert row == [tuple(value or None for value in values)]


def test_what_goes_on_record(conn: Connection) -> None:
    write(conn, SESSION)
    write(conn, SESSION, replace(MADE, volatility=0.0, var=0.0))  # a book without shares
    write(conn, SESSION, "the data is not in")
    bad: list[Any] = [
        {"plan": ""},
        {"book": ""},
        {"release": ""},
        *({"plan": replace(MADE, nav=value)} for value in (0.0, -1.0, float("inf"))),
        *({"plan": replace(MADE, volatility=value)} for value in (-0.01, float("nan"))),
        *({"plan": replace(MADE, var=value)} for value in (-0.01, float("inf"))),
        {"plan": replace(MADE, kind="other")},
    ]
    for case in bad:
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            write(conn, SESSION, **case)
    set_clock(conn, clock(20, day=MONDAY))
    half = """
        INSERT INTO live.plans (run_id, as_of, strategy_id, strategy_version, code_git_sha,
                                data_snapshot_id, book, session, paper, problem, kind, nav)
        VALUES (%s, %s, 'E2', '1', 'a', 'r', 'E2', %s, false, %s, 'risk', 1)
    """
    early, late = clock(19, day=MONDAY), clock(21, day=MONDAY)
    for problem in ("why", None):  # a plan with a problem, a plan without its parts
        with pytest.raises(psycopg.errors.CheckViolation, match="plan_or_problem"):  # noqa: SIM117
            with conn.transaction():
                conn.execute(half, [UUID(int=1), early, SESSION, problem])
    run = replace(run_of(MONDAY), as_of=late)
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        plans.write(conn, run, "E2", SESSION, "from the future", paper=False)
    run = run_of(MONDAY)
    plans.write(conn, run, "E2", SESSION, "why", paper=False)
    with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
        plans.write(conn, run, "E2", SESSION, "why", paper=False)
    set_clock(conn, clock(15, 30))
    with pytest.raises(psycopg.errors.CheckViolation, match="before_the_close"):  # noqa: SIM117
        with conn.transaction():
            plans.write(conn, run_of(MONDAY), "E2", SESSION, MADE, paper=False)


def test_a_downgrade_does_not_destroy_the_record() -> None:
    with new_database() as dsn:
        with_clock(dsn)
        with psycopg.connect(dsn) as conn:
            write(conn, SESSION)
        refused = alembic(dsn, "downgrade", "0017")
        assert "live.plans holds rows; a downgrade would destroy the record" in refused.stderr
    with new_database() as dsn:
        assert alembic(dsn, "downgrade", "0017").returncode == 0
        assert alembic(dsn, "upgrade", "head").returncode == 0
