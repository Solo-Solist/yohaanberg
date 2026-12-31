"""The paper ledger (migration 0011, P4-04): a book closed evening by evening in a database
is the book of one backtest."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator, Mapping
from dataclasses import replace
from decimal import Decimal as D
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules
from bt.costs.model import CostModel
from bt.eval.event.engine import (
    Book,
    Context,
    DayRecord,
    EventConfig,
    EventEngine,
    MarketData,
    TargetPortfolio,
)
from bt.eval.registry import InMemoryRegistry
from bt.live.chain import Connection, verify_chain
from bt.live.paper import DECISIONS, NAV_DAILY, PaperBook, PaperError
from tests.conftest import CONFIG_DIR, TEST_REGISTERED_ON, test_hypothesis
from tests.integration.test_signal_log import alembic, new_database
from tests.unit.eval.event.engine_fixtures import H, busy_world

pytestmark = pytest.mark.integration
# Decisions have to be on record before the open, so these sessions are in the future.
LATER = TradingCalendar("NSE", dt.date(2031, 1, 1), dt.date(2031, 12, 31), {}, {})
CONFIG = EventConfig(H, D("10000000"), dividend_payment_lag=2)
DAYS = 50


@pytest.fixture(scope="module")
def costs() -> CostModel:
    return CostModel.from_config(CONFIG_DIR, MarketRules.from_config(CONFIG_DIR))


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def world(
    costs: CostModel, known: int = DAYS, calendar: TradingCalendar = LATER
) -> tuple[EventEngine, dict[dt.date, TargetPortfolio]]:
    rules = MarketRules.from_config(CONFIG_DIR)
    return busy_world(calendar, rules, costs, seed=2, count=DAYS, known=known)


def paper(conn: Connection, evening: int = 1, name: str = "E1", **changes: Any) -> PaperBook:
    config = replace(CONFIG, data_snapshot_id=f"release-{evening}", **changes)
    return PaperBook(conn, name, config, "a" * 40)


class InversePrice:
    """Weights from the closes, the cash and the holdings of the evening."""

    params: Mapping[str, object] = {}

    def on_decision(self, ctx: Context) -> TargetPortfolio | None:
        names = {sid: 1 / float(close) for sid, close in ctx.closes.items()}
        keep = 0.9 * (1 - float(ctx.buying_power) / ctx.nav / 2)
        total = sum(names.values()) + 1e-6 * len(ctx.positions)
        return TargetPortfolio(weights={sid: keep * x / total for sid, x in names.items()})


# --------------------------------------------------------------- against one backtest


@pytest.mark.parametrize(
    "changes",
    [
        # so small that the usable part of the sales decides what can be bought
        {"usable_sale_proceeds": D("0.4"), "initial_cash": D("2000000")},
        # so large that the last decision finds orders of the one before still open
        {"exec_style": "OPEN_NEXT", "delay_days": 2, "initial_cash": D("20000000")},
    ],
)
def test_the_book_is_the_one_of_a_backtest(
    conn: Connection, costs: CostModel, changes: dict[str, Any]
) -> None:
    run = uuid4()
    for evening in range(1, DAYS + 1):  # each time a new process that knows the market so far
        engine, targets = world(costs, evening)
        session = engine.market.sessions[-1]
        book = paper(conn, evening, **changes)
        book.close(engine, session)
        if session in targets:
            book.decide(engine, session, targets[session], run)

    engine, targets = world(costs)
    book = paper(conn, **changes)
    parity = book.shadow(engine)
    assert len(parity.distance) == DAYS
    assert (parity.worst, parity.usual, parity.passed) == (0.0, 1.0, True)

    held: list[tuple[Any, ...]] = []
    orders: list[tuple[Any, ...]] = []

    def watch(day: DayRecord, book: Book, target: TargetPortfolio | None) -> None:
        for sid, quantity in sorted(book.ledger.positions.items()):
            held.append((day.session, sid, quantity, book.marks[sid]))
        if target is not None:
            orders.extend(
                (day.session, o.eligible_from, o.order_id, o.security_id, o.side.value, o.quantity)
                for o in book.orders
            )

    backtest = engine.replay(targets, book.config, watch)

    def rows(query: str) -> list[tuple[Any, ...]]:
        return conn.execute(query).fetchall()

    assert rows(
        "SELECT session, nav, free, blocked, unsettled, costs, slip, stale "
        "FROM live.paper_nav_daily ORDER BY seq"
    ) == [
        (d.session, d.nav, d.free, d.blocked, d.unsettled, d.costs, d.slip, list(d.stale))
        for d in backtest.days
    ]
    assert rows(
        "SELECT session, order_id, decided_on, security_id, side, quantity, price, "
        "reference_price, style, (costs ->> 'stt')::numeric "
        "FROM live.paper_fills ORDER BY session, order_id"
    ) == [
        (
            *(f.session, f.order_id, f.decided_on, f.security_id, f.side.value, f.quantity),
            *(f.price, f.reference_price, f.style, f.costs.stt),
        )
        for f in sorted(backtest.fills, key=lambda f: (f.session, f.order_id))
    ]
    assert rows(
        "SELECT session, security_id, quantity, close FROM live.paper_positions ORDER BY 1, 2"
    ) == sorted(held)
    assert rows(
        "SELECT decided_on, eligible_from, order_id, security_id, side, quantity "
        "FROM live.paper_orders ORDER BY order_id"
    ) == sorted(orders, key=lambda o: o[2])
    done = rows(
        "SELECT sum(jsonb_array_length(actions)), sum(jsonb_array_length(payouts)) "
        "FROM live.paper_nav_daily"
    )
    assert done == [(len(backtest.actions), len(backtest.payouts))]
    assert done[0][0] >= done[0][1] == 1
    assert len(backtest.fills) > 100
    releases = [(f"release-{n}", "a" * 40) for n in range(1, DAYS + 1)]
    assert (
        rows("SELECT data_snapshot_id, code_git_sha FROM live.paper_nav_daily ORDER BY seq")
        == releases
    )
    assert rows("SELECT DISTINCT run_id FROM live.paper_orders") == [(run,)]
    for log in (NAV_DAILY, DECISIONS):
        assert verify_chain(conn, log).breaks == ()


def decide_live(
    conn: Connection,
    costs: CostModel,
    days: int,
    wrong: Mapping[int, float] | None = None,
    missed: int | None = None,
) -> tuple[PaperBook, EventEngine]:
    """A strategy on every evening. ``wrong``: factors on the closes that were known then
    and corrected later; ``missed``: an evening without its decision."""
    for evening in range(1, days + 1):
        engine, _ = world(costs, evening)
        session = engine.market.sessions[-1]
        if wrong and evening in wrong:
            factor = D(str(wrong[evening]))
            bars = {
                sid: replace(bar, close=bar.close * factor if sid == 1 else bar.close)
                for sid, bar in engine.market.bars(session).items()
            }
            engine.market = MarketData(
                [session], {session: bars}, {session: engine.market.liquidity(session)}
            )
        book = paper(conn, evening)
        book.close(engine, session)
        if evening != missed:
            seen = book.context(engine, session)
            target = InversePrice().on_decision(seen)
            assert target is not None
            book.decide(engine, session, target, uuid4())
    return paper(conn), world(costs, days)[0]


def registry() -> InMemoryRegistry:
    known = InMemoryRegistry()
    known.register(test_hypothesis(H), TEST_REGISTERED_ON)
    return known


def test_a_strategy_decides_live_what_it_decides_in_a_backtest(
    conn: Connection, costs: CostModel
) -> None:
    book, engine = decide_live(conn, costs, 30)
    trials = registry()
    parity = book.signal_parity(engine, InversePrice(), trials)
    assert len(parity.distance) == 29  # the backtest does not decide on its last session
    assert (parity.worst, parity.passed) == (0.0, True)
    assert book.shadow(engine).worst == 0.0
    assert trials.n_raw(H) == 1  # the strategy's run; the shadow is none


def test_a_close_that_was_corrected_later_shows(conn: Connection, costs: CostModel) -> None:
    book, engine = decide_live(conn, costs, 12, wrong={9: 1.2})
    evening = engine.market.sessions[8]
    signals = book.signal_parity(engine, InversePrice(), registry())
    assert signals.worst == signals.distance[evening] > 0.02
    assert not signals.passed
    assert max(d for day, d in signals.distance.items() if day < evening) == 0.0
    # The shadow gets the targets on record: only the marks and the sizes differ.
    held = book.shadow(engine)
    assert held.distance[evening] > 0.001
    assert max(d for day, d in held.distance.items() if day < evening) == 0.0


def test_a_missed_decision_shows(conn: Connection, costs: CostModel) -> None:
    book, engine = decide_live(conn, costs, 12, missed=7)
    parity = book.signal_parity(engine, InversePrice(), registry())
    assert parity.worst == parity.distance[engine.market.sessions[6]] > 0.4
    assert book.shadow(engine).worst == 0.0  # the shadow has the same gap


# ------------------------------------------------------------------ what is refused


def test_steps_that_do_not_follow_from_the_record(conn: Connection, costs: CostModel) -> None:
    engine, targets = world(costs, 5)
    first, second, third, *_ = engine.market.sessions
    target = targets[first]
    book = paper(conn)
    assert (book.standing(), book.values()) == ((None, frozenset()), {})
    with pytest.raises(PaperError, match=r"not the last closed session \(never\)"):
        book.decide(engine, first, target, uuid4())
    book.close(engine, first)
    for wrong in (first, third):
        with pytest.raises(PaperError, match=f"the next session is {second}, not {wrong}"):
            book.close(engine, wrong)
    with pytest.raises(PaperError, match=f"{second} is not the last closed session .{first}"):
        book.context(engine, second)
    book.decide(engine, first, target, uuid4())
    with pytest.raises(PaperError, match="has its decision already"):
        book.decide(engine, first, target, uuid4())
    with pytest.raises(PaperError, match=r"\['cost_multiplier', 'max_participation'\] changed"):
        paper(conn, cost_multiplier=0.5, max_participation=0.1).close(engine, second)
    empty = world(costs, 1)[0]
    with pytest.raises(PaperError, match=f"no bars for {second}"):
        book.close(empty, second)
    with pytest.raises(PaperError, match="other sessions than the record"):
        book.shadow(engine)
    # A second book goes its own way.
    other = paper(conn, name="O1", max_participation=0.1)
    for session in (first, second):
        other.close(engine, session)
    book.close(engine, second)
    assert other.context(engine, second).positions == {}
    context = book.context(engine, second)
    assert len(context.positions) > 5
    assert 9 not in context.positions  # it had no trades, so its order goes on
    assert book.standing() == (second, frozenset(context.positions) | {9})
    assert book.values() == {first: 1e7, second: context.nav}
    assert other.standing() == (second, frozenset())
    other.decide(engine, second, target, uuid4())
    assert target.weights is not None
    assert other.standing()[1] == {sid for sid, weight in target.weights.items() if weight}


def test_a_decision_after_the_open_does_not_count(
    conn: Connection, costs: CostModel, nse: TradingCalendar
) -> None:
    engine, targets = world(costs, 5, calendar=nse)
    first = engine.market.sessions[0]
    book = paper(conn)
    book.close(engine, first)
    with pytest.raises(psycopg.errors.CheckViolation, match="before_the_open"):
        book.decide(engine, first, targets[first], uuid4())
    conn.rollback()
    rule = conn.execute(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'before_the_open'"
    ).fetchone()
    assert rule is not None
    query = (
        f"SELECT {rule[0].removeprefix('CHECK ')} FROM (VALUES "
        "(1, '2026-12-30 08:59:59+05:30'::timestamptz, '2026-12-30'::date), "
        "(2, '2026-12-30 09:00:00+05:30', '2026-12-30')) AS t (n, created_at, eligible_from) "
        "ORDER BY n"
    )
    assert conn.execute(query).fetchall() == [(True,), (False,)]


def test_a_step_is_written_once(conn: Connection, costs: CostModel) -> None:
    """Also when two processes read the record at the same time."""
    engine, targets = world(costs, 1)
    session = engine.market.sessions[0]
    paper(conn).close(engine, session)
    paper(conn).decide(engine, session, targets[session], uuid4())
    for log in (NAV_DAILY, DECISIONS):
        again = f"INSERT INTO {log} SELECT * FROM {log}"
        with (
            pytest.raises(psycopg.errors.UniqueViolation, match="book_session"),
            conn.transaction(),
        ):
            conn.execute(again)


def test_the_record_stays(costs: CostModel) -> None:
    engine, targets = world(costs, 1)
    session = engine.market.sessions[0]
    with new_database() as dsn:
        with psycopg.connect(dsn) as conn:
            paper(conn).close(engine, session)
            paper(conn).decide(engine, session, targets[session], uuid4())
        with psycopg.connect(dsn, autocommit=True) as conn:
            for log in (NAV_DAILY, DECISIONS):
                for change in (f"UPDATE {log} SET book = 'E2'", f"DELETE FROM {log}"):
                    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
                        conn.execute(change)
        refused = alembic(dsn, "downgrade", "0010")
        assert refused.returncode != 0
        assert "live.paper_nav_daily holds rows" in refused.stderr
    with new_database() as dsn:
        assert alembic(dsn, "downgrade", "0010").returncode == 0
        assert alembic(dsn, "upgrade", "head").returncode == 0
