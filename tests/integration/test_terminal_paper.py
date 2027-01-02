"""The pages of a paper book (P4-03): its ledger and its plans, and nothing of a broker."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from uuid import uuid4

import psycopg
import pytest

from bt.common.numbers import grouped, percent
from bt.common.timeutil import ist_datetime
from bt.costs.model import CostModel
from bt.live import plans
from bt.live.chain import Connection
from bt.live.paper import PaperBook
from tests.integration.test_alarms import CALENDAR, Market, alarms
from tests.integration.test_executions import at, with_clock
from tests.integration.test_paper import CONFIG, costs, world
from tests.integration.test_plans import MADE, REPORT
from tests.integration.test_signal_log import new_database
from tests.integration.test_terminal import Terminal
from tests.unit.terminal.page import Page

pytestmark = pytest.mark.integration
__all__ = ["costs"]
BOOK, EVENINGS = "E2-paper-1", 21  # the last of them with a decision
SETTINGS = replace(CONFIG, data_snapshot_id="release-1")
DEAL = (
    "SELECT order_id, security_id, side, quantity FROM live.paper_orders WHERE eligible_from = %s"
)


@dataclass(frozen=True)
class Ledger:
    dsn: str
    sessions: Sequence[dt.date]
    navs: Sequence[float]

    def open(self, page: str, status: int = 200) -> Page:
        now = ist_datetime(self.sessions[-1], dt.time(20, 1))
        return Terminal(self.dsn, Market(), now).open(f"/{BOOK}/{page}", status)


def plan_for(conn: Connection, now: dt.datetime, goals: dict[int, float]) -> None:
    positions = tuple(
        plans.Position(f"S{number}", number, 0, 0, None, goal, 0.0, None)
        for number, goal in goals.items()
    )
    made = replace(MADE, report=replace(REPORT, positions=positions))
    run = plans.Run(uuid4(), now, "E2", "1", "a" * 40, "release-1")
    session = CALENDAR.next_session(now.date())
    plans.write(conn, run, BOOK, session, made, paper=True)


@pytest.fixture(scope="module")
def ledger(costs: CostModel) -> Iterator[Ledger]:
    with new_database() as dsn:
        with_clock(dsn)
        navs = []
        for evening in range(1, EVENINGS + 1):
            engine, targets = world(costs, evening, CALENDAR)
            session = engine.market.sessions[-1]
            now = ist_datetime(session, dt.time(20))
            with psycopg.connect(at(dsn, now)) as conn:
                book = PaperBook(conn, BOOK, SETTINGS, "a" * 40)
                navs.append(book.close(engine, session).nav)
                if session in targets:
                    book.decide(engine, session, targets[session], uuid4())
                    everything = dict.fromkeys(range(1, 13), 0.0) | targets[session].weights
                    plan_for(conn, now, everything)
        yield Ledger(dsn, engine.market.sessions, navs)


def held(ledger: Ledger) -> dict[str, tuple[int, float]]:
    query = "SELECT security_id, quantity, close FROM live.paper_positions WHERE session = %s"
    with psycopg.connect(ledger.dsn) as conn:
        rows = conn.execute(query, [ledger.sessions[-1]]).fetchall()
    return {f"S{number}": (quantity, float(close)) for number, quantity, close in rows}


def test_what_a_paper_book_holds(ledger: Ledger) -> None:
    page, nav = ledger.open("POS"), ledger.navs[-1]
    assert page.rows[0] == ["Symbol", "Quantity", "Price", "₹", "% of value"]
    values = {name: quantity * close for name, (quantity, close) in held(ledger).items()}
    assert page.rows[1:] == [
        [name, grouped(held(ledger)[name][0]), grouped(held(ledger)[name][1], 2),
         grouped(values[name]), percent(values[name] / nav)]
        for name in sorted(values, key=lambda name: -values[name])
    ]  # fmt: skip
    assert len(values) > 5
    last = ledger.sessions[-1]
    assert f"₹{grouped(nav)}" in page.text
    assert f"Close of {last:%a} {last.day} {last:%b}, 15:30" in page.text
    assert page.forms == []


def test_nobody_watches_a_paper_book(ledger: Ledger) -> None:
    """So there are no prices of the day to wait for. An evening without a plan changes nothing
    on the page."""
    morning = ist_datetime(CALENDAR.next_session(ledger.sessions[-1]), dt.time(11))
    with psycopg.connect(at(ledger.dsn, morning)) as conn:
        run = plans.Run(uuid4(), morning, "E2", "1", "a" * 40, "release-1")
        plans.write(conn, run, BOOK, morning.date(), "no weights yet", paper=True)
    page = Terminal(ledger.dsn, Market(), morning).open(f"/{BOOK}/POS")
    assert "No new prices" not in page.text
    assert page.rows == ledger.open("POS").rows
    assert {row[0] for row in page.rows[1:]} == held(ledger).keys()


def test_what_a_paper_book_made(ledger: Ledger) -> None:
    page, navs = ledger.open("PNL"), [1e7, *ledger.navs]
    top = [max(navs[: i + 1]) for i in range(len(navs))]
    days = [
        [f"{day:%a} {day.day} {day:%b} {day.year}", grouped(navs[i]),
         grouped(navs[i] - navs[i - 1], plus=True), percent(navs[i] / navs[i - 1] - 1, plus=True),
         percent(1 - navs[i] / top[i])]
        for i, day in enumerate(ledger.sessions, 1)
    ]  # fmt: skip
    rows = [[text.replace("\N{MINUS SIGN}", "-") for text in day] for day in reversed(days)]
    start = page.rows.index(["Close of", "Value, ₹", "Made, ₹", "Return", "Below the highest"])
    assert page.rows[start + 1 : start + 1 + len(rows)] == rows
    whole = [grouped(navs[-1] - 1e7, plus=True), percent(navs[-1] / 1e7 - 1, plus=True)]
    made = [row[-1] for row in page.rows[1:3]]
    assert made == [text.replace("\N{MINUS SIGN}", "-") for text in whole]
    assert len(page.charts) == 2
    assert page.forms == []


def test_the_orders_of_a_paper_book(ledger: Ledger) -> None:
    """How far each came, on the page of its session."""
    states = Counter[str]()
    for evening in range(0, EVENINGS, 4):
        session = CALENDAR.next_session(ledger.sessions[evening])
        page = ledger.open(f"TGT?session={session}")
        with psycopg.connect(ledger.dsn) as conn:
            query = "SELECT order_id, quantity FROM live.paper_fills WHERE session = %s"
            filled = dict(conn.execute(query, [session]).fetchall())
            orders = conn.execute(DEAL, [session]).fetchall()
        assert orders
        for order_id, number, side, quantity in orders:
            some = filled.get(order_id, 0)
            state = "done" if some == quantity else "done in part" if some else "not traded"
            state = "open" if session > ledger.sessions[-1] else state
            assert page.row(f"S{number}")[-1] == f"{side} {grouped(quantity)}, {state}"
            states[state] += 1
        assert sum(bool(row[-1]) for row in page.rows if row[0][1:].isdigit()) == len(orders)
    assert states.keys() == {"open", "done", "done in part", "not traded"}


def test_the_targets_of_a_paper_book(ledger: Ledger) -> None:
    page, nav = ledger.open("TGT"), ledger.navs[-1]
    assert page.rows[0][-1] == "Order"
    away = 0.0
    with psycopg.connect(ledger.dsn) as conn:
        [(target,)] = conn.execute(
            "SELECT target FROM live.paper_decisions ORDER BY seq DESC LIMIT 1"
        ).fetchall()
    for number in range(1, 13):
        quantity, close = held(ledger).get(f"S{number}", (0, 0.0))
        goal, now = target["weights"].get(str(number), 0.0), quantity * close / nav
        assert page.row(f"S{number}")[2:4] == [percent(goal), percent(now)]
        away += abs(goal - now)
    assert f"It is {percent(away, 1)} of its value away from the targets now" in page.text


def test_the_pages_of_a_paper_book(ledger: Ledger) -> None:
    page = ledger.open("HLTH")
    tabs = [name.split()[0] for name, to in page.links.items() if to.startswith(f"/{BOOK}/")]
    assert tabs == [BOOK, "POS", "PNL", "SIG", "TGT", "HLTH", "HELP"]
    assert ["08:10", "Files of the night", "missed", "the computer was off"] in page.rows
    names = [row[0] for row in page.rows]
    first = names.index("What") + 1
    assert names[first : first + 5] == [
        "Schedule",
        "Data of the day",
        "Checks of the data",
        "Targets",
        "Heads of the logs stored",
    ]
    ledger.open("SIG")
    assert ledger.open("HELP").links["Begin a new book"] == "/new"
    now = ist_datetime(ledger.sessions[-1], dt.time(20, 1))
    desk = Terminal(ledger.dsn, Market(), now)
    for path in ("/", "/go?q=tkt", f"/{BOOK}/TKT", f"/{BOOK}/TODAY", f"/{BOOK}/RISK"):
        answer = desk.client.get(path)
        assert (answer.status_code, answer.url.path) == (200, f"/{BOOK}/TGT")
    alarms(ledger.dsn, now, Market(), "money", "ZZ", "10000000", "start")
    page = desk.open("/ZZ/POS")
    books = [name for name, to in page.links.items() if to.endswith("/POS") and " " not in name]
    assert books == ["ZZ", BOOK]  # those with money come first
    assert desk.client.get("/").url.path == "/ZZ/TODAY"
