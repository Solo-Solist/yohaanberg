"""P4-11: the pages of the terminal as JSON for scripts, and the code that ends a stop."""

from __future__ import annotations

import json
from typing import Any

import psycopg
import pytest

from bt.common.timeutil import to_ist
from bt.terminal.commands import PAGES
from bt.terminal.login import STEP, code
from tests.integration.test_alarms import Market
from tests.integration.test_executions import at
from tests.integration.test_plans import write
from tests.integration.test_terminal import MORNING, OPEN, Terminal, begun, day, shared
from tests.unit.live.ticket_fixtures import SESSION
from tests.unit.terminal.test_login import KEY, RAW

pytestmark = pytest.mark.integration
__all__ = ["day", "shared"]
PAPER = "E2-paper-1"


@pytest.fixture(scope="module", autouse=True)
def paper(shared: str) -> None:
    with psycopg.connect(at(shared, OPEN)) as conn:
        write(conn, SESSION, book=PAPER, paper=True)


def ask(desk: Terminal, path: str, status: int = 200) -> Any:
    answer = desk.client.get(f"/api/v1/books{path}")
    assert answer.status_code == status, answer.text
    if status == 200:
        assert answer.headers["content-type"] == "application/json"
        assert answer.headers["cache-control"] == "no-store"
        return json.loads(answer.text, parse_constant=pytest.fail)
    assert answer.headers["content-type"] == "application/problem+json"
    problem = answer.json()
    assert problem["status"] == status
    return problem["detail"]


def test_every_page(shared: str, day: Market) -> None:
    for book, now in (("DAY", OPEN), ("DAY", MORNING), (PAPER, OPEN)):
        desk = Terminal(shared, day, now)
        for name, page in PAGES.items():
            if book == PAPER and not page.paper:
                assert (
                    ask(desk, f"/{book}/{name}", 404)
                    == f"{PAPER} is a paper book, it has no {name}"
                )
                continue
            found = ask(desk, f"/{book}/{name}")
            assert (found["book"], found["page"]) == (book, name)
            assert found["now"] == to_ist(now).isoformat()
            assert found["now"].endswith("+05:30")


def test_the_books(shared: str, day: Market) -> None:
    books = {row["book"]: row["paper"] for row in ask(Terminal(shared, day, OPEN), "")}
    assert (books["DAY"], books[PAPER]) == (False, True)


def test_it_says_what_the_page_says(shared: str, day: Market) -> None:
    desk = Terminal(shared, day, OPEN)
    found = ask(desk, "/DAY/POS")
    assert (found["seen"]["nav"], found["seen"]["today"]) == (9_910_000.0, -90_000.0)
    assert found["seen"]["at"] == "2026-06-02T10:00:00+05:30"
    held = {row["symbol"]: (row["quantity"], row["mark"]) for row in found["seen"]["positions"]}
    page = desk.open("/DAY/POS")
    assert held.keys() == {row[0] for row in page.rows if len(row) > 5 and row[0] in held}
    assert held["INFY"] == (4000, 1470.0)

    found = ask(desk, "/DAY/TKT")
    [first, second] = found["found"]["lines"]
    assert (first["ticket_id"], first["side"], first["quantity"]) == (
        "DAY-20260602-1-01",
        "SELL",
        500,
    )
    assert (first["low"], first["now"]) == (2910.0, 3030.0)
    assert (found["session"], found["count"]["open"]) == ("2026-06-02", 2)
    assert second["status"] == "open"
    earlier = ask(desk, "/DAY/TKT?session=2026-06-01")
    assert (earlier["session"], earlier["found"]) == ("2026-06-01", None)

    levels = ask(desk, "/DAY/RISK")["readings"]
    assert {row["level"] for row in levels} >= {"K1", "K2", "K3", "K4"}


def test_what_a_script_did_wrong(shared: str, day: Market) -> None:
    desk = Terminal(shared, day, OPEN)
    assert ask(desk, "/GONE/POS", 404) == "there is no book GONE"
    assert ask(desk, "/DAY/WHAT", 404) == "there is no page WHAT"
    assert ask(desk, "/DAY/TKT?session=2JUN", 422) == "'2JUN' is not a day"


def test_to_go_on_after_a_stop_takes_a_code_of_its_own(shared: str) -> None:
    """The step-up of the spec (11 s6): an open page is not enough."""
    kite = begun(shared, "OPENED")
    desk = Terminal(shared, kite, OPEN, login_key=KEY)
    step = int(OPEN.timestamp()) // STEP
    assert desk.client.get("/OPENED/RISK").status_code == 401
    page = desk.open("/", 401)
    assert desk.send(page.forms[0], code=code(RAW, step)).title.startswith("Today - ")
    page = desk.send(desk.open("/OPENED/RISK").form("/stop"), note="the power is out")  # no code
    [stop] = ask(desk, "/OPENED/POS")["stops"]
    assert (stop["level"], stop["detail"]) == ("K5", "the power is out")
    form = page.form("/resume")
    assert form.fields == {"note": "", "code": ""}
    for typed, said in (
        ("", "This is not the code of this minute."),
        (code(RAW, step), "This code was used already: wait for the next one."),
    ):
        page = desk.send(form, 422, note="it is back", code=typed)
        assert page.said[1] == said
        assert page.form("/resume").fields == {"note": "it is back", "code": ""}
    # a code is not used up by a form that was wrong
    page = desk.send(form, 422, note=" ", code=code(RAW, step + 1))
    assert page.said[1] == "The reason is missing."
    page = desk.send(form, note="it is back", code=code(RAW, step + 1))
    assert page.said == ["The stop has ended. New tickets can be given out again."]


def test_what_the_pages_say_about_the_login(shared: str, day: Market) -> None:
    desk = Terminal(shared, day, OPEN)
    said = "none, so only this machine gets an answer"
    assert desk.open("/DAY/HLTH").row("Login")[1:3] == ["", said]
    assert desk.open("/DAY/HELP").forms == []
    assert desk.open("/DAY/RISK").forms != []
    desk = Terminal(shared, day, OPEN, login_key=KEY)
    desk.send(desk.open("/", 401).forms[0], code=code(RAW, int(OPEN.timestamp()) // STEP))
    assert desk.open("/DAY/HLTH").row("Login")[2] == "a code from the phone every morning"
    [leave] = desk.open("/DAY/HELP").forms
    assert leave.action == "/logout"
    desk.send(leave, 401)  # the first page asks for a code again
