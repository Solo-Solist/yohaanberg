"""The screens of the terminal (P4-12): pages and forms as a browser gets and sends them, with
an account and prices that are made up."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import psycopg
import pytest
from fastapi.testclient import TestClient

from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import FixedClock
from bt.jobs import WAIT
from bt.live import schedule
from bt.live.alarms import STEPS
from bt.live.broker import Ask, BrokerError
from bt.live.chain import LOGS
from bt.live.executions import log_fill, take_back
from bt.live.nav import pay_in
from bt.live.notifier import Alert, NotifierError, Outcome
from bt.live.schedule import Run
from bt.live.signal_log import Signal, append_signals
from bt.live.tickets import LeftOut, Sheet
from bt.terminal.app import create_terminal
from bt.terminal.commands import PAGES
from bt.terminal.forms import FORMS
from bt.terminal.views import VIEWS
from tests.conftest import CONFIG_DIR
from tests.integration.test_alarms import HIGHER, MONDAY, TOP, Market, alarms, begin, past
from tests.integration.test_backup import began, copied
from tests.integration.test_executions import (
    FIRST,
    SECOND,
    SELL,
    at,
    clock,
    give_out,
    own,
    positions,
    with_clock,
)
from tests.integration.test_reconcile import trades as trader
from tests.integration.test_signal_log import new_database
from tests.unit.live.test_executions import HEAD
from tests.unit.live.test_executions import SHARE as ROW
from tests.unit.live.test_ticket_export import SALE, SHEET, SHORT
from tests.unit.live.ticket_fixtures import SESSION
from tests.unit.terminal.page import Form, Page

pytestmark = pytest.mark.integration
__all__ = ["own"]
HOME, HERE = "http://127.0.0.1", ("127.0.0.1", 50000)
# what the account of ``begin`` can trade
TWO = replace(
    SHEET,
    tickets=(
        replace(SALE, quantity=500, orders=(300, 200)),
        replace(SHORT, quantity=800, orders=(400, 400)),
    ),
    left_out=(),
)


class Terminal:
    """The browser of the trader at a moment."""

    def __init__(
        self,
        dsn: str,
        kite: Ask,
        now: dt.datetime,
        outcome: Outcome = Outcome.SENT,
        **settings: Any,
    ) -> None:
        if isinstance(kite, Market):
            kite.now = now
        self.sent: list[Alert] = []

        def send(alert: Alert, _: Settings) -> Outcome:
            self.sent.append(alert)
            return outcome

        here = Settings(_env_file=None, env="test", postgres_dsn=at(dsn, now), **settings)
        app = create_terminal(here, FixedClock(now), kite, send)
        self.client = TestClient(app, base_url=HOME, headers={"origin": HOME}, client=HERE)

    def open(self, path: str, status: int = 200) -> Page:
        answer = self.client.get(path)
        assert answer.status_code == status, answer.text
        return Page(answer.text)

    def send(self, form: Form, status: int = 200, button: str = "", **typed: str) -> Page:
        """What the browser sends for a click on a button; Enter is the first one."""
        assert typed.keys() <= form.fields.keys()
        adds = form.buttons[button] if button else next(iter(form.buttons.values()))
        answer = self.client.post(form.action, data=form.fields | typed | adds)
        assert answer.status_code == status, answer.text
        return Page(answer.text)


def issue(dsn: str, now: dt.datetime, sheet: Sheet = TWO, book: str = "E1") -> None:
    with psycopg.connect(at(dsn, now)) as conn:
        give_out(conn, sheet, book, now)


def steps(page: Page) -> list[tuple[str, str]]:
    """What there is to do today, and its state."""
    return [(row[1], row[2]) for row in page.rows if row and row[0][2:3] == ":"]


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        with_clock(dsn)
        yield dsn


# ---------------------------------------------------------------------------- acceptance


def test_from_the_ticket_to_the_comparison_with_the_broker(own: str) -> None:
    """Acceptance (build plan P4-12): a session of the trader, with nothing but the screens."""
    kite = begin(own)

    # before the market opens
    desk = Terminal(own, kite, clock(8, 25))
    first, tickets, compare, value = steps(desk.open("/E1/TODAY"))
    assert first == ("Compare with the broker", "now")
    assert (tickets[1], compare[1], value[1]) == ("later", "later", "later")
    page = desk.send(desk.open("/E1/RECON").form("/RECON/compare"))
    assert page.said == ["No difference on Tue 2 Jun at 08:25."]
    issue(own, clock(8, 30))
    page = Terminal(own, kite, clock(8, 31)).open("/E1/TODAY")
    assert steps(page)[:3] == [
        ("Compare with the broker", "done"),
        ("Trade the urgent tickets", "later"),
        ("Trade the other tickets until 15:20", "later"),
    ]

    # the first ticket is sold in Kite in two trades, and typed at their average
    assert alarms(own, clock(14, 31), kite, "watch", "E1") == (0, [])
    kite.trade("M&M", SELL, 300, clock(14, 32), "2984")
    kite.trade("M&M", SELL, 200, clock(14, 32), "2985.25")
    desk = Terminal(own, kite, clock(14, 33))
    page = desk.open("/E1/TKT")
    assert page.chosen == FIRST
    form = page.form("/TKT/fill", ticket=FIRST)
    assert (form.fields["quantity"], form.fields["price"], form.fields["time"]) == (
        "500", "", "14:33",
    )  # fmt: skip
    page = desk.send(form, price="2984.50", time="14:32")
    [said] = page.said
    assert said.startswith("M&M: 500 of 500 filled at 2,984.50. On record.")
    # the second one only in part
    assert page.chosen == SECOND
    kite.trade("INFY26JUNFUT", SELL, 400, clock(14, 40), "1500.50")
    desk = Terminal(own, kite, clock(14, 41))
    page = desk.open("/E1/TKT")
    page = desk.send(page.form("/fill", ticket=SECOND), quantity="400", price="1500.5")
    assert page.chosen == SECOND
    assert page.form("/fill", ticket=SECOND).fields["quantity"] == "400"
    reason = "the price stayed outside the limits"
    page = desk.send(page.form("/skip", ticket=SECOND), reason=reason)
    assert page.chosen is None
    assert page.row("M&M")[-1] == "done at 2,984.50"
    assert page.row("INFY26JUNFUT")[-1] == f"in part 400 at 1,500.50: {reason}"

    # after the close the trades of the broker take the place of what was typed
    desk = Terminal(own, kite, clock(15, 45))
    page = desk.open("/E1/TODAY")
    assert [state for _, state in steps(page)] == ["done", "done", "done", "now", "later"]
    page = desk.send(desk.open("/E1/RECON").form("/RECON/compare"))
    assert page.said == ["No difference on Tue 2 Jun at 15:45."]
    page = desk.open("/E1/EXEC")
    sold = [row[1:5] for row in page.rows if row[1:2] == ["SELL"] and row[-2] == "broker"]
    assert sold == [
        ["SELL", "INFY26JUNFUT", "400", "1,500.50"],
        ["SELL", "M&M", "200", "2,985.25"],
        ["SELL", "M&M", "300", "2,984.00"],
    ]
    assert "The broker's trades have taken the place of 2 that were typed." in page.text
    with psycopg.connect(own) as conn:
        assert positions(conn)["M&M"] == 500
        assert positions(conn)["INFY26JUNFUT"] == -400

    assert alarms(own, clock(16, 20), kite, "close", "E1") == (0, [])
    page = Terminal(own, kite, clock(16, 21)).open("/E1/TODAY")
    assert {state for _, state in steps(page)} == {"done"}


# ------------------------------------------------------------------------------ the pages

TCS, SBIN = "TCS26JUNFUT", "SBIN26JUNFUT"
MORNING, NIGHT = clock(8, 10, day=dt.date(2026, 6, 3)), clock(15, 50)
SATURDAY = clock(11, day=dt.date(2026, 6, 6))
OPEN = clock(10, 0, 20)


def begun(dsn: str, book: str, sheet: Sheet = TWO, code: int = 0, **moves: float) -> Market:
    """Tickets since 08:30; the watch ran at 09:59, and at 10:00 after the ``moves``."""
    kite = begin(dsn, book)
    issue(dsn, clock(8, 30), sheet, book)
    assert alarms(dsn, clock(9, 59), kite, "watch", book)[0] in (0, code)
    kite.move(**moves)
    assert alarms(dsn, clock(10), kite, "watch", book)[0] == code
    return kite


@pytest.fixture(scope="module")
def day(shared: str) -> Market:
    """The book DAY: INFY fell by 2% and M&M rose by 1%."""
    kite = begun(shared, "DAY", INFY=-0.02, **{"M&M": 0.01})
    common = {
        "as_of": clock(19, 30, day=MONDAY), "strategy_id": "E1", "strategy_version": "0.3.0",
        "code_git_sha": "4f1c" * 10, "data_snapshot_id": "2026-06-01.1",
    }  # fmt: skip
    values = [("INFY", "ensemble", -0.5)]
    values += [(name, "alpha", 1.25) for name in ("INFY", "SBIN", "NIFTY", "NEWCO")]
    signals = [
        Signal(**common, symbol=symbol, signal_name=name, value=value)  # type: ignore[arg-type]
        for symbol, name, value in values
    ]
    with psycopg.connect(at(shared, clock(19, 40, day=MONDAY))) as conn:
        append_signals(conn, UUID(int=7), signals)
    return kite


@pytest.fixture(scope="module")
def others(shared: str) -> Mapping[str, Market]:
    """NEW has money only, HALT stands at K2, DEEP ended at K4, DIFF is not what the broker
    has."""
    made = {
        "NEW": Market(),
        "HALT": begun(shared, "HALT", code=1, **{TCS: 1 / 30, "M&M": -55 / 3000}),
    }
    assert alarms(shared, clock(8), made["NEW"], "money", "NEW", "10000000", "start")[0] == 0
    made["DEEP"] = begin(shared, "DEEP")
    past(shared, "DEEP", HIGHER)
    made["DEEP"].move(INFY=-0.01)
    assert alarms(shared, clock(10), made["DEEP"], "watch", "DEEP")[0] == 1
    diff = made["DIFF"] = begun(shared, "DIFF")
    diff.trade(SBIN, SELL, 3000, clock(11), "1000")
    diff.trade("M&M", SELL, 300, clock(11, 5), "2990")
    diff.carried["INFY"] += 4000  # a bonus
    with psycopg.connect(at(shared, clock(11, 10))) as conn:
        log_fill(conn, "DIFF-20260602-1-01", 500, D(2990), dt.time(11, 5))
    desk = Terminal(shared, diff, clock(15, 45))
    desk.send(desk.open("/DIFF/RECON").form("/compare"))
    return made


@pytest.mark.parametrize(
    ("book", "now"),
    [
        ("NEW", clock(8, 5)),
        ("DAY", OPEN),
        ("DAY", clock(10, 5)),
        ("DAY", clock(16, 30)),
        ("DAY", MORNING),
        ("DAY", SATURDAY),
        ("HALT", OPEN),
        ("DEEP", OPEN),
        ("DIFF", NIGHT),
    ],
)
def test_every_page_of_every_state(
    shared: str, day: Market, others: Mapping[str, Market], book: str, now: dt.datetime
) -> None:
    desk = Terminal(shared, others.get(book, day), now)
    for code, entry in PAGES.items():
        page = desk.open(f"/{book}/{code}")
        assert page.title.endswith(
            f"{entry.name.lower() if 'open,' in page.title else entry.name} - {book}"
        )
        assert not {"None", "nan", "inf", "nan%", "Undefined"} & {*page.text.split()}, code


def test_what_stands_on_top(shared: str, day: Market, others: Mapping[str, Market]) -> None:
    for book, now, texts in (
        ("NEW", clock(8, 5), ["No close on record yet", "08:05 IST, opens at 09:15"]),
        (
            "DAY",
            OPEN,
            [
                "₹99,10,000 -90,000 (-0.90%) today 0.90% below the highest close Prices of 10:00",
                "10:00 IST, open until 15:30",
                "TKT Tickets 2 open",
            ],
        ),
        # the watch has to run each minute
        ("DAY", clock(10, 1, 30), ["Prices of 10:00"]),
        ("DAY", clock(10, 1, 31), ["No new prices since 10:00"]),
        ("DAY", clock(15, 29, 59), ["No new prices since 10:00"]),
        ("DAY", clock(15, 30), ["Prices of 10:00", "15:30 IST, closed, opens on Wed 3 Jun"]),
        ("DAY", SATURDAY, ["No close on record yet", "closed, opens on Mon 8 Jun"]),
        (
            "DEEP",
            clock(8, 10, day=dt.date(2026, 6, 3)),
            ["₹1,00,00,000 14.53% below the highest close Close of Mon 1 Jun, 16:20"],
        ),
        (
            "DEEP",
            clock(9, 16, 30, day=dt.date(2026, 6, 3)),
            ["No new prices since 16:20, Mon 1 Jun"],
        ),
    ):
        text = Terminal(shared, day, now).open(f"/{book}/HELP").text
        for wanted in texts:
            assert wanted in text, (book, now)
    books = Terminal(shared, day, OPEN).open("/DAY/PNL").links
    assert books["HALT"] == "/HALT/PNL"


def test_new_prices_come_by_themselves(shared: str, day: Market) -> None:
    for now, seconds in (
        (clock(7, 59), 0),
        (clock(8), 30),
        (clock(17, 59), 30),
        (clock(18), 0),
        (SATURDAY, 0),
    ):
        assert Terminal(shared, day, now).open("/DAY/POS").refresh == seconds
    desk = Terminal(shared, day, OPEN)
    page = desk.open("/DAY/TKT?session=2026-06-02&sheet=1&done=DAY-20260602-1-01")
    assert page.said != []
    assert page.address == "/DAY/TKT?session=2026-06-02&sheet=1"  # and not the notice again
    # the answer of a form is only in its own page
    assert desk.send(desk.open("/DAY/RISK").form("/left", all="yes")).refresh == 0


def test_the_day(shared: str, day: Market) -> None:
    page = Terminal(shared, day, OPEN).open("/DAY/TODAY")
    assert [row[2:] for row in page.rows if row and row[0][2:3] == ":"] == [
        ["now", "tickets wait for it"],
        ["now", "0 of 1 have a result"],
        ["later", "0 of 1 have a result"],
        ["later", "after the last trade"],
        ["later", "the job alarms close puts it on record"],
    ]
    assert page.row("INFY", "-1,20,000") == ["INFY", "-1,20,000", "M&M", "+30,000"]
    levels = [row for row in page.rows if row and row[0][:1] == "K"]
    assert levels == [
        ["K0", "lost today", "0.90%", "1.00%", "90%", "a message, nothing stops"],
        ["K1", "lost today", "0.90%", "1.26%", "71%", "no position gets larger"],
        ["K2", "lost today", "0.90%", "1.50%", "60%", "no position gets larger"],
    ]
    [chart] = map(json.loads, page.charts)
    assert chart == {
        "form": "percent",
        "points": [["09:59", 0.0, "0"], ["10:00", pytest.approx(-0.009), "\N{MINUS SIGN}90,000"]],
        "axis": [[1, "10:00"]],
        "levels": [["K1", pytest.approx(-0.0126, abs=1e-5)], ["K2", -0.015]],
    }
    page = Terminal(shared, day, MORNING).open("/DAY/TODAY")
    assert page.said == [
        "2 tickets of Tue 2 Jun have no result. There are no new tickets until they do."
    ]
    page = Terminal(shared, day, SATURDAY).open("/DAY/TODAY")
    assert "There is no trading today. The market is closed, opens on Mon 8 Jun." in page.text
    assert steps(page) == []


def test_the_tickets_at_the_prices_of_the_minute(shared: str, day: Market) -> None:
    desk = Terminal(shared, day, OPEN)
    page = desk.open("/DAY/TKT")
    why = "single name long 0.042 over 0.03; top10 gross 0.262 over 0.25; gross 2.1 over 2"
    assert page.row("M&M") == [
        "1", "09:20 urgent", "SELL", "M&M", "500", "2 x 250",
        "3,014.85", "2,910.00", "3,090.00", "3,030.00", "0.15", why, "open",
    ]  # fmt: skip
    assert page.row("INFY26JUNFUT") == [
        "2", "14:30", "SELL", "INFY26JUNFUT", "800 2 lots", "2 x 400",
        "1,500.00", "1,470.00", "1,530.00", "1,500.00", "0.12", "signal -21.5 bp a day", "open",
    ]  # fmt: skip
    assert "Sheet 1, given out 08:30: 2 open. Buy ₹0.00 crore, sell ₹0.27 crore" in page.text
    answer = desk.client.get("/DAY/TKT/basket/1")
    assert answer.headers["content-type"] == "application/json"
    assert answer.headers["content-disposition"] == (
        'attachment; filename="DAY-20260602-1-1000-1.json"'
    )
    assert orders(answer.json()) == [
        ("M&M", "SELL", 250, 3014.85),
        ("M&M", "SELL", 250, 3014.85),
        ("INFY26JUNFUT", "SELL", 400, 1500.0),
        ("INFY26JUNFUT", "SELL", 400, 1500.0),
    ]
    for number in (0, 2):
        assert desk.client.get(f"/DAY/TKT/basket/{number}").status_code == 404
    # without new prices the start prices are those of the sheet
    desk = Terminal(shared, day, clock(10, 5))
    page = desk.open("/DAY/TKT")
    assert page.row("M&M")[6:10] == ["2,985.00", "2,910.00", "3,090.00", "3,030.00 old, 10:00:00"]
    assert orders(desk.client.get("/DAY/TKT/basket/1").json())[0][3] == 2985.0
    # in the evening the price is only a price
    page = Terminal(shared, day, clock(16, 30)).open("/DAY/TKT")
    assert page.row("M&M")[6:10] == ["2,985.00", "2,910.00", "3,090.00", "3,030.00"]


def orders(basket: list[dict[str, Any]]) -> list[tuple[str, str, int, float]]:
    return [
        (
            order["instrument"]["tradingsymbol"],
            *(order["params"][name] for name in ("transactionType", "quantity", "price")),
        )
        for order in basket
    ]


@pytest.mark.parametrize(("second", "old"), [(30, False), (29, True)])
def test_a_price_older_than_thirty_seconds_marks_its_ticket(
    shared: str, second: int, old: bool
) -> None:
    """Acceptance (build plan P4-10)."""
    book = f"OLD{second}"
    kite = begin(shared, book)
    issue(shared, clock(8, 30), book=book)
    kite.old["INFY26JUNFUT"] = clock(9, 59, second)
    assert alarms(shared, clock(10), kite, "watch", book)[0] == int(old)  # one of five names
    page = Terminal(shared, kite, OPEN).open(f"/{book}/TKT")
    start, _, _, now = page.row("INFY26JUNFUT")[6:10]
    assert (start, now) == (
        ("1,500.05", "1,500.00 old, 09:59:29") if old else ("1,500.00", "1,500.00")
    )
    assert page.row("M&M")[9] == "3,000.00"


def test_a_ticket_that_must_not_be_placed(shared: str) -> None:
    kite = begun(shared, "FAR", code=1, **{"M&M": 0.031})
    desk = Terminal(shared, kite, OPEN)
    page = desk.open("/FAR/TKT")
    assert page.row("M&M")[-1] == "Do not place it: price moved"
    assert "The basket holds what is left of the open tickets, at the start prices of 10:00, " in (
        page.text
    )
    assert "without M&M." in page.text
    assert {name for name, *_ in orders(desk.client.get("/FAR/TKT/basket/1").json())} == {
        "INFY26JUNFUT"
    }


def test_the_sheets_of_a_day(shared: str) -> None:
    kite = begin(shared, "TWICE")
    issue(shared, clock(8, 30), book="TWICE")
    one = replace(
        TWO, tickets=TWO.tickets[:1], left_out=(LeftOut("L&T<b>", Side.BUY, 1200, "reduce_only"),)
    )
    issue(shared, clock(10), one, "TWICE")
    desk = Terminal(shared, kite, clock(10, 5))
    page = desk.open("/TWICE/TKT")
    assert "Sheet 2 of 2, given out 10:00: 1 open." in page.text
    assert page.row("L&T<b>") == ["BUY", "L&T<b>", "1,200", "reduce only"]
    assert page.links["Sheet 1"] == "/TWICE/TKT?session=2026-06-02&sheet=1"
    page = desk.open(page.links["Sheet 1"])
    assert "Sheet 1 of 2, given out 08:30: 2 not traded." in page.text
    assert page.row("M&M")[-1] == "not traded new sheet"
    printed = desk.client.get(page.links["Sheet to print"])
    assert "TWICE: tickets for Tue 02 Jun 2026, sheet 1</h1>" in printed.text
    assert "style-src 'unsafe-inline'" in printed.headers["content-security-policy"]
    # another day
    page = desk.open("/TWICE/TKT?session=2026-06-01")
    assert "There are no tickets for Mon 1 Jun." in page.text
    assert page.links["Tue 2 Jun"] == "/TWICE/TKT?session=2026-06-02"
    page = desk.open("/TWICE/TKT?session=soon", status=404)
    assert page.said == ["'soon' is not a day."]
    for path in ("sheet", "basket/1"):
        assert desk.client.get(f"/TWICE/TKT/{path}?session=2026-06-01").status_code == 404


def test_positions(shared: str, day: Market, others: Mapping[str, Market]) -> None:
    page = Terminal(shared, day, OPEN).open("/DAY/POS")
    assert page.rows[1:] == [
        ["INFY", "4,000", "1,470.00", "58,80,000", "59.33%", "-1,20,000"],
        [TCS, "-1,050", "3,000.00", "-31,50,000", "-31.79%", "0"],
        ["M&M", "1,000", "3,030.00", "30,30,000", "30.58%", "+30,000"],
        [SBIN, "-3,000", "1,000.00", "-30,00,000", "-30.27%", "0"],
    ]
    assert "together ₹1.51 crore or 152% of the value; net +27.9%." in page.text
    # the watch saw trades of the broker that nobody has written down
    diff = others["DIFF"]
    assert alarms(shared, clock(15, 29), diff, "watch", "DIFF")[0] in (0, 1)
    page = Terminal(shared, diff, NIGHT).open("/DIFF/POS")
    [said] = page.said
    assert said.startswith("2 positions are not yet as they are in the book")
    assert page.row(SBIN)[1::5] == ["-6,000", "-3,000"]
    assert page.row("M&M")[1::5] == ["700", "500"]
    assert page.row("INFY")[-1] == ""


def test_profit_and_loss(shared: str) -> None:
    kite = begin(shared, "PAST")
    past(shared, "PAST", TOP)
    kite.move(INFY=-0.001)
    assert alarms(shared, clock(10), kite, "watch", "PAST")[0] == 0
    page = Terminal(shared, kite, OPEN).open("/PAST/PNL")
    assert page.rows[:3] == [
        ["", "today", "this month", "this year", "since the start"],
        ["Made, ₹", "-6,000", "-10,06,000", "-6,000", "-6,000"],
        ["Return", "-0.06%", "-9.15%", "-0.06%", "-0.06%"],
    ]
    assert page.rows[4:6] == [
        ["Mon 1 Jun 2026", "1,00,00,000", "-10,00,000", "-9.09%", "9.09%", "-"],
        ["Fri 29 May 2026", "1,10,00,000", "+10,00,000", "+10.00%", "0.00%", "+1,00,00,000"],
    ]
    assert page.row("start") == ["Mon 2 Mar 09:00", "+1,00,00,000", "paid in", "start"]
    value, drawdown = map(json.loads, page.charts)
    assert [point[1:] for point in value["points"]] == [
        [pytest.approx(110), "+10.00%"],
        [pytest.approx(100), "0.00%"],
    ]
    assert [point[1] for point in drawdown["points"]] == pytest.approx([0, -1 / 11])
    assert drawdown["levels"] == [["K3", -0.1], ["K4", -0.15]]


def test_signals(shared: str, day: Market) -> None:
    desk = Terminal(shared, day, OPEN)
    page = desk.open("/DAY/SIG")
    assert page.rows == [
        ["Symbol", "ensemble", "alpha"],
        ["INFY", "-0.50", "+1.25"],
        ["NEWCO", "-", "+1.25"],
        ["NIFTY", "-", "+1.25"],
        ["SBIN", "-", "+1.25"],
    ]
    assert "E1 0.3.0, as of Mon 1 Jun 19:30" in page.text
    page = desk.open("/DAY/SIG?symbol=INFY26JUNFUT")  # a future is asked by its share
    assert page.rows == [
        ["As of", "Strategy", "Signal", "Value", "Expected in 21 sessions"],
        ["Mon 1 Jun 19:30", "E1", "alpha", "+1.25", "-"],
        ["Mon 1 Jun 19:30", "E1", "ensemble", "-0.50", "-"],
    ]
    assert "There are no signals of WIPRO on record." in desk.open("/DAY/SIG?symbol=WIPRO").text


# ------------------------------------------------------------------------------ the forms


def written(dsn: str) -> dict[str, int]:
    """Rows of each log."""
    with psycopg.connect(dsn) as conn:
        return {log: conn.execute(f"SELECT count(*) FROM {log}").fetchall()[0][0] for log in LOGS}


SHARE, FUTURE = {"ticket": "DAY-20260602-1-01"}, {"ticket": "DAY-20260602-1-02"}
FILL = {"quantity": "500", "price": "2985", "time": "10:00"}
BONUS = {"symbol": "INFY", "quantity": "4000", "price": "0", "note": "bonus 1:1"}
MONEY = {"amount": "5000", "kind": "in", "note": "a deposit"}


@pytest.mark.parametrize(
    ("code", "form", "typed", "said"),
    [
        ("TKT", "fill", SHARE | FILL | {"price": ""}, "The price has to be a number above zero"),
        ("TKT", "fill", SHARE | FILL | {"price": "-2985"}, "The price has to be a number above"),
        ("TKT", "fill", SHARE | FILL | {"quantity": "0"}, "The quantity has to be a number above"),
        ("TKT", "fill", SHARE | FILL | {"quantity": "1.5"}, "The quantity has to be a whole "),
        ("TKT", "fill", SHARE | FILL | {"time": "25:00"}, "The time has to be like 14:52, not"),
        ("TKT", "fill", SHARE | FILL | {"time": "10:01"}, "10:01 is still to come."),
        ("TKT", "fill", SHARE | FILL | {"time": "08:29"}, "DAY-20260602-1-01 was given out after"),
        ("TKT", "fill", SHARE | FILL | {"price": "2909"}, "2,909.00 is outside the limits, "),
        ("TKT", "fill", SHARE | FILL | {"quantity": "501"}, "501 are more than the 500 left."),
        ("TKT", "fill", FUTURE | FILL | {"price": "1500"}, "500 are not whole lots of 400."),
        ("TKT", "skip", SHARE | {"reason": "  "}, "The reason is missing."),
        ("EXEC", "back", {"note": ""}, "The reason is missing."),
        ("EXEC", "back", {"note": "wrong", "row": "99999"}, "This trade is taken back already."),
        ("POS", "adjust", BONUS | {"symbol": " "}, "The symbol is missing."),
        ("POS", "adjust", BONUS | {"quantity": "x"}, "The number of shares has to be a number"),
        ("POS", "adjust", BONUS | {"quantity": "9" * 20}, "The database refused it: "),
        ("POS", "adjust", BONUS | {"price": "x"}, "The price has to be a number above zero"),
        ("POS", "adjust", BONUS | {"note": ""}, "The reason is missing."),
        ("PNL", "money", MONEY | {"amount": "-5000"}, "The amount has to be a number above zero"),
        ("PNL", "money", MONEY | {"note": ""}, "The note is missing."),
        ("PNL", "money", MONEY | {"note": "a\0b"}, "The database refused it: "),
        ("RISK", "stop", {"note": ""}, "The reason is missing."),
        ("RECON", "agree", {"note": ""}, "What you compared is missing."),
    ],
)  # fmt: skip
def test_what_cannot_be_right_is_not_written_down(
    shared: str, day: Market, code: str, form: str, typed: dict[str, str], said: str
) -> None:
    desk = Terminal(shared, day, OPEN)
    page, before = desk.open(f"/DAY/{code}"), written(shared)
    ticket = {name: value for name, value in typed.items() if name == "ticket"}

    def mine(page: Page) -> Form:
        return next(
            some
            for some in page.forms
            if some.action.endswith(f"/{form}") and ticket.items() <= some.fields.items()
        )

    page = desk.send(mine(page), 422, **typed)
    assert page.said[0].startswith(said)
    assert written(shared) == before
    assert desk.sent == []
    if form != "back":  # what was typed is still there
        assert typed.items() <= mine(page).fields.items()


def test_forms_that_no_page_has(shared: str, day: Market, others: Mapping[str, Market]) -> None:
    desk, before = Terminal(shared, day, OPEN), written(shared)
    for path, typed, said in (
        ("/DAY/PNL/money", MONEY | {"kind": "gift"}, "Say whether the money came in, went out"),
        ("/DAY/RISK/resume", {"note": "why not"}, "DAY is not stopped."),
        ("/DEEP/RISK/resume", {"note": "why not"}, "DEEP ends here; go on as a new book."),
        ("/DAY/RECON/adopt", {"note": "mine"}, "Every trade of today is in the book."),
        ("/DAY/TKT/fill", {"ticket": "HALT-20260602-1-01"}, "There is no ticket 'HALT-2026"),
        ("/DAY/TKT/skip", {}, "There is no ticket '' in DAY."),
    ):
        page = desk.send(Form(path, typed, {"": {}}), 422)
        assert page.said[-1].startswith(said)
    for path in ("/DAY/TKT/buy", "/DAY/NOPE/fill", "/WHO/PNL/money"):
        page = desk.send(Form(path, MONEY, {"": {}}), 404)
        assert page.said[0].startswith("There is no ")
    assert desk.client.get("/DAY/TKT/fill").status_code == 405
    assert written(shared) == before


def test_a_second_click_adds_nothing(shared: str) -> None:
    kite = begun(shared, "CLICK")
    desk = Terminal(shared, kite, clock(14, 40))
    first, second = "CLICK-20260602-1-01", "CLICK-20260602-1-02"
    for code, action, chosen, typed in (
        ("TKT", "fill", {"ticket": first}, {"quantity": "200", "price": "2985"}),
        ("TKT", "skip", {"ticket": second}, {"reason": "no buyers"}),
        ("POS", "adjust", {}, BONUS),
        ("PNL", "money", {}, MONEY),
    ):
        form = desk.open(f"/CLICK/{code}").form(f"/{action}", **chosen)
        before = written(shared)
        desk.send(form, **typed)
        once = written(shared)
        assert sum(once.values()) == sum(before.values()) + 1
        page = desk.send(form, 422, **typed)
        assert "in the meantime" in page.said[-1]
        assert page.said[-1].endswith("Nothing was added now.")
        assert written(shared) == once
        if code != "TKT":  # the page that comes back knows what is there
            desk.send(page.form(f"/{action}"))
            assert sum(written(shared).values()) == sum(once.values()) + 1
    page = desk.open("/CLICK/TKT")
    assert page.row("M&M")[-1] == "200 at 2,985.00, 300 left"
    assert page.row("INFY26JUNFUT")[-1] == "not traded no buyers"
    form = desk.open("/CLICK/EXEC").form("/back", row=newest(shared, "CLICK", "typed"))
    assert desk.send(form, note="wrong price").said == ["The trade is taken back."]
    assert desk.send(form, 422, note="wrong price").said == ["This trade is taken back already."]


def test_two_forms_at_the_same_time(shared: str) -> None:
    """The second one waits for the first, and then sees what it wrote."""
    now, first = clock(14, 40), "BOTH-20260602-1-01"
    desk = Terminal(shared, begun(shared, "BOTH"), now)
    fill, money = (desk.open(f"/BOTH/{code}") for code in ("TKT", "PNL"))
    typed = {"quantity": "500", "price": "2985", "time": "14:32"}
    for form, values, write in (
        (
            fill.form("/fill", ticket=first),
            typed,
            lambda conn: log_fill(conn, first, 500, D(2985), dt.time(14, 32)),
        ),
        (
            money.form("/money"),
            MONEY,
            lambda conn: pay_in(conn, "BOTH", D(5000), "a deposit", income=False),
        ),
    ):
        with (
            psycopg.connect(at(shared, now)) as other,
            psycopg.connect(shared, autocommit=True) as look,
            ThreadPoolExecutor(1) as browser,
        ):
            write(other)
            before = written(shared)
            answer = browser.submit(desk.send, form, 422, **values)
            query = "SELECT FROM pg_locks WHERE NOT granted AND locktype = 'advisory'"
            while not look.execute(query).fetchall():
                assert not answer.done()
            other.commit()
            assert "in the meantime" in answer.result(10).said[-1]
        assert sum(written(shared).values()) == sum(before.values()) + 1


def test_numbers_that_are_rarely_right_are_asked_again(shared: str) -> None:
    kite = begun(shared, "SURE")
    desk, before = Terminal(shared, kite, clock(14, 40)), written(shared)
    ticket = "SURE-20260602-1-02"
    form = desk.open("/SURE/TKT").form("/fill", ticket=ticket)
    page = desk.send(form, 422, quantity="900", price="1,540")
    [said] = page.said
    assert said == (
        "1,540.00 is outside the limits, 1,470.00 to 1,530.00 and 900 are more than the 800 left "
        "and 900 are not whole lots of 400. Correct it, or record 900 at 1,540"
    )
    form = page.form("/fill", ticket=ticket)
    # Enter only asks again, and the numbers of the question are confirmed, not others
    assert desk.send(form, 422).said == [said]
    desk.send(form, 422, button="record 900 at 1,540", price="1,550")
    assert written(shared) == before
    page = desk.send(form, button="record 900 at 1,540")
    assert page.row("INFY26JUNFUT")[-1] == "done at 1,540.00, 100 too many outside the limits"


def test_the_trades_of_the_broker(shared: str) -> None:
    kite = begun(shared, "READ")
    kite.trade("M&M", SELL, 500, clock(14, 32), "2985")
    kite.trade("INFY26JUNFUT", SELL, 400, clock(14, 35), "1500")
    kite.trade("WIPRO", Side.BUY, 10, clock(14, 36), "250")
    desk = Terminal(shared, kite, clock(14, 40))
    form = desk.open("/READ/TKT").form("/fill", ticket="READ-20260602-1-02")
    desk.send(form, price="1501")
    read = desk.open("/READ/EXEC").form("/kite")
    assert desk.send(read).said == [
        "Trades written down: 1. There before: 0. READ-20260602-1-02: you typed 800, Kite has 400. "
        "Nothing was changed; more may be coming. Without a ticket, and so not in the book: BUY 10 "
        "WIPRO. Compare with the broker to take them in."
    ]
    page = desk.open("/READ/EXEC")
    # sold at the start price, and 95 paise above it
    assert page.row("SELL", "M&M") == [
        "14:32", "SELL", "M&M", "500", "2,985.00", "14,92,500", "0.0", "1", "broker", "",
    ]  # fmt: skip
    assert page.row("INFY26JUNFUT")[6:] == [
        "-6.3", "2", "typed", "Take back because Take it back",
    ]  # fmt: skip
    assert "Bought ₹0.90 crore, sold ₹0.88 crore." in page.text  # with the first balance
    [typed] = [
        form for form in page.forms if form.fields.get("row") == newest(shared, "READ", "typed")
    ]
    page = desk.send(typed, note="only half of it")
    assert page.row("INFY26JUNFUT")[8:] == ["typed", "taken back: only half of it"]
    assert desk.send(read).said[0].startswith("Trades written down: 1. There before: 1. Without a")
    # WIPRO goes into the book on the page of the broker
    page = desk.send(desk.open("/READ/RECON").form("/compare"))
    assert page.rows[1][:4] == ["WIPRO", "0", "10", "a trade without a ticket, NSE-2026-06-02-3"]
    page = desk.send(page.form("/adopt"), note="my own purchase")
    assert page.said == ["No difference on Tue 2 Jun at 14:40."]
    page = desk.open("/READ/EXEC")
    assert page.row("WIPRO")[7:9] == ["none: my own purchase", "taken in"]
    assert desk.open("/READ/POS").row("WIPRO")[1:3] == ["10", "-"]
    # what the broker says was traded was traded
    row = newest(shared, "READ", "tradebook")
    form = Form("/READ/EXEC/back", {"row": row, "note": "not mine"}, {"": {}})
    [said] = desk.send(form, 422).said
    assert said.endswith(f"If the file was that of another account: trades take-back {row} REASON.")
    with psycopg.connect(at(shared, clock(14, 40))) as conn:
        take_back(conn, int(row), "not mine")
    out = "SELL 400 INFY26JUNFUT"
    assert f"Taken back before, and left out: {out}." in desk.send(read).said[0]
    [said] = desk.send(Form("/READ/RECON/adopt", {"note": "yes"}, {"": {}}), 422).said
    assert said.startswith(f"{out} was taken out of the book")


def newest(dsn: str, book: str, source: str) -> str:
    """The last row that was typed or came from the broker."""
    query = "SELECT max(seq) FROM live.trades WHERE book = %s AND source = %s"
    with psycopg.connect(dsn) as conn:
        return str(conn.execute(query, [book, source]).fetchall()[0][0])


def test_a_tradebook_file(shared: str) -> None:
    kite = begun(shared, "FILE")
    desk = Terminal(shared, kite, clock(16))
    page = desk.open("/FILE/EXEC")
    form = page.form("/file")

    def upload(content: bytes, status: int = 200) -> Page:
        file = {"file": ("tradebook.csv", content, "text/csv")}
        answer = desk.client.post(form.action, data=form.fields, files=file)
        assert answer.status_code == status
        return Page(answer.text)

    book = f"{HEAD}\n{ROW}\n{ROW.replace(',71,', ',72,').replace('15001', '100')}\n"
    book = book.replace("15001", "400")
    assert upload(book.encode("utf-8-sig")).said == ["Trades written down: 2. There before: 0."]
    assert upload(book.encode()).said == ["Trades written down: 0. There before: 2."]
    assert desk.open("/FILE/TKT").row("M&M")[-1] == "done at 2,984.55"
    before = written(shared)
    [said] = upload(b"date,what\n", 422).said
    assert said.startswith("The tradebook has no column ")
    [said] = upload(b"PK\xff\xfe\r\x00\n", 422).said
    assert said.startswith("The tradebook is not a CSV file: ")
    assert upload(b"x" * 5_000_001, 413).said == ["The file is larger than 5 MB."]
    assert written(shared) == before


def test_every_difference_is_resolved_on_the_screens(
    shared: str, others: Mapping[str, Market]
) -> None:
    kite = others["DIFF"]
    desk = Terminal(shared, kite, NIGHT)
    page = desk.open("/DIFF/RECON")
    assert "Differences on Tue 2 Jun at 15:45" in page.text
    ref = "NFO-2026-06-02-1"
    assert page.rows[1:4] == [
        [SBIN, "0", "-3,000", f"a trade without a ticket, {ref}", "Take it into the book below"],
        ["M&M", "-500", "-300", "more was typed than traded, ticket DIFF-20260602-1-01",
         "Take back what was typed, or compare again later"],
        ["INFY", "4,000", "8,000", "another number of shares",
         "Enter a corporate action, or read the tradebook of a day that is missing"],
    ]  # fmt: skip
    today = desk.open("/DIFF/TODAY")
    assert steps(today)[0] == ("Compare with the broker", "problem")
    assert today.row("Compare with the broker")[-1] == "differences: 3"
    # each of them where its row says
    adjust = desk.open(page.links["Enter a corporate action"]).form("/adjust")
    assert (adjust.fields["symbol"], adjust.fields["quantity"]) == ("INFY", "4000")
    assert desk.send(adjust, note="bonus 1:1").said[0] == "INFY is entered."
    trades = desk.open(page.links["Take back what was typed"])
    [typed] = [
        form for form in trades.forms if form.fields.get("row") == newest(shared, "DIFF", "typed")
    ]
    desk.send(typed, note="300 only")
    done = desk.send(desk.open("/DIFF/RECON").form("/adopt"), note="hedge by hand")
    assert done.said == ["No difference on Tue 2 Jun at 15:50."]
    assert done.row("Tue 2 Jun 15:45")[1].endswith(
        "M&M -500 here, -300 there, INFY 4,000 here, 8,000 there"
    )
    assert steps(desk.open("/DIFF/TODAY"))[0][1] == "done"
    page = desk.open("/DIFF/TODAY")
    assert page.row("Compare with the broker")[-1] == "no difference at 15:50"
    # a trade that is typed after the comparison asks for another one
    late = Terminal(shared, kite, clock(15, 55))
    form = late.open("/DIFF/TKT").form("/fill", ticket="DIFF-20260602-1-02")
    late.send(form, price="1500", time="15:20")
    again = "Read the trades of the day from Kite and compare again"
    assert late.open("/DIFF/TODAY").row(again)[2:] == ["now", "trades were added since"]


def test_kite_does_not_answer(shared: str) -> None:
    kite, before = begun(shared, "DOWN"), written(shared)

    def silent(*_: str) -> str:
        raise BrokerError("kite --json: not logged in")

    desk = Terminal(shared, silent, clock(8, 25))
    for code, action in (("RECON", "compare"), ("EXEC", "kite"), ("RISK", "left")):
        page = desk.send(desk.open(f"/DOWN/{code}").form(f"/{action}"), 422)
        assert page.said == ["Kite --json: not logged in."]
    assert desk.client.get("/DOWN/RISK/basket/1?everything=true").status_code == 502
    assert written(shared) == before
    page = desk.send(desk.open("/DOWN/RECON").form("/agree"), note="the same, 4 positions")
    assert page.said == ["You compared them by hand on Tue 2 Jun at 08:25: the same, 4 positions."]
    kite.night()


# ----------------------------------------------------------------------------- the stops


def test_a_stop_and_the_way_on(shared: str, others: Mapping[str, Market]) -> None:
    desk = Terminal(shared, others["HALT"], OPEN)
    page = desk.open("/HALT/RISK")
    why = "1.60% of NAV lost today, level 1.50%"
    assert page.said == [
        f"K2 stop since 10:00 {why}. Only trades that make a position smaller. What to do"
    ]
    for step in STEPS["reduce"][1]:
        assert step.format(book="HALT") in page.text
    assert page.row("SELL", "INFY26JUNFUT") == ["SELL", "INFY26JUNFUT", "800"]
    assert page.row("Tue 2 Jun 10:00") == ["Tue 2 Jun 10:00", "K2", why, "sent"]
    assert page.row("K2", "lost today") == [
        "K2", "lost today", "1.60%", "1.50%", "107% reached", "no position gets larger",
    ]  # fmt: skip
    assert page.row("K3")[-1] == "cut every position by half"
    # this level has no goal to cut the book to, and every page has told why there is no ticket
    assert [form.fields for form in page.forms if form.action.endswith("left")] == [{"all": "yes"}]
    assert f"K2: {why}" not in desk.open("/HALT/RECON").text
    # the ticket that makes a position smaller goes on, the other one ended
    page = desk.open("/HALT/TKT")
    assert page.row("INFY26JUNFUT")[-1] == f"not traded K2: {why}"
    assert page.chosen == "HALT-20260602-1-01"
    page = desk.send(desk.open("/HALT/RISK").form("/resume"), note="VIX is calm again")
    assert page.said == ["The stop has ended. New tickets can be given out again."]
    assert page.row("VIX is calm again") == [
        "Tue 2 Jun 10:00", "went on", "VIX is calm again", "sent",
    ]  # fmt: skip
    # after the drawdown of K4 there is no way on
    page = Terminal(shared, others["DEEP"], OPEN).open("/DEEP/RISK")
    assert [form.action for form in page.forms if form.action.endswith("resume")] == []
    assert page.links["Begin a new book"] == "/new"
    assert STEPS["close"][1][0] in page.text


def test_the_stop_of_the_trader(shared: str) -> None:
    kite = begun(shared, "HAND")
    desk = Terminal(shared, kite, OPEN)
    page = desk.send(desk.open("/HAND/RISK").form("/stop"), note="power is out")
    assert page.said[0] == (
        "K5 stop since 10:00 power is out. There are no tickets until you go on. What to do"
    )
    assert page.said[1].startswith("The book is stopped, and a message is on its way")
    [alert] = desk.sent
    assert alert.title == "HAND: K5, everything stops"
    assert [form.action for form in page.forms if form.action.endswith("stop")] == []
    assert desk.open("/HAND/TKT").chosen is None
    assert page.form("/resume").fields == {"note": ""}  # no code where there is no login
    desk.send(page.form("/resume"), note="power is back")
    # the stop is on record also when no message can go out
    silent = Terminal(shared, kite, OPEN, Outcome.FAILED)
    page = silent.send(silent.open("/HAND/RISK").form("/stop"), note="again")
    assert page.row("again")[-1] == "not sent"

    def broken(*_: object) -> Outcome:
        raise NotifierError("no chat is set")

    silent.send(page.form("/resume"), note="on")
    app = create_terminal(
        Settings(_env_file=None, env="test", postgres_dsn=at(shared, OPEN)),
        FixedClock(OPEN),
        kite,
        broken,
    )
    silent.client = TestClient(app, base_url=HOME, headers={"origin": HOME}, client=HERE)
    page = silent.send(silent.open("/HAND/RISK").form("/stop"), 422, note="no phone")
    assert page.said[0].startswith("K5 stop since 10:00 no phone.")
    assert page.said[1] == "No chat is set."


def test_what_is_left_to_cut_the_book(shared: str) -> None:
    kite = begin(shared, "CUT")
    past(shared, "CUT", TOP)
    kite.move(INFY=-26 / 1500)
    assert alarms(shared, clock(10), kite, "watch", "CUT")[0] == 1
    kite.trade("INFY", SELL, 500, clock(10, 5), "1474")
    desk = Terminal(shared, kite, clock(10, 6))
    page = desk.open("/CUT/RISK")
    assert page.form("/resume")  # after this drawdown, unlike that of K4, the book can go on
    [cut] = [form for form in page.forms if form.action.endswith("left") and not form.fields]
    page = desk.send(cut)
    trades = [row[1:5] for row in page.rows if row[1:2] in (["BUY"], ["SELL"])]
    assert trades == [
        ["BUY", TCS, "1,050", "3,015.00"],
        ["SELL", "INFY", "1,500", "1,466.60"],
        ["BUY", SBIN, "3,000", "1,005.00"],
        ["SELL", "M&M", "500", "2,985.00"],
    ]
    path = page.links["Basket for Kite, part 1 of 1"]
    answer = desk.client.get(path)
    assert answer.headers["content-disposition"] == 'attachment; filename="CUT-cut-1006-1.json"'
    assert orders(answer.json()) == [
        (symbol, side, int(quantity.replace(",", "")), float(price.replace(",", "")))
        for side, symbol, quantity, price in trades
    ]
    page = desk.send(desk.open("/CUT/RISK").form("/left", all="yes"))
    assert page.row("INFY")[3] == "3,500"
    basket = desk.client.get(page.links["Basket for Kite, part 1 of 1"])
    assert ("INFY", "SELL", 3500, 1466.6) in orders(basket.json())
    kite.carried.clear()
    kite.today.clear()
    assert desk.send(desk.open("/CUT/RISK").form("/left", all="yes")).said[-1] == (
        "Nothing is left to trade."
    )
    assert desk.client.get("/CUT/RISK/basket/1?everything=true").status_code == 404


# ----------------------------------------------------------------------------- the health


def test_what_ran_and_what_did_not(shared: str, tmp_path: Path) -> None:
    kite = begin(shared, "HLTH")
    tomorrow = SESSION + dt.timedelta(days=1)

    def look(now: dt.datetime, name: str) -> tuple[str, str]:
        page = Terminal(shared, kite, now, anchor_root=tmp_path).open("/HLTH/HLTH")
        state, last = page.row(name)[1:3]
        return state, last

    watch, compare, value = "Watch", "Comparison with the broker", "Value of the day"
    for name in (watch, compare, value):
        assert look(clock(8, 30), name) == ("look at it", "never")
    # the watch
    assert alarms(shared, clock(10), kite, "watch", "HLTH")[0] == 0
    seen = "Tue 2 Jun 10:00"
    assert look(OPEN, watch) == ("good", seen)
    assert look(clock(10, 1, 31), watch) == ("look at it", seen)  # late
    assert look(clock(15, 30), watch) == ("good", seen)
    assert look(clock(9, 16, 29, day=tomorrow), watch) == ("good", seen)
    assert look(clock(9, 16, 30, day=tomorrow), watch) == ("look at it", seen)
    # the comparison
    desk = Terminal(shared, kite, clock(15, 45))
    desk.send(desk.open("/HLTH/RECON").form("/compare"))
    assert look(clock(15, 46), compare) == ("good", "Tue 2 Jun 15:45")
    kite.carried["INFY"] = 0
    desk.send(desk.open("/HLTH/RECON").form("/compare"))
    assert look(clock(15, 46), compare) == ("look at it", "Tue 2 Jun 15:45")
    past(shared, "HLTH", {MONDAY: (1e7, 1e5)})
    assert look(clock(16, 19), value) == ("good", "Mon 1 Jun")
    assert look(clock(16, 20), value) == ("look at it", "Mon 1 Jun")
    # the checks of the evening
    assert look(OPEN, "Checks of the data") == ("", "never")
    with psycopg.connect(at(shared, OPEN)) as conn:
        conn.execute(
            "INSERT INTO ops.dq_result (dataset, business_date, check_id, severity, n_checked, "
            "n_fail, run_at) VALUES ('eod', %s, 'a', 'BLOCK', 9, 0, %s), "
            "('eod', %s, 'b', 'WARN', 9, 2, %s)",
            [MONDAY, OPEN, MONDAY, OPEN],
        )
    assert look(OPEN, "Checks of the data") == (
        "good", "Tue 2 Jun 10:00: 2 checks, 0 block, 1 warn",
    )  # fmt: skip


def test_the_jobs_of_the_day(own: str) -> None:
    kite = begin(own)
    runs = {
        "Check of the copy": Run(1, clock(5, 20), clock(5, 20), 0, "all rows are in it"),
        "Check before the day": Run(1, clock(5, 30), clock(5, 31), 0, "all is well"),
        "Lists of the morning": Run(3, clock(8, 22), clock(8, 23), WAIT, "not there yet"),
        "Comparison before the open, E1": Run(5, clock(8, 40), clock(8, 40), WAIT, "log in"),
        "Targets of the morning": Run(1, clock(8, 43)),
    }

    def look(now: dt.datetime) -> list[list[str]]:
        page = Terminal(own, kite, now).open("/E1/HLTH")
        assert page.rows[0] == ["From", "Job of today", "State", "Result"]
        return page.rows[1 : page.rows.index(["What", "State", "Last", "What runs it"])]

    with psycopg.connect(own) as conn:
        for step in schedule.steps(conn, CONFIG_DIR, SESSION):
            if step.name in runs:
                schedule.save(conn, replace(step, run=runs[step.name]))
        shown = [step.name for step in schedule.steps(conn, CONFIG_DIR, SESSION)]
    assert look(clock(8, 44))[:6] == [
        ["05:20", "Check of the copy", "done", "05:20 all rows are in it"],
        ["05:30", "Check before the day", "done", "05:31 all is well"],
        ["08:10", "Lists of the morning", "now", "08:23 not there yet"],
        ["08:20", "Comparison before the open, E1", "look at it", "08:40 log in"],
        ["08:30", "Targets of the morning", "now", "started at 08:43"],
        ["09:16", "Watch, E1", "later", ""],
    ]
    assert [row[1] for row in look(clock(8, 44))] == shown
    assert look(clock(16))[5] == ["09:16", "Watch, E1", "look at it", "it never started"]
    here = Terminal(own, kite, clock(8, 44)).client.get("/api/v1/books/E1/HLTH").json()
    assert here["jobs"][4] == {
        "time": "08:30:00", "name": "Targets of the morning", "state": "now",
        "result": "started at 08:43",
    }  # fmt: skip
    page = Terminal(own, kite, clock(12, day=dt.date(2026, 6, 6))).open("/E1/HLTH")
    assert "The exchange is closed today, so no job starts." in page.text
    assert page.rows[0] == ["What", "State", "Last", "What runs it"]


def test_what_the_machine_needs(own: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kite, folder, raw = begin(own), tmp_path / "lake" / "not" / "there", Path("/raw")
    free = {tmp_path: 32.0}

    def usage(path: Path) -> Any:  # in the other folders is less, but on a smaller disk
        total, room = (400, free[path]) if path in free else (40, 28)
        return SimpleNamespace(total=total * 1e9, free=room * 1e9)

    monkeypatch.setattr(shutil, "disk_usage", usage)

    def look(name: str, now: dt.datetime = OPEN) -> list[str]:
        folders = {"lake_root": folder, "raw_root": raw, "anchor_root": raw}
        return Terminal(own, kite, now, **folders).open("/E1/HLTH").row(name)[1:3]

    assert look("Room on the disk") == ["good", f"28.0 GB (70%) free for {raw}"]
    free[tmp_path] = 29.9
    assert look("Room on the disk") == ["look at it", f"29.9 GB (7%) free for {folder}"]
    # a month before the end of the calendar
    assert look("Calendar", clock(8, day=dt.date(2027, 11, 30))) == ["good", "to Fri 31 Dec 2027"]
    assert look("Calendar", clock(8, day=dt.date(2027, 12, 1)))[0] == "look at it"
    # the program that starts everything
    assert look("Schedule") == ["look at it", "never"]
    with psycopg.connect(own) as conn:
        schedule.alive(conn, clock(10))
        schedule.alive(conn, clock(11))
    assert look("Schedule", clock(11, 4, 59)) == ["good", "Tue 2 Jun 11:00"]
    assert look("Schedule", clock(11, 5)) == ["look at it", "Tue 2 Jun 11:00"]


def test_the_copy_of_the_night(own: str) -> None:
    """It begins at 02:00 and may take half an hour."""
    kite = begin(own)

    def look(*time: int) -> list[str]:
        return Terminal(own, kite, clock(*time)).open("/E1/HLTH").row("Copy of the night")[1:3]

    assert look(9) == ["look at it", "never"]
    copied(own, clock(2, day=MONDAY))
    assert look(2, 29) == ["good", "Mon 1 Jun 02:00, 68 MB"]
    assert look(2, 30) == ["look at it", "Mon 1 Jun 02:00"]
    began(own, clock(2))
    assert look(2, 30) == ["", "Tue 2 Jun 02:00, not complete yet"]
    copied(own, clock(2, 1), "no space left")
    assert look(2, 2) == ["look at it", "Tue 2 Jun 02:01: no space left"]
    copied(own, clock(3), same_disk=True)
    assert look(9) == ["", "Tue 2 Jun 03:00, 68 MB, on the disk of the database"]


def test_a_book_without_shares_needs_no_new_value(own: str) -> None:
    kite, words = Market(), ("money", "E1", "10000000", "start")
    assert alarms(own, clock(9), kite, *words)[0] == 0

    def value(now: dt.datetime) -> list[str]:
        return Terminal(own, kite, now).open("/E1/HLTH").row("Value of the day")[1:3]

    assert value(clock(20)) == ["good", "never"]
    assert trader(own, clock(10), kite, "adjust", "E1", "INFY", "1", "1500", "balance") == 0
    assert value(clock(20)) == ["look at it", "never"]


def test_the_heads_of_the_logs(own: str, tmp_path: Path) -> None:
    """Every night at 23:30. A log that had no row that night has no head."""
    kite = begin(own)  # the money came in March, the shares today
    assert alarms(own, clock(8), kite, "money", "E1", "1", "a little more")[0] == 0
    money, fills = tmp_path / "live.money", tmp_path / "live.fills"

    def look(now: dt.datetime) -> tuple[str, str]:
        page = Terminal(own, Market(), now, anchor_root=tmp_path).open("/E1/HLTH")
        state, last = page.row("Heads of the logs stored")[1:3]
        return state, last

    def store(folder: Path, day: dt.date) -> Path:
        folder.mkdir(exist_ok=True)
        head = folder / f"{day}-7-{'a' * 12}.json"
        head.write_text("{}")
        return head

    assert look(clock(8, 30, day=dt.date(2026, 3, 2))) == ("", "never")
    assert look(clock(8, 30)) == ("look at it", "never")
    store(money, MONDAY)
    assert look(clock(23, 49)) == ("good", "Mon 1 Jun")
    assert look(clock(23, 50)) == ("look at it", "never")
    store(fills, SESSION)
    assert look(clock(23, 50)) == ("look at it", "Mon 1 Jun")
    store(money, SESSION)
    assert look(clock(23, 50)) == ("good", "Tue 2 Jun")


def test_a_log_that_was_changed(own: str) -> None:
    kite = begin(own)
    desk = Terminal(own, kite, clock(15))
    page = desk.send(desk.open("/E1/HLTH").form("/logs"))
    assert {tuple(page.row(log)[1:]) for log in LOGS} == {
        ("0", "as written"), ("1", "as written"), ("4", "as written"),
    }  # fmt: skip
    with psycopg.connect(own) as conn:
        conn.execute("ALTER TABLE live.money DISABLE TRIGGER USER")
        conn.execute("UPDATE live.money SET amount = 2 * amount")
    page = desk.send(desk.open("/E1/HLTH").form("/logs"))
    assert page.row("live.money")[2].startswith("changed row 1 ")
    assert page.row("live.fills")[2] == "as written"


# ------------------------------------------------------------------------------ the rest


def test_a_new_book(own: str) -> None:
    desk = Terminal(own, Market(), clock(8, 5))
    page = desk.open("/go?q=tkt")
    form = page.form("/new")
    for name, value, said in (
        ("E-1", "10,00,00,000", "The name of a book has letters and digits only."),
        ("", "10,00,00,000", "The name of the book is missing."),
        ("E1", "ten", "The amount has to be a number above zero, not 'ten'."),
    ):
        page = desk.send(form, 422, book=name, amount=value)
        assert page.said == [said]
        assert page.form("/new").fields["amount"] == value
    [said] = desk.send(form, 422, amount="1", note="a\0b").said
    assert said.startswith("The database refused it: ")
    assert sum(written(own).values()) == 0
    page = desk.send(form, book="e1", amount="10,00,00,000")
    assert "Nothing is held." in page.text
    row = desk.open("/E1/PNL").row("paid in")
    assert row == ["Tue 2 Jun 08:05", "+10,00,00,000", "paid in", "start: cash and shares"]
    assert desk.send(form, 422, book="E1", amount="10").said == ["There is a book E1 already."]
    assert sum(written(own).values()) == 1
    desk.send(desk.open("/new").form("/new"), book="E2", amount="50,00,000")
    assert desk.open("/").links["E2"] == "/E2/TODAY"


def test_the_command_line(shared: str, day: Market, others: Mapping[str, Market]) -> None:
    desk = Terminal(shared, day, OPEN)
    for typed, address in (
        ("", "/DAY/TODAY"),
        ("pos", "/DAY/POS"),
        ("halt", "/HALT/TODAY"),
        ("HALT tkt 1jun", "/HALT/TKT?session=2026-06-01"),
        ("sig m&m", "/DAY/SIG?symbol=M%26M"),
    ):
        answer = desk.client.get("/go", params={"q": typed, "book": "DAY"}, follow_redirects=False)
        assert (answer.status_code, answer.headers["location"]) == (303, address)
    assert desk.open("/go?q=pos&book=GONE").title.startswith("Positions - ")
    page = desk.open("/go?q=buy+infy&book=DAY", status=404)
    assert page.said == ["There is no page BUY."]
    assert page.title == "Help - DAY"
    assert desk.open("/DAY/tkt", status=404).said == ["There is no page tkt."]
    assert desk.open("/WHO/TKT", status=404).said == ["There is no book WHO."]


def test_a_page_cannot_write(shared: str, day: Market, monkeypatch: pytest.MonkeyPatch) -> None:
    def view(at: Any, _: Any) -> dict[str, Any]:
        at.conn.execute(
            "INSERT INTO live.money (book, kind, amount, note) VALUES ('DAY', 'income', 1, 'x')"
        )
        return {}

    monkeypatch.setitem(VIEWS, "HELP", view)
    desk, before = Terminal(shared, day, OPEN), written(shared)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        desk.client.get("/DAY/HELP")
    assert written(shared) == before


def test_every_form_is_on_its_page(shared: str, day: Market, others: Mapping[str, Market]) -> None:
    """And each one that is on a page exists."""
    diff = begun(shared, "FORMS", code=1, **{TCS: 1 / 30, "M&M": -55 / 3000})
    diff.trade("WIPRO", Side.BUY, 10, clock(10), "250")
    desk = Terminal(shared, diff, OPEN)
    desk.send(desk.open("/FORMS/RECON").form("/compare"))
    found = {
        tuple(form.action.split("/")[2:])
        for code in PAGES
        for form in desk.open(f"/FORMS/{code}").forms
    }
    assert found == FORMS.keys()
