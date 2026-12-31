"""The pages of the terminal (P4-12) in the states that a day goes through; the flow and the
forms are in ``test_terminal``."""

from __future__ import annotations

import datetime as dt
import json
import threading
from dataclasses import replace
from decimal import Decimal as D
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import UUID

import psycopg
import pytest

from bt.common.rules.models import Side
from bt.live import plans
from bt.live.signal_log import Signal, append_signals
from tests.integration.test_alarms import MONDAY, SBIN, TCS, TOMORROW, Market, alarms, begin
from tests.integration.test_executions import SELL, at, clock
from tests.integration.test_plans import MADE, REPORT, write
from tests.integration.test_reconcile import trades
from tests.integration.test_terminal import TWO, Terminal, issue, shared
from tests.unit.live.test_ticket_export import SALE
from tests.unit.live.ticket_fixtures import SESSION, share

pytestmark = pytest.mark.integration
__all__ = ["shared"]
WIPRO = replace(
    SALE,
    rank=3,
    instrument=replace(share("WIPRO", "250.00"), token=3787),
    quantity=100,
    orders=(100,),
    limit=D("250.00"),
    low=D("242.50"),
    high=D("257.50"),
    urgency="normal",
)
THREE = replace(TWO, tickets=(*TWO.tickets, WIPRO))
SUNDAY, CLOSED = clock(11, day=dt.date(2026, 5, 31)), clock(16)


def test_the_clock_of_the_market(shared: str) -> None:
    alarms(shared, clock(8), Market(), "money", "TIME", "10000000", "start")
    for now, text in (
        (clock(9, 14, 59), "opens at 09:15"),
        (clock(9, 15), "open until 15:30"),
        (clock(8, day=dt.date(2026, 6, 6)), "closed, opens on Mon 8 Jun"),
    ):
        page = Terminal(shared, Market(), now).open("/TIME/HELP")
        assert f"IST, {text}" in page.text


def test_when_the_watch_is_late(shared: str) -> None:
    """Only when it has something to look at, and has had the time to."""
    kite = begin(shared, "WATCH")
    issue(shared, clock(8, 30), book="NAMES")  # tickets, and nothing else
    alarms(shared, clock(8), Market(), "money", "IDLE", "10000000", "start")
    for book, now, late in (
        ("WATCH", clock(9, 16, 29), False),
        ("WATCH", clock(9, 16, 30), True),
        ("NAMES", clock(9, 16, 30), True),
        ("IDLE", clock(9, 16, 30), False),
        ("WATCH", clock(15, 30), False),
    ):
        text = Terminal(shared, kite, now).open(f"/{book}/HELP").text
        assert ("No new prices" in text) == late, (book, now)


def test_tickets_of_other_days(shared: str) -> None:
    days = [dt.date(2026, 5, day) for day in (25, 26, 27, 29)] + [MONDAY]
    for day in days:
        now = clock(8, 30, day=day)
        issue(shared, now, replace(TWO, session=day, tickets=TWO.tickets[:1]), "DAYS")
        desk = Terminal(shared, Market(), now)
        desk.send(desk.open("/DAYS/TKT").form("/skip"), reason="too little trading")
    issue(shared, clock(8, 30, day=days[2]), replace(TWO, session=days[2]), "OTHER")
    page = Terminal(shared, Market(), clock(9)).open(f"/DAYS/TKT?session={days[2]}")
    assert {"Tue 26 May", "Fri 29 May"} <= page.links.keys()
    assert not {"Mon 25 May", "Mon 1 Jun"} & page.links.keys()
    page = Terminal(shared, Market(), clock(9)).open("/OTHER/TKT")
    assert page.said == ["There are no tickets, because: tickets of Wed 27 May without a result: 2"]
    assert {name for name in page.links if name.startswith("Wed")} == {"Wed 27 May"}
    # why there are no new tickets is no question of a day that has passed
    page = Terminal(shared, Market(), clock(9)).open(f"/OTHER/TKT?session={MONDAY}")
    assert page.said == []


def test_tickets_of_the_next_session(shared: str) -> None:
    evening = clock(20, day=dt.date(2026, 5, 29))
    issue(shared, evening, replace(TWO, session=MONDAY), "AHEAD")
    page = Terminal(shared, Market(), SUNDAY).open("/AHEAD/TKT")
    assert "Tickets Mon 1 Jun 2026" in page.text
    assert "given out 20:00 on Fri 29 May: 2 open." in page.text
    ready = Terminal(shared, Market(), SUNDAY).open("/AHEAD/TODAY")
    assert "There is no trading today. The market is closed, opens on Mon 1 Jun." in ready.text
    assert "The tickets for Mon 1 Jun are ready." in ready.text
    # once those of the day have their results, the next ones take their place
    desk = Terminal(shared, Market(), clock(16, day=MONDAY))
    assert "are ready" not in desk.open("/AHEAD/TODAY").text
    for _ in range(2):
        page = desk.open("/AHEAD/TKT")
        desk.send(page.form("/skip", ticket=page.chosen or ""), reason="too late")
    issue(shared, clock(20, day=MONDAY), replace(TWO, session=SESSION), "AHEAD")
    desk = Terminal(shared, Market(), clock(20, 1, day=MONDAY))
    page = desk.open("/AHEAD/TKT")
    assert "Tickets Mon 1 Jun Tue 2 Jun 2026" in page.text  # with the way back
    assert "TKT Tickets 2 open" in page.text
    page = desk.open("/AHEAD/TODAY")
    assert "The tickets for Tue 2 Jun are ready." in page.text
    assert [row[3:] for row in page.rows].count(["1 of 1 have a result"]) == 2  # those of today


def test_a_ticket_that_is_filled_in_parts(shared: str) -> None:
    kite = begin(shared, "PARTS")
    kite.price["WIPRO"] = (250, 250)
    issue(shared, clock(8, 30), THREE, "PARTS")
    assert alarms(shared, clock(14, 40), kite, "watch", "PARTS")[0] == 0
    desk = Terminal(shared, kite, clock(14, 40))
    one, two, three = (f"PARTS-20260602-1-0{i}" for i in (1, 2, 3))
    page = desk.open(f"/PARTS/TKT?ticket={two}")
    assert page.chosen == two
    # the limits themselves are inside; after a ticket comes the next one that is open
    page = desk.send(page.form("/fill", ticket=two), price="1470")
    assert page.row("INFY26JUNFUT")[-1] == "done at 1,470.00"
    assert page.chosen == three
    assert desk.open(f"/PARTS/TKT?ticket={two}").chosen == one
    page = desk.send(page.form("/fill", ticket=one), quantity="100", price="3090")
    assert page.row("M&M")[4:6] == ["500", "2 x 200"]
    [said] = desk.send(page.form("/fill", ticket=one), 422, quantity="401", price="3000").said
    assert said.startswith("401 are more than the 400 left. ")
    # what the trader has left out is not in the basket
    desk.send(page.form("/skip", ticket=three), reason="results or news")
    basket = desk.client.get("/PARTS/TKT/basket/1").json()
    assert [(item["instrument"]["symbol"], item["params"]["quantity"]) for item in basket] == [
        ("M&M", 200), ("M&M", 200),
    ]  # fmt: skip
    # the next morning, on the page of that day
    desk = Terminal(shared, kite, clock(8, 10, day=TOMORROW))
    page = desk.open(f"/PARTS/TKT?session={SESSION}")
    page = desk.send(page.form("/fill", ticket=one), quantity="300", price="2990", time="15:10")
    assert "Tickets Tue 2 Jun 2026" in page.text
    page = desk.send(page.form("/skip", ticket=one), reason="too little trading")
    assert "Tickets Tue 2 Jun 2026" in page.text
    assert page.row("M&M")[-1] == "in part 400 at 3,015.00: too little trading"


def test_tickets_that_no_basket_can_hold(shared: str) -> None:
    [sale, short] = TWO.tickets
    nameless = replace(sale, instrument=replace(sale.instrument, token=None))
    issue(shared, clock(8, 30), replace(TWO, tickets=(nameless, short)), "TOKEN")
    page = Terminal(shared, Market(), clock(9)).open("/TOKEN/TKT")
    assert "There is no basket for Kite: M&M has no exchange token." in page.text
    assert "Basket for Kite" not in page.links


def test_shares_and_money_that_go_both_ways(shared: str) -> None:
    desk = Terminal(shared, Market(), clock(8, 5))
    alarms(shared, clock(8), Market(), "money", "BOTH", "10000000", "start")
    for symbol, quantity, price, left in (
        ("infy", "100", "1,500.50", "100"),
        ("INFY", "-30", "0", "70"),
        ("INFY", "\N{MINUS SIGN}20", "", "50"),
    ):
        typed = {"symbol": symbol, "quantity": quantity, "price": price, "note": "a split"}
        page = desk.send(desk.open("/BOTH/POS").form("/adjust"), **typed)
        assert page.said == ["INFY is entered."]
        assert page.row("INFY")[1:4] == [left, "-", "-"]
    assert "1 without a price." in page.text
    assert [row[1:5] for row in desk.open("/BOTH/EXEC").rows[1:]] == [
        ["SELL", "INFY", "20", "0.00"],
        ["SELL", "INFY", "30", "0.00"],
        ["BUY", "INFY", "100", "1,500.50"],
    ]
    for kind, amount in (("out", "5,000"), ("income", "1,200")):
        page = desk.send(desk.open("/BOTH/PNL").form("/money"), kind=kind, amount=amount, note=kind)
    assert page.said == ["It is on record."]
    assert page.row("out")[1:] == ["-5,000", "taken out", "out"]
    assert page.row("income")[1:] == ["+1,200", "dividend or interest", "income"]


def test_a_trade_of_another_book(shared: str) -> None:
    """The number of a trade is not enough to take it back."""
    for book in ("MINE", "THEIRS"):
        words = ("adjust", book, "INFY", "1000", "1500", "balance")
        assert trades(shared, clock(8), Market(), *words) == 0
    desk = Terminal(shared, Market(), clock(8, 5))  # books that have shares only
    form = desk.open("/MINE/EXEC").form("/back")
    form.action = form.action.replace("MINE", "THEIRS")
    [said] = desk.send(form, 422, note="wrong").said
    assert said == "This trade is taken back already."
    assert "Bought ₹0.15 crore, sold ₹0.00 crore." in desk.open("/MINE/EXEC").text
    page = desk.send(desk.open("/MINE/EXEC").form("/back"), note="wrong")
    assert "Bought ₹0.00 crore, sold ₹0.00 crore." in page.text


def test_gains_and_losses_of_the_day(shared: str) -> None:
    kite = begin(shared, "MIX")
    before = Terminal(shared, kite, clock(9, 16)).open("/MIX/TODAY")
    assert before.charts == []
    kite.price.pop("INDIA VIX")
    assert alarms(shared, clock(10), kite, "watch", "MIX")[0] == 1  # no price of the VIX
    assert Terminal(shared, kite, clock(10)).open("/MIX/TODAY").charts == []  # a line needs two
    kite.move(INFY=0.02, SBIN26JUNFUT=-0.005, TCS26JUNFUT=0.001, **{"M&M": -0.004})
    alarms(shared, clock(10, 1), kite, "watch", "MIX")
    desk = Terminal(shared, kite, clock(10, 1))
    page = desk.open("/MIX/TODAY")
    assert [row for row in page.rows if row and row[0] in ("M&M", TCS)] == [
        ["M&M", "-12,000", "INFY", "+1,20,000"],
        [TCS, "-3,150", SBIN, "+15,000"],
    ]
    assert len(page.charts) == 1
    page = desk.open("/MIX/RISK")
    lost = [row[2:5] for row in page.rows if row[1:2] == ["lost today"]]
    assert lost == [["1.20% gained", level, "0%"] for level in ("1.50%", "1.26%", "1.00%")]
    assert page.row("move of INDIA VIX since yesterday")[2:5] == ["no price", "40.00%", ""]


def test_the_day_after(shared: str) -> None:
    """The chart is that of one day, and the prices are those of the last close."""
    kite = begin(shared, "AFTER", day=MONDAY)
    for hour in (10, 11):
        assert alarms(shared, clock(hour, day=MONDAY), kite, "watch", "AFTER")[0] == 0
    kite.move(INFY=0.01)
    assert alarms(shared, clock(16, 20, day=MONDAY), kite, "close", "AFTER")[0] == 0
    page = Terminal(shared, kite, clock(8, 30)).open("/AFTER/POS")
    assert page.row("INFY") == ["INFY", "4,000", "1,515.00", "60,60,000", "60.24%", "-"]
    assert Terminal(shared, kite, clock(8, 30)).open("/AFTER/PNL").charts == []  # one close
    for minute in (0, 1):
        assert alarms(shared, clock(10, minute), kite, "watch", "AFTER")[0] == 0
    [chart] = Terminal(shared, kite, clock(10, 1)).open("/AFTER/TODAY").charts
    assert ("10:00" in chart, "11:00" in chart) == (True, False)


def test_after_the_last_minute(shared: str) -> None:
    """The start prices of the tickets follow the market only while it is open."""
    kite = begin(shared, "SHUT")
    issue(shared, clock(8, 30), book="SHUT")
    kite.move(**{"M&M": 0.01})
    assert alarms(shared, clock(15, 29), kite, "watch", "SHUT")[0] in (0, 1)
    for now, start in ((clock(15, 29, 59), "3,014.85"), (clock(15, 30, 10), "2,985.00")):
        assert Terminal(shared, kite, now).open("/SHUT/TKT").row("M&M")[6] == start


def test_what_is_not_written_down_yet(shared: str) -> None:
    """The watch saw a name that the book does not have, and one that was sold."""
    kite = begin(shared, "UNWRITTEN")
    kite.price["WIPRO"] = (250, 240)
    kite.trade("WIPRO", Side.BUY, 100, clock(9, 30), "245")
    kite.trade("M&M", SELL, 1000, clock(9, 31), "3010")
    alarms(shared, clock(10), kite, "watch", "UNWRITTEN")
    page = Terminal(shared, kite, clock(10)).open("/UNWRITTEN/POS")
    assert page.row("WIPRO")[1:3] == ["100", "250.00"]
    assert page.row("WIPRO")[5:] == ["+471", "0"]  # after the costs
    assert page.row("M&M")[1:2] == ["0"]
    assert page.row("M&M")[3:] == ["0", "0.00%", "+6,862", "1,000"]
    assert [row[0] for row in page.rows[-2:]] == ["WIPRO", "M&M"]


# ------------------------------------------------------------------------- what to do today


def test_a_comparison_that_was_right_the_second_time(shared: str) -> None:
    kite = begin(shared, "TWICE")
    kite.carried["INFY"] += 5
    for minute, state, result in (
        (20, "problem", "differences: 1"),
        (40, "done", "no difference at 08:40"),
    ):
        desk = Terminal(shared, kite, clock(8, minute))
        page = desk.send(desk.open("/TWICE/RECON").form("/compare"))
        assert [form for form in page.forms if form.action.endswith("adopt")] == []
        row = desk.open("/TWICE/TODAY").row("Compare with the broker")
        assert row[2:] == [state, result]
        kite.carried["INFY"] -= 5


def test_a_day_without_tickets(shared: str) -> None:
    kite = begin(shared, "NONE", day=MONDAY)
    issue(shared, clock(8, 30, day=MONDAY), replace(TWO, session=MONDAY), "NONE")

    def tickets(now: dt.datetime) -> list[str]:
        return Terminal(shared, kite, now).open("/NONE/TODAY").row("Tickets")[2:]

    late = "2 tickets of Mon 1 Jun have no result."
    assert late not in Terminal(shared, kite, clock(15, day=MONDAY)).open("/NONE/TODAY").text
    assert late in Terminal(shared, kite, clock(8, 10)).open("/NONE/TODAY").text
    assert tickets(clock(8, 10)) == ["later", "there are none for today"]
    desk = Terminal(shared, kite, clock(8, 20))
    desk.send(desk.open("/NONE/RECON").form("/compare"))
    waits = "tickets of Mon 01 Jun without a result: 2"
    assert tickets(clock(8, 21)) == ["problem", waits]
    assert tickets(clock(15, 30)) == ["done", "there are none for today"]
    page = desk.open(f"/NONE/TKT?session={MONDAY}")
    for _ in range(2):
        page = desk.send(page.form("/skip", ticket=page.chosen or ""), reason="too late")
    assert tickets(clock(9, 14)) == ["later", "there are none for today"]
    assert tickets(clock(9, 15)) == ["done", "there are none for today"]


def test_a_sheet_without_tickets(shared: str) -> None:
    kite = Market()
    alarms(shared, clock(8, day=MONDAY), kite, "money", "CALM", "10000000", "start")
    issue(shared, clock(20, day=MONDAY), replace(TWO, tickets=()), "CALM")
    page = Terminal(shared, kite, clock(20, 1, day=MONDAY)).open("/CALM/TODAY")
    assert "Nothing has to be traded on Tue 2 Jun. Targets" in page.text
    desk = Terminal(shared, kite, clock(8, 5))
    page = desk.open("/CALM/TKT")
    text = "Sheet 1, given out 20:00 on Mon 1 Jun: no tickets, nothing has to be traded. Targets"
    assert text in page.text
    assert page.links["Targets"] == f"/CALM/TGT?session={SESSION}"
    assert page.rows == []
    assert "Sheet to print" not in page.links
    row = desk.open("/CALM/TODAY").row("Tickets")
    assert row[2:] == ["done", "nothing has to be traded today"]
    issue(shared, clock(8, 30), book="CALM")
    page = Terminal(shared, kite, clock(8, 31)).open("/CALM/TKT")
    assert "Sheet 2 of 2, given out 08:30: 2 open." in page.text
    assert "Sheet to print" in page.links


def test_the_tickets_that_a_stop_ended(shared: str) -> None:
    kite = begin(shared, "ENDED")
    issue(shared, clock(8, 30), THREE, "ENDED")
    desk = Terminal(shared, kite, clock(14, 40))
    one, two, three = (f"ENDED-20260602-1-0{i}" for i in (1, 2, 3))
    page = desk.send(desk.open("/ENDED/TKT").form("/skip", ticket=three), reason="I do not agree")
    desk.send(page.form("/fill", ticket=one), quantity="200", price="2985")

    def ended() -> list[list[str]]:
        rows = desk.open("/ENDED/RISK").rows
        head = rows.index(["Side", "Symbol", "Left"]) if ["Side", "Symbol", "Left"] in rows else -1
        return (
            [row for row in rows[head + 1 :] if row[:1] in (["BUY"], ["SELL"])] if head + 1 else []
        )

    assert ended() == []
    desk.send(desk.open("/ENDED/RISK").form("/stop"), note="a test")
    assert ended() == [["SELL", "M&M", "300"], ["SELL", "INFY26JUNFUT", "800"]]
    page = desk.send(desk.open("/ENDED/RISK").form("/resume"), note="over")
    # the next stop for the same reason ends nothing of the first one
    later = desk = Terminal(shared, kite, clock(14, 50))
    later.send(later.open("/ENDED/RISK").form("/stop"), note="a test")
    assert ended() == []
    assert two in desk.client.get("/ENDED/TKT").text


# ------------------------------------------------------------------------------- targets


def planned(
    dsn: str, book: str, session: dt.date = SESSION, plan: plans.Made | str = MADE, **more: Any
) -> None:
    """By the run of the evening before."""
    with psycopg.connect(dsn) as conn:
        write(conn, session, plan, book, **more)


def test_targets_against_what_is_held(shared: str) -> None:
    kite = begin(shared, "AIMS")
    positions = (
        plans.Position("ZYDUS", 13, 0, 700, None, 0.05, 0.01, None, "no trade today"),
        plans.Position("M&M", 12, 1000, 500, 0.3, 0.15, 0.02, 0.00001),
        plans.Position("INFY", 11, 4000, 2000, 0.6, 0.3, 0.06, -0.012),
    )
    planned(shared, "AIMS", MONDAY)
    planned(shared, "AIMS", plan=replace(MADE, kind="build"))
    planned(shared, "AIMS", plan=replace(MADE, report=replace(REPORT, positions=positions)))
    issue(shared, clock(8, 30), book="AIMS")
    desk = Terminal(shared, kite, clock(9, 16))
    page = desk.open("/AIMS/TGT")
    assert page.row("M&M")[3:5] == ["no price", "-"]
    assert "It is 5.0% of its value away from the targets now" in page.text  # ZYDUS
    assert alarms(shared, clock(9, 16), kite, "watch", "AIMS")[0] == 0
    page = desk.open("/AIMS/TGT")
    assert page.said == []
    assert page.rows[:12] == [
        ["Symbol", "Shares", "Target", "Now", "Difference", "In the index",
         "Expected in 21 sessions", "Ticket"],
        ["INFY", "2,000", "30.00%", "60.00%", "-30.00%", "6.00%", "-1.20%", "SELL 800, open"],
        ["M&M", "500", "15.00%", "30.00%", "-15.00%", "2.00%", "0.00%", "SELL 500, open"],
        ["ZYDUS", "700", "5.00%", "0.00%", "+5.00%", "1.00%", "-", "waits: no trade today"],
        ["SBIN", "0", "0.00%", "-30.00%", "+30.00%", "-", "-", ""],
        ["TCS", "0", "0.00%", "-31.50%", "+31.50%", "-", "-", ""],
        ["Measure", "Value", "Alert above", "No ticket makes it worse above", ""],
        ["days to sell GONE", "without end", "3.0", "5.0", "over"],
        ["invested", "97.0%", "-", "100.0%", ""],
        ["Side", "Symbol", "Quantity", "Why"],
        ["BUY", "L&T<b>", "1,200", "reduce only"],
    ]  # fmt: skip
    for text in (
        "Targets Mon 1 Jun Tue 2 Jun 2026",
        "The plan of the week, made Mon 1 Jun 20:00 for a value of ₹1,00,00,000. With its trades "
        "filled 50% is in shares; the book is then expected to move 0.60% in the day, and to "
        "lose no more than 1.10% on 99 days of 100. It is 111.5% of its value away",
        "Not worked out, for want of history or data: H6.",
        "Data release-00000007:abc, program aaaaaaaaaaaa, version 1 of E2.",
    ):
        assert text in page.text
    assert "difference between the book and the index" not in page.text  # of no index
    html = desk.client.get("/AIMS/TGT").text
    assert '<span class="loss">\N{MINUS SIGN}1.20%</span>' in html
    assert '<span class="">0.00%</span>' in html  # neither a gain nor a loss
    desk.send(desk.open("/AIMS/TKT").form("/skip", ticket="AIMS-20260602-1-02"), reason="news")
    assert desk.open("/AIMS/TGT").row("INFY")[-1] == "SELL 800, not traded"
    # another day, with the tickets of that day
    page = desk.open(f"/AIMS/TGT?session={MONDAY}")
    assert "Targets Mon 1 Jun 2026 Tue 2 Jun" in page.text
    assert page.row("INFY")[-1] == ""


def test_a_book_at_its_targets(shared: str) -> None:
    kite = begin(shared, "THERE")
    assert alarms(shared, clock(9, 16), kite, "watch", "THERE")[0] == 0
    goals = {"INFY": 0.6004, "M&M": 0.3, "TCS": -0.315, "SBIN": -0.3}
    for off, text in ((0.0, "It is at its targets now."), (0.0002, "It is 0.1% of its value away")):
        positions = tuple(
            plans.Position(symbol, i, 1, 1, 0.1, goal + off, 0.0, None)
            for i, (symbol, goal) in enumerate(goals.items(), 1)
        )
        planned(shared, "THERE", plan=replace(MADE, report=replace(REPORT, positions=positions)))
        assert text in Terminal(shared, kite, clock(9, 16)).open("/THERE/TGT").text


def test_when_there_are_no_targets(shared: str) -> None:
    alarms(shared, clock(8, day=dt.date(2026, 5, 28)), Market(), "money", "LACK", "10000000", "x")

    def said(now: dt.datetime, day: str = "") -> list[str]:
        return Terminal(shared, Market(), now).open(f"/LACK/TGT{day}").said

    assert "There are no targets on record. The evening run makes them" in (
        Terminal(shared, Market(), clock(8)).open("/LACK/TGT").text
    )
    planned(shared, "LACK", dt.date(2026, 5, 29))
    planned(shared, "LACK", MONDAY)
    late = (
        "There are no targets for Tue 2 Jun yet. The evening run makes them after 19:00: "
        "python -m bt.jobs.signals. These are those for Mon 1 Jun."
    )
    assert said(SUNDAY) == []
    assert said(clock(20, 59, day=MONDAY)) == []
    assert said(clock(21, day=MONDAY)) == [late]
    assert said(clock(9)) == [late]
    assert said(clock(9), f"?session={MONDAY}") == []
    page = Terminal(shared, Market(), clock(9)).open(f"/LACK/TGT?session={SESSION}")
    assert "There are no targets on record for this day." in page.text
    planned(shared, "LACK", plan="the data is not in")
    assert said(clock(9)) == ["There are no targets for this day: the data is not in."]
    planned(shared, "LACK")
    assert said(clock(9)) == []
    planned(shared, "LACK", plan="the comparison is missing")
    page = Terminal(shared, Market(), clock(9)).open("/LACK/TGT")
    assert page.said == ["The last run for this day has no targets: the comparison is missing."]
    assert page.row("INFY")[1] == "120"  # those of the run before are in force
    # on a day without trading those of the next session are due
    friday = dt.date(2026, 6, 5)
    planned(shared, "LACK", friday)
    [text] = said(clock(10, day=dt.date(2026, 6, 6)))
    assert text.startswith("There are no targets for Mon 8 Jun yet.")
    assert said(clock(20, 59, day=friday)) == []


# ---------------------------------------------------------------------- signals and health


def signals(
    dsn: str, run: int, strategy: str, day: dt.date, *rows: tuple[str, str, float, dict[str, Any]]
) -> None:
    common = {
        "as_of": clock(19, 30, day=day), "strategy_id": strategy, "strategy_version": "1",
        "code_git_sha": "4f1c" * 10, "data_snapshot_id": "2026-06-01.1",
    }  # fmt: skip
    made = [
        Signal(**common, symbol=symbol, signal_name=name, value=value, payload=payload,  # type: ignore[arg-type]
               feature_refs=("MOM_12_1", "VOL_252") if "factors" in payload else ())
        for symbol, name, value, payload in rows
    ]  # fmt: skip
    with psycopg.connect(at(dsn, clock(19, 40, day=day))) as conn:
        append_signals(conn, UUID(int=run), made)


def test_signals_of_several_runs(shared: str) -> None:
    """The last run of each strategy, the highest expected return first."""
    begin(shared, "RUNS")
    friday = dt.date(2026, 5, 29)
    signals(shared, 11, "E1", friday, ("TCS", "alpha", 1.0, {}))
    signals(
        shared, 12, "E1", MONDAY,
        ("SBIN", "alpha", 1.0, {}), ("SBIN", "ensemble", 0.5, {}), ("ACC", "ensemble", 0.1, {}),
    )  # fmt: skip
    signals(
        shared, 13, "E2", friday,
        ("LOW", "score", -1.0, {"expected": {"5": 0.02, "21": -0.0123}, "top": 0.1, "bottom": 0.4}),
        ("HIGH", "score", 0.9, {"expected": {"21": 0.01, "63": 0.03, "5": 0.001}}),
        ("NONE", "score", 3.0, {"expected": {}}),
    )  # fmt: skip
    page = Terminal(shared, Market(), clock(8, 30)).open("/RUNS/SIG")
    assert page.rows == [
        ["Symbol", "alpha", "ensemble"],
        ["ACC", "-", "+0.10"],
        ["SBIN", "+1.00", "+0.50"],
        ["Symbol", "score", "Expected, 5 sessions", "Expected, 21 sessions",
         "Expected, 63 sessions", "Chance to be among the best", "Among the worst"],
        ["HIGH", "+0.90", "+0.10%", "+1.00%", "+3.00%", "-", "-"],
        ["LOW", "-1.00", "+2.00%", "-1.23%", "-", "10%", "40%"],
        ["NONE", "+3.00", "-", "-", "-", "-", "-"],
    ]  # fmt: skip
    assert page.text.count("Expected returns are those beyond the market.") == 1


def test_what_a_signal_is_made_of(shared: str) -> None:
    begin(shared, "MADE")
    weights = {5: {"MOM_12_1": 1.0}, 21: {"MOM_12_1": 0.3, "VOL_252": -0.7}}
    report = replace(REPORT, factors=weights)
    old, new = ({"expected": {"21": value}, "factors": [value, -2]} for value in (0.5, 0.013))
    signals(shared, 21, "E2", MONDAY, ("GONE", "score", 1.0, old))
    signals(shared, 22, "E2", SESSION, ("GONE", "score", 1.5, new), ("NEWCO", "score", 1.0, new))
    signals(shared, 23, "E5", SESSION, ("GONE", "news", 1.0, {}))
    desk = Terminal(shared, Market(), clock(20, 30))
    page = desk.open("/MADE/SIG?symbol=GONE")
    assert page.rows[1:] == [
        ["Tue 2 Jun 19:30", "E5", "news", "+1.00", "-"],
        ["Tue 2 Jun 19:30", "E2", "score", "+1.50", "+1.30%"],
        ["Mon 1 Jun 19:30", "E2", "score", "+1.00", "+50.00%"],
        ["Factor", "Value"],
        ["MOM_12_1", "+0.01"],
        ["VOL_252", "-2.00"],
    ]
    planned(shared, "OTHER", plan="the data is not in", of={"run_id": UUID(int=22)})
    planned(shared, "MADE", plan="the data is not in")
    page = desk.open("/MADE/SIG?symbol=GONE")
    assert "In the plan" not in page.text
    assert page.rows[4] == ["Factor", "Value"]
    planned(shared, "MADE", plan=replace(MADE, report=report), of={"run_id": UUID(int=22)})
    planned(shared, "OTHER", plan=MADE, of={"run_id": UUID(int=21)})
    page = desk.open("/MADE/SIG?symbol=GONE")
    assert page.rows[4:] == [
        ["Factor", "Value", "Weight, 5 sessions", "Weight, 21 sessions"],
        ["MOM_12_1", "+0.01", "+100%", "+30%"],
        ["VOL_252", "-2.00", "-", "-70%"],
    ]
    assert (
        "In the plan for Tue 2 Jun: 0 shares, 0.00% of the value and 0.00% of the index; it waits: "
        "no trade today. All targets" in page.text
    )
    page = desk.open("/MADE/SIG?symbol=NEWCO")  # not in the plan
    assert "In the plan" not in page.text
    assert page.rows[1][0] == "Tue 2 Jun 19:30"


def test_health_of_what_ran_long_ago(shared: str) -> None:
    kite = begin(shared, "OLD", day=MONDAY)
    alarms(shared, clock(8), Market(), "money", "EMPTY", "10000000", "start")
    assert alarms(shared, clock(15, 29, day=MONDAY), kite, "watch", "OLD")[0] == 0

    def state(name: str, book: str = "OLD", now: dt.datetime = CLOSED, **more: str) -> list[str]:
        return Terminal(shared, kite, now, **more).open(f"/{book}/HLTH").row(name)[1:3]

    assert state("Watch", now=clock(16, day=MONDAY)) == ["good", "Mon 1 Jun 15:29"]
    assert state("Watch") == ["look at it", "Mon 1 Jun 15:29"]  # nothing today
    assert state("Watch", "EMPTY") == ["", "never"]
    with psycopg.connect(shared) as conn:
        for run_at, severity, failed in (
            (clock(18, day=MONDAY), "WARN", 1),
            (clock(9), "BLOCK", 3),
            (clock(10), "BLOCK", 0),
            (clock(10), "WARN", 0),
            (clock(10), "WARN", 2),
        ):
            conn.execute(
                "INSERT INTO ops.dq_result (dataset, business_date, check_id, severity, "
                "n_checked, n_fail, run_at) VALUES ('eod', %s, %s, %s, 9, %s, %s)",
                [MONDAY, f"{severity} {failed}", severity, failed, run_at],
            )
            wanted = "look at it" if failed == 3 else "good"
            conn.commit()
            assert state("Checks of the data")[0] == wanted
    assert state("Checks of the data")[1] == "Tue 2 Jun 10:00: 3 checks, 0 block, 1 warn"
    bot = {"telegram_bot_token": "1:x", "telegram_chat_id": "7"}
    assert state("Telegram") == ["look at it", "no bot is set up"]
    assert state("Telegram", telegram_bot_token="1:x")[1] == "no bot is set up"
    assert state("Telegram", **bot) == [
        "look at it", "messages are only written to the log (BT_TELEGRAM_DRY_RUN)",
    ]  # fmt: skip
    assert state("Telegram", **bot, telegram_dry_run="false") == ["good", "messages go out"]


def test_health_of_the_monitoring(shared: str) -> None:
    def state(name: str = "Monitoring", **more: str) -> list[str]:
        return Terminal(shared, Market(), CLOSED, **more).open("/OLD/HLTH").row(name)[1:3]

    class Prometheus(BaseHTTPRequestHandler):
        answer = ""

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            right = self.path == "/api/v1/query?query=up"
            self.wfile.write(self.answer.encode() if right else b"{}")

        def log_message(self, *_: object) -> None:
            pass

    def up(**jobs: str) -> str:
        found = [{"metric": {"job": job}, "value": [1.5, value]} for job, value in jobs.items()]
        return json.dumps({"status": "success", "data": {"result": found}})

    assert state() == ["", "not set up here"]
    with ThreadingHTTPServer(("127.0.0.1", 0), Prometheus) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        for answer, good, text in (
            (up(notifier="1", api="1"), "good", "api, notifier answer"),
            (
                up(prometheus="1", notifier="0", api="0"),
                "look at it",
                "no answer from api, notifier",
            ),
            ("<html>", "look at it", "no answer from Prometheus (JSONDecodeError)"),
            ('{"status": "error"}', "look at it", "no answer from Prometheus (KeyError)"),
        ):
            Prometheus.answer = answer
            assert state(prometheus_url=url) == [good, text]
        server.shutdown()
    text = "no answer from Prometheus (ConnectError)"
    assert state(prometheus_url=url) == ["look at it", text]
    name = "When this machine is off"
    assert state(name) == ["", "nobody tells it"]
    assert state(name, alive_url="https://hc-ping.com/x") == ["", "a service outside tells it"]


def test_health_of_the_evening(shared: str) -> None:
    alarms(shared, clock(8), Market(), "money", "NIGHT", "10000000", "start")

    def state(name: str, now: dt.datetime = CLOSED) -> list[str]:
        return Terminal(shared, Market(), now).open("/NIGHT/HLTH").row(name)[1:3]

    assert state("Targets") == ["", "never"]
    assert state("Data of the day") == ["look at it", "never"]
    planned(shared, "NIGHT")
    text = "for Tue 2 Jun, Mon 1 Jun 20:01"
    assert state("Targets", clock(20, 59)) == ["good", text]
    assert state("Targets", clock(21)) == ["look at it", text]
    planned(shared, "NIGHT", plan="the data is not in")
    assert state("Targets") == ["look at it", "for Tue 2 Jun: none, Mon 1 Jun 20:01"]
    friday, saturday = dt.date(2026, 6, 5), dt.date(2026, 6, 6)
    with psycopg.connect(shared) as conn:
        for number, day in ((1, SESSION), (2, MONDAY), (3, friday)):
            conn.execute(
                "INSERT INTO ops.release (release_id, created_at, kind, code_sha, manifest_sha256) "
                "VALUES (%s, now(), 'daily', 'a', repeat('a', 64))",
                [number],
            )
            for dataset, last in (("eq_eod", day), ("index_eod", dt.date(2026, 6, 30))):
                conn.execute(
                    "INSERT INTO ops.release_file (release_id, dataset, path, sha256, row_count, "
                    "min_date, max_date) VALUES (%s, %s, 'x', repeat('b', 64), 5, %s, %s)",
                    [number, dataset, MONDAY, last],
                )
            conn.commit()
            if number == 2:
                text = "Mon 1 Jun, release 2"  # the last release counts, not the last day
                assert state("Data of the day", clock(20, 59)) == ["good", text]
                assert state("Data of the day", clock(21)) == ["look at it", text]
    text = "Fri 5 Jun, release 3"
    assert state("Data of the day", clock(22, day=saturday)) == ["good", text]
