"""P4-06: the sheet on paper and the baskets for Kite."""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal as D
from html.parser import HTMLParser

import pytest

from bt.common.rules.models import Side
from bt.live.ticket_export import kite_baskets, render_html
from bt.live.tickets import LeftOut, Sheet, Ticket, TicketError
from tests.unit.live.ticket_fixtures import EVENING, SESSION, future, share

SALE = Ticket(
    rank=1,
    instrument=replace(share("M&M", "3000.00"), token=2031),
    side=Side.SELL,
    quantity=30001,
    orders=(15001, 15000),
    limit=D("2985.00"),
    low=D("2910.00"),
    high=D("3090.00"),
    urgency="risk",
    opens=False,
    before=0.042,
    after=0.033,
    cost_inr=90003.0,
    reason="single_name_long 0.042 over 0.03; top10_gross 0.262 over 0.25; gross 2.1 over 2",
)
SHORT = Ticket(
    rank=2,
    instrument=replace(future("INFY26JUNFUT", "1500.00", 400), token=52174),
    side=Side.SELL,
    quantity=40400,
    orders=(13600, 13600, 13200),
    limit=D("1500.05"),
    low=D("1470.00"),
    high=D("1530.00"),
    urgency="normal",
    opens=True,
    before=-0.001,
    after=-0.00706,
    cost_inr=12120.0,
    reason="signal -21.5 bp a day",
)
SHEET = Sheet(
    SESSION, EVENING, (SALE, SHORT), (LeftOut("L&T<b>", Side.BUY, 1200, "reduce_only"),), 0.934
)


class Cells(HTMLParser):
    """Texts of the page: of the table cells by row, and of everything else."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.text: list[str] = []
        self.cell = False
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag == "tr":
            self.rows.append([])
        if tag in ("td", "th"):
            self.rows[-1].append("")
            self.cell = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self.cell = False

    def handle_data(self, data: str) -> None:
        if self.cell:
            self.rows[-1][-1] += data
        else:
            self.text.append(data)


def test_the_printed_sheet() -> None:
    page = Cells(render_html("E1", 2, SHEET))
    assert page.text.count("E1: tickets for Tue 02 Jun 2026, sheet 2") == 2  # title and heading
    summary = next(text for text in page.text if text.startswith("Made"))
    assert summary == (
        "Made 01 Jun 20:00 IST. 2 tickets: buy Rs 0.00 crore, sell Rs 15.06 crore, "
        "expected cost Rs 1,02,123. They take the book 93% of the way to the plan."
    )
    head, sale, short, left_head, left = page.rows
    assert head[:2] + head[-3:] == ["#", "from", "filled", "price", "time"]
    assert sale == [
        "1", "09:20", "SELL", "M&M", "30,001", "", "1 x 15,001 + 1 x 15,000",
        "2,985.00", "2,910.00", "3,090.00", "9.00", "4.20 to 3.30", "10",
        "single name long 0.042 over 0.03 and 2 more", "", "", "",
    ]  # fmt: skip
    assert short == [
        "2", "14:30", "SELL", "INFY26JUNFUT", "40,400", "101", "2 x 13,600 + 1 x 13,200",
        "1,500.05", "1,470.00", "1,530.00", "6.06", "-0.10 to -0.71", "2",
        "signal -21.5 bp a day", "", "", "",
    ]  # fmt: skip
    assert left_head == ["side", "symbol", "quantity", "why"]
    assert left == ["BUY", "L&T<b>", "1,200", "reduce only"]


def test_a_sheet_without_tickets() -> None:
    single = replace(SHORT, orders=(40400,))
    page = Cells(render_html("E1", 1, replace(SHEET, tickets=(single,), left_out=())))
    assert page.rows[1][6] == ""  # one order: nothing to split
    assert len(page.rows) == 2
    empty = Cells(render_html("E1", 1, Sheet(SESSION, EVENING, (), (), 1.0)))
    assert len(empty.rows) == 1
    assert any("0 tickets" in text for text in empty.text)


# The fields of the example in https://forum.kite.trade/t/create-json-payload-for-basket/13680
INSTRUMENT = [
    "tradingsymbol", "scripCode", "type", "symbol", "segment", "exchange", "tickSize",
    "lotSize", "company", "tradable", "precision", "fullName", "niceName", "niceNameHTML",
    "stockWidget", "exchangeToken", "instrumentToken", "isin", "related", "underlying",
    "auctionNumber", "isEquity", "isWeekly", "isFound",
]  # fmt: skip
PARAMS = [
    "transactionType", "product", "orderType", "validity", "validityTTL", "quantity", "price",
    "triggerPrice", "disclosedQuantity", "variety", "gtt", "tags",
]  # fmt: skip


def test_a_basket_for_kite() -> None:
    (text,) = kite_baskets(SHEET)
    basket = json.loads(text)
    assert [order["id"] for order in basket] == [1, 2, 3, 4, 5]
    for order in basket:
        assert list(order) == ["id", "instrument", "weight", "params"]
        assert list(order["instrument"]) == INSTRUMENT
        assert list(order["params"]) == PARAMS
        assert order["params"]["orderType"] == "LIMIT"
        assert order["params"]["triggerPrice"] == 0
    assert [
        (
            *(order["instrument"][key] for key in ("tradingsymbol", "exchange", "segment", "type")),
            *(order["params"][key] for key in ("transactionType", "product", "quantity", "price")),
        )
        for order in basket
    ] == [
        ("M&M", "NSE", "NSE", "EQ", "SELL", "CNC", 15001, 2985.0),
        ("M&M", "NSE", "NSE", "EQ", "SELL", "CNC", 15000, 2985.0),
        *[("INFY26JUNFUT", "NFO", "NFO-FUT", "FUT", "SELL", "NRML", 13600, 1500.05)] * 2,
        ("INFY26JUNFUT", "NFO", "NFO-FUT", "FUT", "SELL", "NRML", 13200, 1500.05),
    ]
    future_ = basket[-1]["instrument"]
    assert (future_["lotSize"], future_["tickSize"], future_["isEquity"]) == (400, 0.05, False)
    assert future_["instrumentToken"] == 52174 * 256 + 2


def test_the_token_of_a_share_is_that_of_the_example() -> None:
    infosys = replace(SALE, instrument=replace(share("INFY", "1500.00"), token=1594))
    (text,) = kite_baskets(replace(SHEET, tickets=(infosys,)))
    instrument = json.loads(text)[0]["instrument"]
    assert (instrument["exchangeToken"], instrument["instrumentToken"]) == (1594, 408065)
    unknown = replace(SALE, instrument=share("INFY"))
    with pytest.raises(TicketError, match="INFY has no exchange token"):
        kite_baskets(replace(SHEET, tickets=(unknown,)))


def test_at_most_twenty_orders_in_a_basket() -> None:
    many = tuple(replace(SALE, rank=k, orders=(k, 100 + k, 200 + k)) for k in range(1, 15))
    baskets = [json.loads(text) for text in kite_baskets(replace(SHEET, tickets=many))]
    assert [len(basket) for basket in baskets] == [20, 20, 2]
    sent = [order["params"]["quantity"] for basket in baskets for order in basket]
    assert sent == [quantity for ticket in many for quantity in ticket.orders]
    assert kite_baskets(replace(SHEET, tickets=())) == []
