"""A sheet of tickets on paper, and as baskets for Kite web (ticket P4-06)."""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Sequence
from itertools import batched

from bt.common.rules.models import Segment, Side
from bt.common.timeutil import to_ist
from bt.live.tickets import Sheet, Ticket, TicketError

BASKET_ORDERS = 20  # Kite takes no more orders in one basket

_STYLE = """
@page { size: A4 landscape; margin: 9mm }
body { font: 11px system-ui, sans-serif; color: #111; margin: 0 auto; max-width: 1140px }
h1 { font-size: 18px; margin: 0 0 2px } h2 { font-size: 14px; margin: 18px 0 4px }
p, ol { margin: 4px 0 8px } ol { padding-left: 18px }
table { border-collapse: collapse } tr { break-inside: avoid }
th { font-weight: 600; vertical-align: bottom; border-bottom: 1.5px solid #111 }
td { border-bottom: 1px solid #bbb; font-variant-numeric: tabular-nums; white-space: nowrap }
th, td { padding: 5px; text-align: right } .l { text-align: left }
.why { white-space: normal; min-width: 118px }
.tickets { width: 100% } .tickets td:nth-last-child(-n+3) { border-left: 1px solid #bbb }
.tickets th:nth-last-child(-n+3) { min-width: 50px; text-align: left }
"""

RISK_FROM, WINDOW = "09:20", "14:30"  # spec 11 s4.1, spec 07 s7.3
_RULES = (
    "Trade in this order. You can stop after any ticket. If you leave one out, get a new sheet "
    "before you go on.",
    "Limit orders only. Start at the start price and never go outside lowest to highest. If the "
    "market is outside, leave the ticket.",
    f"From {RISK_FROM}: a limit is exceeded, so the start price is one that fills at once. From "
    f"{WINDOW}: spread the orders until 15:20, then take what is left at the market's price.",
)


# --------------------------------------------------------------------------------- paper


def _parts(orders: Sequence[int]) -> str:
    """``3 x 500 + 1 x 499``; empty for a single order."""
    if len(orders) == 1:
        return ""
    sizes = sorted(set(orders), reverse=True)
    return " + ".join(f"{orders.count(size)} x {size:,}" for size in sizes)


def _table(kind: str, columns: Sequence[tuple[str, str]], rows: Iterable[Iterable[str]]) -> str:
    """``columns``: heading and class of each."""

    def cells(tag: str, values: Iterable[str]) -> str:
        return "".join(
            f'<{tag} class="{css}">{html.escape(value)}</{tag}>'
            for (_, css), value in zip(columns, values, strict=True)
        )

    head = cells("th", (name for name, _ in columns))
    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f'<table class="{kind}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _crore(inr: float) -> str:
    return f"{inr / 1e7:,.2f}"


_COLUMNS = (
    *(("#", ""), ("from", "l"), ("side", "l"), ("symbol", "l"), ("quantity", ""), ("lots", "")),
    *(("orders", "l"), ("start price", ""), ("lowest", ""), ("highest", ""), ("Rs crore", "")),
    *(("position, % of NAV", ""), ("cost, bp", ""), ("why", "l why")),
    *(("filled", ""), ("price", ""), ("time", "")),
)


def _row(ticket: Ticket) -> list[str]:
    instrument, value = ticket.instrument, ticket.value_inr
    why, *more = ticket.reason.replace("_", " ").split("; ")
    return [
        str(ticket.rank),
        RISK_FROM if ticket.urgency == "risk" else WINDOW,
        ticket.side.value,
        instrument.symbol,
        f"{ticket.quantity:,}",
        f"{ticket.quantity // instrument.lot:,}" if instrument.segment is Segment.FUT else "",
        _parts(ticket.orders),
        *(f"{price:,}" for price in (ticket.limit, ticket.low, ticket.high)),
        _crore(value),
        f"{100 * ticket.before:.2f} to {100 * ticket.after:.2f}",
        f"{1e4 * ticket.cost_inr / value:.0f}",
        why + (f" and {len(more)} more" if more else ""),
        *("", "", ""),
    ]


def render_html(book: str, number: int, sheet: Sheet) -> str:
    """The sheet to print, with room for what was done."""
    bought, sold = (
        sum(t.value_inr for t in sheet.tickets if t.side is side) for side in (Side.BUY, Side.SELL)
    )
    cost = sum(t.cost_inr for t in sheet.tickets)
    title = f"{book}: tickets for {sheet.session:%a %d %b %Y}, sheet {number}"
    parts = [
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Made {to_ist(sheet.made_at):%d %b %H:%M} IST. {len(sheet.tickets)} tickets: buy "
        f"Rs {_crore(bought)} crore, sell Rs {_crore(sold)} crore, expected cost Rs {cost:,.0f}. "
        f"They take the book {100 * sheet.done:.0f}% of the way to the plan.</p>"
        "<ol>" + "".join(f"<li>{rule}</li>" for rule in _RULES) + "</ol>",
        _table("tickets", _COLUMNS, map(_row, sheet.tickets)),
    ]
    if sheet.left_out:
        columns = (("side", "l"), ("symbol", "l"), ("quantity", ""), ("why", "l why"))
        rows = (
            (out.side.value, out.symbol, f"{out.quantity:,}", out.why.replace("_", " "))
            for out in sheet.left_out
        )
        parts += ["<h2>Left out</h2>", _table("", columns, rows)]
    return "".join([*parts, "</body></html>"])


# ---------------------------------------------------------------------------------- Kite


def _item(number: int, ticket: Ticket, quantity: int) -> dict[str, object]:
    instrument, future = ticket.instrument, ticket.instrument.segment is Segment.FUT
    if instrument.token is None:
        raise TicketError(f"{instrument.symbol} has no exchange token")
    symbol = instrument.symbol
    return {
        "id": number,
        "instrument": {
            "tradingsymbol": symbol,
            "scripCode": "",
            "type": "FUT" if future else "EQ",
            "symbol": symbol,
            "segment": "NFO-FUT" if future else "NSE",
            "exchange": "NFO" if future else "NSE",
            "tickSize": float(instrument.tick),
            "lotSize": instrument.lot,
            "company": symbol,
            "tradable": True,
            "precision": 2,
            "fullName": symbol,
            "niceName": symbol,
            "niceNameHTML": symbol,
            "stockWidget": not future,
            "exchangeToken": instrument.token,
            "instrumentToken": instrument.token * 256 + (2 if future else 1),
            "isin": "",
            "related": [],
            "underlying": None,
            "auctionNumber": None,
            "isEquity": not future,
            "isWeekly": False,
            "isFound": True,
        },
        "weight": 0,
        "params": {
            "transactionType": ticket.side.value,
            "product": "NRML" if future else "CNC",
            "orderType": "LIMIT",
            "validity": "DAY",
            "validityTTL": 1,
            "quantity": quantity,
            "price": float(ticket.limit),
            "triggerPrice": 0,
            "disclosedQuantity": 0,
            "variety": "regular",
            "gtt": None,
            "tags": [],
        },
    }


def kite_baskets(sheet: Sheet) -> list[str]:
    """The orders as JSON files for Kite web (Orders, Baskets, Import), in their order.

    UNVERIFIED: Zerodha does not document the file. This follows the only example there is
    (https://forum.kite.trade/t/create-json-payload-for-basket/13680); the fields of a future
    are those of Kite's list of instruments. Nothing is traded by an import: the trader sees
    the basket and places it."""
    orders = [(ticket, quantity) for ticket in sheet.tickets for quantity in ticket.orders]
    items = [_item(i, ticket, quantity) for i, (ticket, quantity) in enumerate(orders, start=1)]
    return [json.dumps(basket) for basket in batched(items, BASKET_ORDERS)]
