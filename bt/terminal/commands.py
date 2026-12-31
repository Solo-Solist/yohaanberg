"""The pages, and the command line that opens them: ``[BOOK] FUNCTION [DAY or SYMBOL]``
(spec 11 s7.2)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from bt.terminal.text import InputError


@dataclass(frozen=True)
class Page:
    code: str
    name: str
    text: str
    takes: Literal["", "session", "symbol"] = ""
    words: tuple[str, ...] = ()  # also understood
    paper: bool = False  # a paper book has it too


PAGES = {
    page.code: page
    for page in (
        Page("TODAY", "Today", "What there is to do now, and how the day goes"),
        Page(
            "TKT",
            "Tickets",
            "The tickets of a day: place them, write down what was filled",
            "session",
            ("TICKETS", "BLOT", "ORD"),
        ),
        Page(
            "EXEC",
            "Trades",
            "The trades of a day: read them from Kite or a file, take one back",
            "session",
            ("TRADES", "FILLS"),
        ),
        Page("POS", "Positions", "What is held, its value and what it made today", paper=True),
        Page(
            "PNL",
            "Profit",
            "Value, profit and drawdown by day, deposits and dividends",
            paper=True,
        ),
        Page("RISK", "Risk", "Each level K0 to K5, stops and how to go on", "", ("KILL", "ALRT")),
        Page("RECON", "Broker", "The book compared with the account at the broker"),
        Page(
            "SIG",
            "Signals",
            "The last signals, or those of one name and what they are made of",
            "symbol",
            ("SIGNALS",),
            paper=True,
        ),
        Page(
            "TGT",
            "Targets",
            "What the evening run wants for a day, against what is held",
            "session",
            ("TARGETS", "PLAN"),
            paper=True,
        ),
        Page("HLTH", "Health", "What ran, and when", "", ("HEALTH", "JOBS"), paper=True),
        Page("HELP", "Help", "Pages, commands and keys", paper=True),
    )
}
_BY_WORD = {word: page for page in PAGES.values() for word in (page.code, *page.words)}


def _day(word: str, today: dt.date) -> dt.date:
    """2026-06-02, 2JUN26 or 2JUN: the last one there was, or one of the next two weeks."""
    years = (today.year, today.year - 1)
    forms = [(word, "%Y-%m-%d"), (word, "%d%b%y"), *((f"{word}{year}", "%d%b%Y") for year in years)]
    for text, form in forms:
        try:
            found = dt.datetime.strptime(text, form).date()  # noqa: DTZ007
        except ValueError:
            continue
        if text == word or found <= today + dt.timedelta(days=14):
            return found
    raise InputError(f"{word} is not a day: write 2026-06-02 or 2JUN")


def parse(
    text: str, books: Iterable[str], book: str, today: dt.date
) -> tuple[str, Page, dict[str, str]]:
    """Book, page and its query. ``book``: the one on the screen."""
    typed = text.upper().split()
    named = {name.upper(): name for name in books}
    if typed and typed[0] in named:
        book = named[typed.pop(0)]
    if not typed:
        return book, PAGES["TODAY"], {}
    first, *rest = typed
    page = _BY_WORD.get(first)
    if page is None:
        raise InputError(f"there is no page {first}")
    if len(rest) > bool(page.takes):
        after = {"": "nothing", "session": "one day", "symbol": "one symbol"}[page.takes]
        raise InputError(f"{page.code} takes {after} after it")
    if not rest:
        return book, page, {}
    value = str(_day(rest[0], today)) if page.takes == "session" else rest[0]
    return book, page, {page.takes: value}
