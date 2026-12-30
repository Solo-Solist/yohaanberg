"""P4-12: what the trader types, in forms and on the command line."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal as D

import pytest

from bt.terminal.commands import PAGES, parse
from bt.terminal.text import InputError, clock, day, number, time, whole, words

TODAY = dt.date(2026, 6, 2)


@pytest.mark.parametrize(
    ("text", "value"),
    [("5,000.20", "5000.20"), (" 1 73 460 ", "173460"), (".5", "0.5"), ("12.", "12")],
)
def test_numbers(text: str, value: str) -> None:
    assert number(text, "the price") == D(value)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "0",
        "0.00",
        "-1",
        "+1",
        "1e3",
        "nan",
        "inf",
        "Infinity",
        "1_000",
        "1.2.3",
        "12a",
        "\u0663",
    ],
)
def test_what_is_not_a_number_above_zero(text: str) -> None:
    with pytest.raises(InputError, match=r"^the price has to be a number above zero, not "):
        number(text, "the price")


def test_whole_numbers_and_words() -> None:
    assert whole("1,000.0", "the quantity") == 1000
    with pytest.raises(InputError, match=r"^the quantity has to be a whole number, not '1.5'$"):
        whole("1.5", "the quantity")
    assert words("  bonus \t 1:1 ", "the reason") == "bonus 1:1"
    with pytest.raises(InputError, match=r"^the reason is missing$"):
        words(" \n", "the reason")


def test_times() -> None:
    for text in ("14:52", "1452", " 14.52 "):
        assert clock(text) == dt.time(14, 52)
    assert clock("905") == dt.time(9, 5)
    for text in ("", "24:00", "14:60", "14", "14:52:10", "14:5", "\u0661\u0664:52"):
        with pytest.raises(InputError, match=r"^the time has to be like 14:52, not "):
            clock(text)
    assert day(TODAY) == "Tue 2 Jun"
    at = dt.datetime(2026, 6, 2, 9, 22, 7, tzinfo=dt.UTC)
    assert (time(at), time(at, seconds=True)) == ("14:52", "14:52:07")


# ----------------------------------------------------------------------- the command line


@pytest.mark.parametrize(
    ("typed", "book", "code", "query"),
    [
        ("", "E1", "TODAY", {}),
        ("e2", "E2", "TODAY", {}),
        ("tkt", "E1", "TKT", {}),
        ("E2 blot 2026-05-29", "E2", "TKT", {"session": "2026-05-29"}),
        ("exec 29may26", "E1", "EXEC", {"session": "2026-05-29"}),
        ("tkt 1jun", "E1", "TKT", {"session": "2026-06-01"}),
        ("tkt 16jun", "E1", "TKT", {"session": "2026-06-16"}),  # one of the next two weeks
        ("tkt 17jun", "E1", "TKT", {"session": "2025-06-17"}),  # the last one there was
        ("tkt 31dec", "E1", "TKT", {"session": "2025-12-31"}),
        ("tkt 31dec26", "E1", "TKT", {"session": "2026-12-31"}),  # with its year it is any day
        ("pilot pos", "Pilot", "POS", {}),
        ("sig m&m", "E1", "SIG", {"symbol": "M&M"}),
        ("kill", "E1", "RISK", {}),
        ("health", "E1", "HLTH", {}),
    ],
)
def test_a_command(typed: str, book: str, code: str, query: dict[str, str]) -> None:
    assert parse(typed, ["E1", "E2", "Pilot"], "E1", TODAY) == (book, PAGES[code], query)


@pytest.mark.parametrize(
    ("typed", "said"),
    [
        ("buy infy", "there is no page BUY"),
        ("e2 e1", "there is no page E1"),
        ("pos infy", "POS takes nothing after it"),
        ("tkt 1jun 2jun", "TKT takes one day after it"),
        ("sig infy tcs", "SIG takes one symbol after it"),
        ("tkt yesterday", "YESTERDAY is not a day: write 2026-06-02 or 2JUN"),
        ("tkt 31jun", "31JUN is not a day: write 2026-06-02 or 2JUN"),
    ],
)
def test_a_command_that_is_not_understood(typed: str, said: str) -> None:
    with pytest.raises(InputError) as error:
        parse(typed, ["E1", "E2"], "E1", TODAY)
    assert str(error.value) == said


def test_every_word_opens_one_page() -> None:
    entries = [word for page in PAGES.values() for word in (page.code, *page.words)]
    assert len(entries) == len({*entries})
