from __future__ import annotations

import datetime as dt

import pytest

from bt.data.adjust.prices import Bar, DuplicateBarError, PriceBook
from tests.unit.adjust.adjust_fixtures import CONFIG, D, closes, eod, row

D1, D2, D3 = dt.date(2024, 3, 4), dt.date(2024, 3, 5), dt.date(2024, 3, 6)


def test_lookups_by_day_and_before_a_day() -> None:
    book = PriceBook.from_table(eod(closes(7, D1, ["100.00", "101.00"])))
    assert book.series() == [("NSE", 7)]
    assert book.bar("NSE", 7, D2) == Bar(D2, D("101.0000"), D("101.0000"), D("101.0000"))
    assert book.bar("NSE", 7, D3) is None
    assert book.bar("NSE", 8, D1) is None
    assert book.last_before("NSE", 7, D2) == Bar(D1, D("100.0000"), D("100.0000"), D("100.0000"))
    assert book.last_before("NSE", 7, D1) is None
    assert book.last_before("BSE", 7, D3) is None
    assert book.bars("BSE", 7) == ()


def test_only_the_configured_series_make_up_a_price_history() -> None:
    rows = [row(D1, 7, "100.00"), row(D1, 7, "99.50", series="BL"), row(D2, 7, "101.00")]
    book = PriceBook.from_table(eod(rows), series=CONFIG.price_series)
    assert [b.close for b in book.bars("NSE", 7)] == [D("100.0000"), D("101.0000")]
    with pytest.raises(DuplicateBarError, match="security 7 has two NSE price rows on 2024-03-04"):
        PriceBook.from_table(eod(rows))


def test_an_exchange_without_a_series_list_keeps_every_group() -> None:
    rows = [row(D1, 7, "100.00", exchange="BSE", series="T")]
    book = PriceBook.from_table(eod(rows), series=CONFIG.price_series)
    assert book.series() == [("BSE", 7)]


def test_around_prefers_one_exchange_with_both_bars() -> None:
    rows = (
        closes(7, D1, ["100.00"])  # NSE: cum day only
        + closes(7, D1, ["100.10", "50.10"], exchange="BSE", series="A")
        + closes(8, D1, ["10.00", "11.00"])
        + closes(8, D1, ["10.05", "11.05"], exchange="BSE", series="A")
        + closes(9, D1, ["5.00"])
    )
    book = PriceBook.from_table(eod(rows))
    priority = CONFIG.exchange_priority

    both_on_bse = book.around(7, D2, priority)
    assert both_on_bse is not None
    assert both_on_bse.exchange == "BSE"
    assert both_on_bse.ex is not None
    nse_first = book.around(8, D2, priority)
    assert nse_first is not None
    assert (nse_first.exchange, nse_first.cum.close) == ("NSE", D("10.0000"))
    cum_only = book.around(9, D2, priority)
    assert cum_only is not None
    assert cum_only.ex is None
    assert book.around(9, D1, priority) is None  # nothing before the first bar
    assert book.around(404, D2, priority) is None
