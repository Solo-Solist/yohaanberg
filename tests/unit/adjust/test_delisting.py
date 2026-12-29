from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.common.timeutil import IST
from bt.data.adjust.config import AdjustmentConfig
from bt.data.adjust.delisting import (
    Delisting,
    DelistingError,
    Method,
    TerminalKind,
    missing_terminal_events,
    stopped_trading,
    terminal_event,
    terminal_events,
)
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import combined_return, total_return_table, total_returns
from tests.unit.adjust.adjust_fixtures import CONFIG, D, closes, eod, row

LAST = dt.date(2020, 3, 5)  # last trade of the target
EFFECTIVE = dt.date(2020, 3, 20)
DATA_END = dt.date(2026, 12, 4)
TARGET, ACQUIRER = 7, 8


def book(*rows: dict[str, Any]) -> PriceBook:
    return PriceBook.from_table(eod(list(rows)), series=CONFIG.price_series)


def target_only() -> PriceBook:
    return book(row(LAST - dt.timedelta(days=1), TARGET, "102.00"), row(LAST, TARGET, "100.00"))


def delisting(kind: TerminalKind, **fields: Any) -> Delisting:
    values: dict[str, Any] = {
        "security_id": TARGET,
        "kind": kind,
        "effective_date": EFFECTIVE,
        "published_at": dt.datetime(2020, 2, 20, 18, 0, tzinfo=IST),
        "entered_by": "analyst",
    }
    return Delisting(**(values | fields))


# --- acceptance -------------------------------------------------------------------------


def test_at12_compulsory_delisting_without_an_exit_price_gets_the_replacement_return() -> None:
    event = terminal_event(delisting(TerminalKind.COMP_DELIST), target_only(), CONFIG)
    assert event is not None
    assert (event.method, event.delist_return) == (Method.REPLACEMENT, D("-0.55"))
    assert event.floor_return == D("-1.0")  # the sensitivity every report shows (R4)
    assert (event.last_trade_date, event.last_close) == (LAST, D("100.0000"))
    assert event.value_per_share == D("45.000000")
    assert event.cash_per_share == 0


def test_the_replacement_return_is_configuration() -> None:
    rules = CONFIG.delisting.model_copy(update={"replacement_return": -0.30})
    config: AdjustmentConfig = CONFIG.model_copy(update={"delisting": rules})
    event = terminal_event(delisting(TerminalKind.SUSPENDED_INDEF), target_only(), config)
    assert event is not None
    assert event.delist_return == D("-0.3")


@pytest.mark.pitfall("P5", catches=True)
def test_every_stopped_security_gets_a_terminal_value_and_holdings_can_be_audited() -> None:
    """Validation pitfall P5 at the data level."""
    prices = book(
        row(LAST, TARGET, "100.00"),  # delisted, recorded
        row(LAST, 9, "40.00"),  # vanished, no record
        row(DATA_END, ACQUIRER, "500.00"),  # still trading
    )
    report = terminal_events(
        [delisting(TerminalKind.VOL_DELIST, cash_per_share=D(120))],
        prices,
        CONFIG,
        data_end=DATA_END,
    )
    assert sorted(report.events) == [TARGET, 9]
    assert sorted(stopped_trading(prices, CONFIG, data_end=DATA_END)) == [TARGET, 9]
    assert report.presumed == [9]
    presumed = report.events[9]
    assert (presumed.kind, presumed.method) == ("PRESUMED", Method.NO_RECORD)
    assert (presumed.delist_return, presumed.floor_return) == (D("-0.55"), D("-1.0"))

    holdings = [(TARGET, LAST), (9, dt.date(2021, 1, 1)), (ACQUIRER, DATA_END)]
    assert missing_terminal_events(holdings, report.events, prices, CONFIG, data_end=DATA_END) == []
    # Without the events, the two dead holdings are caught; the live one is not.
    assert missing_terminal_events(holdings, {}, prices, CONFIG, data_end=DATA_END) == [TARGET, 9]
    # A position closed before the last trade needs nothing.
    early = [(TARGET, LAST - dt.timedelta(days=1))]
    assert missing_terminal_events(early, {}, prices, CONFIG, data_end=DATA_END) == []


@settings(max_examples=50, deadline=None)
@given(
    last_days=st.lists(st.integers(min_value=0, max_value=2000), min_size=1, max_size=8),
    recorded=st.sets(st.integers(min_value=0, max_value=7)),
)
def test_no_stopped_security_is_left_without_a_terminal_value(
    last_days: list[int], recorded: set[int]
) -> None:
    rows = [
        row(DATA_END - dt.timedelta(days=age), 100 + i, "50.00") for i, age in enumerate(last_days)
    ]
    records = [
        Delisting(
            security_id=100 + i,
            kind=TerminalKind.COMP_DELIST,
            # Some effective dates fall before the last trade: a conflicting record.
            effective_date=DATA_END
            - dt.timedelta(days=last_days[i])
            + dt.timedelta(days=i % 3 - 1),
            published_at=dt.datetime(2020, 1, 1, tzinfo=IST),
            entered_by="analyst",
        )
        for i in sorted(recorded)
        if i < len(last_days)
    ]
    prices = book(*rows)
    report = terminal_events(records, prices, CONFIG, data_end=DATA_END)
    stopped = stopped_trading(prices, CONFIG, data_end=DATA_END)
    assert set(stopped) <= set(report.events)
    holdings = [(sid, last) for sid, last in stopped.items()]
    assert missing_terminal_events(holdings, report.events, prices, CONFIG, data_end=DATA_END) == []


# --- methods ----------------------------------------------------------------------------


def test_voluntary_delisting_pays_the_exit_price() -> None:
    event = terminal_event(
        delisting(TerminalKind.VOL_DELIST, cash_per_share=D(120)), target_only(), CONFIG
    )
    assert event is not None
    assert (event.method, event.delist_return, event.floor_return) == (
        Method.EXIT_PRICE,
        D("0.2"),
        D("0.2"),
    )
    assert event.cash_per_share == D(120)


def test_an_exit_value_beats_the_replacement_return_for_any_kind() -> None:
    event = terminal_event(
        delisting(TerminalKind.COMP_DELIST, cash_per_share=D(30)), target_only(), CONFIG
    )
    assert event is not None
    assert (event.method, event.delist_return) == (Method.EXIT_PRICE, D("-0.7"))


def test_merger_is_valued_at_the_acquirers_close_and_carries_into_it() -> None:
    prices = book(
        row(LAST, TARGET, "100.00"),
        row(LAST, ACQUIRER, "60.00"),
        # The effective date is a holiday: the first session after it counts.
        row(EFFECTIVE + dt.timedelta(days=3), ACQUIRER, "66.00"),
    )
    merger = delisting(
        TerminalKind.MERGED, acquirer_security_id=ACQUIRER, swap_ratio=D("1.5"), cash_per_share=D(4)
    )
    event = terminal_event(merger, prices, CONFIG)
    assert event is not None
    assert event.method is Method.MERGER_CONSIDERATION
    assert event.delist_return == D("0.03")  # (1.5 x 66 + 4) / 100 - 1
    assert (event.carry_security_id, event.carry_ratio, event.cash_per_share) == (
        ACQUIRER,
        D("1.5"),
        D(4),
    )


def test_merger_with_a_swap_ratio_but_no_acquirer_price_is_zero() -> None:
    too_late = EFFECTIVE + dt.timedelta(days=CONFIG.delisting.acquirer_price_max_days + 1)
    prices = book(row(LAST, TARGET, "100.00"), row(too_late, ACQUIRER, "66.00"))
    merger = delisting(TerminalKind.MERGED, acquirer_security_id=ACQUIRER, swap_ratio=D(2))
    event = terminal_event(merger, prices, CONFIG)
    assert event is not None
    assert (event.method, event.delist_return, event.floor_return) == (
        Method.MERGER_UNVALUED,
        D("0.0"),
        D("0.0"),
    )
    assert event.carry_security_id == ACQUIRER


def test_merger_with_nothing_known_falls_back_to_the_replacement_return() -> None:
    event = terminal_event(delisting(TerminalKind.MERGED), target_only(), CONFIG)
    assert event is not None
    assert event.method is Method.REPLACEMENT


def test_extinguished_equity_is_a_total_loss() -> None:
    event = terminal_event(delisting(TerminalKind.IBC_EXTINGUISHED), target_only(), CONFIG)
    assert event is not None
    assert (event.method, event.delist_return, event.value_per_share) == (
        Method.EXTINGUISHED,
        D("-1.0"),
        D("0.00000"),
    )


def test_the_last_close_is_the_latest_on_any_exchange() -> None:
    prices = book(
        row(LAST, TARGET, "100.00"),
        row(LAST + dt.timedelta(days=4), TARGET, "90.00", exchange="BSE", series="Z"),
    )
    event = terminal_event(delisting(TerminalKind.COMP_DELIST), prices, CONFIG)
    assert event is not None
    assert (event.exchange, event.last_close) == ("BSE", D("90.0000"))


# --- records that cannot be applied ------------------------------------------------------


def test_a_record_dated_before_the_last_trade_is_a_conflict_not_a_value() -> None:
    wrong = delisting(TerminalKind.COMP_DELIST, effective_date=LAST - dt.timedelta(days=1))
    with pytest.raises(DelistingError, match="traded on 2020-03-05, after its COMP_DELIST"):
        terminal_event(wrong, target_only(), CONFIG)
    report = terminal_events([wrong], target_only(), CONFIG, data_end=DATA_END)
    assert [sid for sid, _ in report.conflicts] == [TARGET]
    # The security did stop trading, so it still gets a value, as an unrecorded stop.
    assert report.events[TARGET].method is Method.NO_RECORD
    assert report.presumed == [TARGET]

    still_trading = book(row(DATA_END, TARGET, "100.00"))
    report = terminal_events([wrong], still_trading, CONFIG, data_end=DATA_END)
    assert (len(report.conflicts), report.events) == (1, {})


def test_a_record_for_a_security_with_no_price_is_reported() -> None:
    report = terminal_events(
        [delisting(TerminalKind.COMP_DELIST)],
        book(row(DATA_END, 9, "1.00")),
        CONFIG,
        data_end=DATA_END,
    )
    assert (report.unpriced, report.events, report.presumed) == ([TARGET], {}, [])


def test_a_recent_gap_in_trading_is_not_a_delisting() -> None:
    recent = DATA_END - dt.timedelta(days=CONFIG.delisting.presumed_after_days)
    report = terminal_events([], book(row(recent, TARGET, "10.00")), CONFIG, data_end=DATA_END)
    assert report.events == {}
    older = recent - dt.timedelta(days=1)
    report = terminal_events([], book(row(older, TARGET, "10.00")), CONFIG, data_end=DATA_END)
    assert report.presumed == [TARGET]


def test_two_records_for_one_security_are_refused() -> None:
    one = delisting(TerminalKind.COMP_DELIST)
    with pytest.raises(DelistingError, match="two delisting records"):
        terminal_events([one, one], target_only(), CONFIG, data_end=DATA_END)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"swap_ratio": D(2)}, "given together"),
        ({"acquirer_security_id": ACQUIRER}, "given together"),
        ({"acquirer_security_id": ACQUIRER, "swap_ratio": D(0)}, "must be positive"),
        ({"acquirer_security_id": TARGET, "swap_ratio": D(1)}, "into itself"),
        ({"cash_per_share": D(-1)}, "cannot be negative"),
        ({"entered_by": ""}, "entered_by"),
    ],
)
def test_inconsistent_records_are_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(DelistingError, match=message):
        delisting(TerminalKind.MERGED, **fields)


def test_kind_specific_rules() -> None:
    with pytest.raises(DelistingError, match="belongs to a merger"):
        delisting(TerminalKind.VOL_DELIST, acquirer_security_id=ACQUIRER, swap_ratio=D(1))
    with pytest.raises(DelistingError, match="redemption value"):
        delisting(TerminalKind.MATURED)
    matured = terminal_event(
        delisting(TerminalKind.MATURED, cash_per_share=D(100)), target_only(), CONFIG
    )
    assert matured is not None
    assert (matured.method, matured.delist_return) == (Method.EXIT_PRICE, D(0))


# --- in the returns table ----------------------------------------------------------------


def test_delisting_return_sits_next_to_the_last_daily_return_not_inside_it() -> None:
    prices = book(
        *closes(TARGET, LAST - dt.timedelta(days=1), ["102.00", "100.00"]),
        # BSE stopped a day earlier: its last row is not the security's last trade.
        row(LAST - dt.timedelta(days=1), TARGET, "101.50", exchange="BSE", series="B"),
        row(DATA_END, ACQUIRER, "500.00"),
    )
    report = terminal_events(
        [delisting(TerminalKind.COMP_DELIST)], prices, CONFIG, data_end=DATA_END
    )
    rows = total_returns(prices, [], terminal=report.events).rows
    by_key = {(r.exchange, r.security_id, r.trade_date): r for r in rows}

    last = by_key[("NSE", TARGET, LAST)]
    assert last.ret == pytest.approx(100 / 102 - 1)
    assert (last.delist_return, last.delist_floor_return, last.delist_method) == (
        -0.55,
        -1.0,
        "REPLACEMENT",
    )
    assert combined_return(last.ret, last.delist_return) == pytest.approx(100 / 102 * 0.45 - 1)
    assert combined_return(last.ret, last.delist_floor_return) == pytest.approx(-1.0)
    assert combined_return(0.01, None) == 0.01
    assert combined_return(None, -0.55) == pytest.approx(-0.55)  # a one-bar series

    others = [r for key, r in by_key.items() if key != ("NSE", TARGET, LAST)]
    assert all(r.delist_return is None and r.delist_method is None for r in others)

    table = total_return_table(rows)
    assert table.column("delist_method").to_pylist().count("REPLACEMENT") == 1
    assert table.column("delist_return").to_pylist().count(None) == len(rows) - 1
