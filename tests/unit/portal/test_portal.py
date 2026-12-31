"""Point-in-time data portal (P2-03): pitfalls P1 and P2 of spec 08 s7, the holdout
vault, and the rules the views apply."""

from __future__ import annotations

import datetime as dt
import random
import struct
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import bt.data.portal as portal_module
from bt.common.calendars import TradingCalendar
from bt.common.config import ConfigError
from bt.common.errors import (
    DataNotAvailable,
    LookaheadError,
    NaiveDatetimeError,
    VaultAccessError,
)
from bt.common.timeutil import UTC, FixedClock, ist_date, to_utc
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership import Interval
from bt.data.master.timeline import Period
from bt.data.portal import (
    KNOWLEDGE,
    DataPortal,
    PortalConfig,
    PortalView,
    VaultWindow,
    knowledge_times,
    load_portal,
)
from bt.data.store.canonical import INDEX_EOD_SCHEMA
from bt.data.store.release import LakeReader, LocalReleaseCatalog, ReleaseBuilder
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import (
    ADJUSTMENT,
    DECISION,
    END,
    INDEX,
    PORTAL,
    SECURITIES,
    START,
    at,
    eq_rows,
    events,
    fact,
    facts,
    fo_rows,
    interval,
    known_at,
    make_portal,
    memberships,
    poison_eq,
    poison_events,
    poison_facts,
    poison_members,
    poison_sizes,
    price,
    size_rows,
    size_table,
    table_bytes,
)
from tests.unit.quality.dq_fixtures import eq_row, eq_table

D = Decimal
LOOKBACK = 64
DAY = dt.date(2024, 3, 6)  # a Wednesday session
NEXT = dt.date(2024, 3, 7)


@pytest.fixture(scope="module")
def rows(nse: TradingCalendar) -> list[dict[str, Any]]:
    return eq_rows(nse)


@pytest.fixture(scope="module")
def portal(nse: TradingCalendar, rows: list[dict[str, Any]]) -> DataPortal:
    return make_portal(nse, rows, fo=fo_rows(nse))


def decisions(calendar: TradingCalendar, count: int = 50, seed: int = 11) -> list[dt.datetime]:
    rng = random.Random(seed)
    sessions = calendar.sessions_in_range(START, END)[LOOKBACK:]
    clocks = (dt.time(9, 0), dt.time(15, 30), dt.time(19, 0), dt.time(20, 0))
    return [at(day, rng.choice(clocks)) for day in rng.sample(sessions, count)]


def signal(portal: DataPortal, decision: dt.datetime) -> bytes:
    """A momentum signal over the index members, with everything it read attached."""
    view = portal.at(decision)
    members = view.universe(INDEX)
    bars = view.bars(members, ["close", "volume", "cpf"], LOOKBACK)
    raw = view.bars(members, ["close", "prev_close", "volume"], LOOKBACK, "none")
    ids = bars.column("security_id").to_numpy()
    closes = bars.column("close").to_numpy()
    scores = []
    for security_id in members:
        series = closes[ids == security_id]
        scores.append(float(series[-1] / series[0] - 1.0) if len(series) > 1 else float("nan"))
    packed = struct.pack(f"<{len(members)}q{len(scores)}d", *members, *scores)
    return packed + table_bytes(bars) + table_bytes(raw)


# ------------------------------------------------------------------ pitfall P1


def poisoning_check(nse: TradingCalendar, rows: list[dict[str, Any]], portal: DataPortal) -> None:
    rng = random.Random(3)
    chosen = decisions(nse)
    assert len(chosen) == 50
    late_rows = late_events = pending_changes = 0
    for decision in chosen:
        clean = signal(portal, decision)
        noisy = make_portal(
            nse,
            poison_eq(rows, decision, rng),
            corporate_actions=poison_events(events(), decision, rng),
            members=poison_members(memberships(), decision, rng),
        )
        assert signal(noisy, decision) == clean
        cutoff = to_utc(decision)
        stripped = make_portal(
            nse,
            [row for row in rows if known_at(row) <= cutoff],
            corporate_actions=[e for e in events() if to_utc(e.published_at) <= cutoff],
            members=poison_members(memberships(), decision, rng),
        )
        assert signal(stripped, decision) == clean
        day = ist_date(decision)
        late_rows += any(row["trade_date"] <= day and known_at(row) > cutoff for row in rows)
        late_events += any(e.ex_date <= day and to_utc(e.published_at) > cutoff for e in events())
        pending_changes += any(
            i.announced_at is not None and to_utc(i.announced_at) > cutoff
            for i in memberships()[INDEX]
        )
    # The sample must contain the hard cases, or the test proves nothing.
    assert late_rows >= 10
    assert late_events >= 1
    assert pending_changes >= 5


@pytest.mark.pitfall("P1")
def test_future_poisoning_leaves_the_signal_bit_identical_on_50_decision_dates(
    nse: TradingCalendar, rows: list[dict[str, Any]], portal: DataPortal
) -> None:
    poisoning_check(nse, rows, portal)


@pytest.mark.pitfall("P1", catches=True)
@pytest.mark.pitfall("P6", catches=True)
def test_the_poisoning_test_catches_a_universe_that_ignores_announcement_times(
    nse: TradingCalendar, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def by_effective_date_only(self: PortalView, name: str) -> list[Interval]:
        return list(self._portal._memberships[name])

    monkeypatch.setattr(PortalView, "members", by_effective_date_only)
    with pytest.raises(AssertionError):
        poisoning_check(nse, rows, make_portal(nse, rows))


@pytest.mark.pitfall("P1", catches=True)
def test_the_poisoning_test_catches_adjustment_with_corporate_actions_published_later(
    nse: TradingCalendar, rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = portal_module.adjust_table

    def with_hindsight(table: pa.Table, items: Any, **options: Any) -> pa.Table:
        options["knowledge_ts"] = dt.datetime(2030, 1, 1, tzinfo=UTC)
        return real(table, items, **options)

    monkeypatch.setattr(portal_module, "adjust_table", with_hindsight)
    with pytest.raises(AssertionError):
        poisoning_check(nse, rows, make_portal(nse, rows))


@pytest.mark.pitfall("P1", catches=True)
def test_a_portal_that_takes_the_trade_date_as_knowledge_time_fails_the_poisoning_test(
    nse: TradingCalendar, rows: list[dict[str, Any]], portal: DataPortal
) -> None:
    rng = random.Random(3)
    failures = 0
    for decision in decisions(nse):
        leaky_rows = [dict(row, published_at=None) for row in poison_eq(rows, decision, rng)]
        if signal(make_portal(nse, leaky_rows), decision) != signal(portal, decision):
            failures += 1
    assert failures >= 10


def dated(portal: DataPortal, decision: dt.datetime) -> tuple[Any, ...]:
    """Everything a strategy can read beside prices and the option chain."""
    view = portal.at(decision)
    assert view.sessions()[-1] == view.session < view.following
    return (
        table_bytes(view.daily("eq_size", LOOKBACK)),
        view.facts(Attr.SECTOR),
        view.members(INDEX),
    )


def dated_poisoning_check(nse: TradingCalendar) -> None:
    rng = random.Random(9)
    sizes, sectors = size_rows(nse), facts(nse)
    rows = [one(START), one(END)]
    portal = make_portal(nse, rows, sizes=size_table(sizes), dated=sectors)
    late = pending = 0
    for decision in decisions(nse):
        noisy = make_portal(
            nse,
            rows,
            members=poison_members(memberships(), decision, rng),
            sizes=poison_sizes(sizes, decision, rng),
            dated=poison_facts(sectors, decision, portal.at(decision).following, rng),
        )
        # An entry nobody had heard of yet and an exit told later are not there in either.
        assert dated(noisy, decision) == dated(portal, decision)
        day = ist_date(decision)
        late += any(row["trade_date"] <= day and known_at(row) > to_utc(decision) for row in sizes)
        pending += any(
            fact.period.start <= day and fact.published_at > to_utc(decision) for fact in sectors
        )
    assert late >= 10
    assert pending >= 10


@pytest.mark.pitfall("P1")
def test_further_tables_facts_and_index_history_are_unchanged_by_poisoning(
    nse: TradingCalendar,
) -> None:
    dated_poisoning_check(nse)


@pytest.mark.pitfall("P1", catches=True)
@pytest.mark.parametrize("method", ["facts", "daily", "members"])
def test_the_poisoning_test_catches_what_is_read_with_hindsight(
    nse: TradingCalendar, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    honest = getattr(PortalView, method)

    def with_hindsight(self: PortalView, *args: Any) -> Any:
        later = PortalView(self._portal, at(END) + dt.timedelta(days=30), self.session)
        return honest(later, *args)

    monkeypatch.setattr(PortalView, method, with_hindsight)
    with pytest.raises(AssertionError):
        dated_poisoning_check(nse)


def test_option_chain_is_unchanged_by_poisoning(nse: TradingCalendar, portal: DataPortal) -> None:
    rng = random.Random(5)
    fo = fo_rows(nse)
    for day in nse.sessions_in_range(dt.date(2024, 3, 1), dt.date(2024, 3, 15)):
        for clock in (dt.time(9, 0), dt.time(20, 0)):
            decision = at(day, clock)
            noisy = []
            for row in fo:
                if to_utc(at(row["trade_date"], dt.time(19, 0))) > to_utc(decision):
                    row = dict(row, close=price(rng), settle_price=price(rng), oi=rng.randrange(9))
                noisy.append(row)
            poisoned = make_portal(nse, eq_rows(nse)[:5], fo=noisy)
            clean = portal.at(decision).option_chain("NIFTY")
            assert table_bytes(poisoned.at(decision).option_chain("NIFTY")) == table_bytes(clean)


# ------------------------------------------------------------------ pitfall P2


def one(day: dt.date, security_id: int = 1, close: str = "100.00", **more: Any) -> dict[str, Any]:
    return eq_row(day, security_id, close, **more)


def closes_of(table: pa.Table) -> list[tuple[dt.date, Any]]:
    return list(
        zip(table.column("trade_date").to_pylist(), table.column("close").to_pylist(), strict=True)
    )


@pytest.mark.pitfall("P2")
def test_every_row_gets_a_knowledge_time() -> None:
    published = dt.datetime(2024, 3, 8, 4, 30, tzinfo=UTC)
    table = eq_table(
        [
            one(DAY),
            one(DAY, 2, exchange="BSE", series="A"),
            one(DAY, 3, published_at=published),
            one(DAY, 4, exchange="MSEI", published_at=published),
        ]
    )
    assert knowledge_times(table, PORTAL).to_pylist() == [
        dt.datetime(2024, 3, 6, 13, 30, tzinfo=UTC),  # 19:00 IST on the trade date
        dt.datetime(2024, 3, 6, 13, 30, tzinfo=UTC),
        published,
        published,
    ]


@pytest.mark.pitfall("P2", catches=True)
def test_a_row_with_no_knowledge_time_is_refused(nse: TradingCalendar) -> None:
    with pytest.raises(LookaheadError, match=r"\['MSEI'\] have no published_at"):
        make_portal(nse, [one(DAY), one(DAY, 2, exchange="MSEI")])


def test_the_days_bar_is_seen_only_from_the_time_it_is_known(nse: TradingCalendar) -> None:
    portal = make_portal(nse, [one(dt.date(2024, 3, 5), close="99.00"), one(DAY, close="101.00")])
    before = portal.at(at(DAY, dt.time(18, 59))).bars([1], ["close"], 5, "none")
    after = portal.at(at(DAY, dt.time(19, 0))).bars([1], ["close"], 5, "none")
    assert closes_of(before) == [(dt.date(2024, 3, 5), D("99.00"))]
    assert closes_of(after) == [(dt.date(2024, 3, 5), D("99.00")), (DAY, D("101.00"))]


@pytest.mark.pitfall("P2")
def test_a_row_published_late_is_absent_until_it_is_published(nse: TradingCalendar) -> None:
    late = one(DAY, close="101.00", published_at=to_utc(at(dt.date(2024, 3, 11), dt.time(10, 0))))
    portal = make_portal(nse, [one(dt.date(2024, 3, 5), close="99.00"), late])
    for day in (DAY, NEXT, dt.date(2024, 3, 11)):
        clock = dt.time(9, 59) if day == dt.date(2024, 3, 11) else dt.time(20, 0)
        seen = portal.at(at(day, clock)).bars([1], ["close"], 5, "none")
        assert closes_of(seen) == [(dt.date(2024, 3, 5), D("99.00"))]
    seen = portal.at(at(dt.date(2024, 3, 11), dt.time(10, 0))).bars([1], ["close"], 5, "none")
    assert closes_of(seen)[-1] == (DAY, D("101.00"))


def test_asking_for_a_date_after_the_decision_date_raises(portal: DataPortal) -> None:
    view = portal.at(at(DAY))
    with pytest.raises(LookaheadError, match="bars up to 2024-03-07 asked at the decision date"):
        view.bars([1], ["close"], 5, end=NEXT)
    assert view.bars([1], ["close"], 5, end=DAY).num_rows == 5


@pytest.mark.pitfall("P2", catches=True)
def test_a_future_row_that_gets_past_the_filter_raises(
    nse: TradingCalendar, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 08 P2: inject a row with a future knowledge time and expect the error."""
    late = one(DAY, close="101.00", published_at=to_utc(at(NEXT, dt.time(10, 0))))
    portal = make_portal(nse, [one(dt.date(2024, 3, 5)), late])

    def everything(self: DataPortal, table: pa.Table, decision: dt.datetime) -> pa.Array:
        return pa.array([True] * table.num_rows)

    monkeypatch.setattr(DataPortal, "_known", everything)
    with pytest.raises(LookaheadError, match="a row known only at 2024-03-07T04:30:00"):
        portal.at(at(DAY)).bars([1], ["close"], 5, "none")


@pytest.mark.pitfall("P23", catches=True)
def test_a_decision_time_without_a_zone_is_refused(portal: DataPortal) -> None:
    with pytest.raises(NaiveDatetimeError):
        portal.at(dt.datetime(2024, 3, 6, 20, 0))  # noqa: DTZ001


# ------------------------------------------------------------------ bars


def test_bars_cover_the_last_sessions_sorted_by_security_then_date(
    nse: TradingCalendar, portal: DataPortal
) -> None:
    bars = portal.at(at(DAY)).bars([4, 8], ["close", "volume"], 10)
    assert bars.schema.names == ["trade_date", "security_id", "close", "volume"]
    assert bars.schema.metadata is None
    assert KNOWLEDGE not in bars.schema.names
    expected = nse.sessions_in_range(nse.shift(DAY, -9), DAY)
    days = bars.column("trade_date").to_pylist()
    ids = bars.column("security_id").to_pylist()
    late = {(r["security_id"], r["trade_date"]) for r in eq_rows(nse) if r["published_at"]}
    for security_id in (4, 8):
        got = [d for d, s in zip(days, ids, strict=True) if s == security_id]
        want = [d for d in expected if (security_id, d) not in late or d < nse.shift(DAY, -1)]
        assert got == want
    assert ids == sorted(ids)


@pytest.mark.pitfall("P23")
def test_a_decision_on_a_holiday_reads_up_to_the_last_session(portal: DataPortal) -> None:
    sunday = dt.date(2024, 3, 10)
    view = portal.at(at(sunday))
    assert view.session == dt.date(2024, 3, 7)  # 2024-03-08 was Mahashivratri
    assert view.bars([4], ["close"], 1).column("trade_date").to_pylist() == [view.session]


def test_adjustment_uses_only_corporate_actions_published_by_the_decision_time(
    nse: TradingCalendar,
) -> None:
    ex = dt.date(2024, 3, 6)
    split = event(1, CaType.SPLIT, ex, r="0.5", m="2")
    dividend = event(1, CaType.DIVIDEND, NEXT, r="0.98", cash="1.00")
    unannounced = event(
        1, CaType.BONUS, NEXT, r="0.5", m="2", published_at=at(dt.date(2024, 3, 12))
    )
    rows = [
        one(dt.date(2024, 3, 5), close="200.00", volume=1000),
        one(ex, close="100.00", volume=2000),
        one(NEXT, close="98.00", volume=2000),
    ]
    portal = make_portal(nse, rows, corporate_actions=[split, dividend, unannounced])
    view = portal.at(at(NEXT))
    fields = ["close", "volume", "cpf"]
    assert view.bars([1], ["close", "volume"], 3, "none").to_pydict() == {
        "trade_date": [dt.date(2024, 3, 5), ex, NEXT],
        "security_id": [1, 1, 1],
        "close": [D("200.00"), D("100.00"), D("98.00")],
        "volume": [1000, 2000, 2000],
    }
    split_only = view.bars([1], fields, 3, "split").to_pydict()
    assert split_only["close"] == [100.0, 100.0, 98.0]
    assert split_only["volume"] == [2000.0, 2000.0, 2000.0]
    total = view.bars([1], fields, 3).to_pydict()
    assert total["close"] == pytest.approx([98.0, 98.0, 98.0])
    assert total["cpf"] == pytest.approx([0.49, 0.98, 1.0])
    # The day before the dividend's ex-date, the same history has one factor less.
    earlier = portal.at(at(ex)).bars([1], fields, 3).to_pydict()
    assert earlier["close"] == [100.0, 100.0]
    # Once the bonus is published it changes history as seen from then on.
    later = portal.at(at(dt.date(2024, 3, 12))).bars([1], ["cpf"], 5).to_pydict()
    assert later["cpf"] == pytest.approx([0.245, 0.49, 1.0])


def test_the_corporate_actions_announced_so_far(nse: TradingCalendar) -> None:
    """Also those that are still to come, and those nobody has decided on."""
    told = at(DAY, dt.time(18))
    past = event(1, CaType.SPLIT, dt.date(2024, 3, 1), r="0.5", m="2")
    coming = event(2, CaType.DIVIDEND, dt.date(2024, 4, 2), r="0.98", cash="1", published_at=told)
    open_ = event(3, CaType.DEMERGER, NEXT, status="pending_review")
    portal = make_portal(nse, [one(DAY)], corporate_actions=[past, coming, open_])
    assert portal.at(told).events() == [past, coming, open_]
    assert portal.at(told - dt.timedelta(minutes=1)).events() == [past, open_]


def test_one_row_per_security_and_date_by_exchange_priority_and_series(
    nse: TradingCalendar,
) -> None:
    rows = [
        one(DAY, 1, "100.00", exchange="BSE", series="A"),
        one(DAY, 1, "100.50"),
        one(DAY, 2, "50.00", exchange="BSE", series="A"),
        one(DAY, 3, "70.00", series="N1"),  # a debenture series is not an equity price
        one(DAY, 4, "30.00", series="BE"),
        one(DAY, 4, "30.50"),
    ]
    bars = make_portal(nse, rows).at(at(DAY)).bars([1, 2, 3, 4], ["close", "exchange"], 1, "none")
    assert bars.to_pydict() == {
        "trade_date": [DAY, DAY, DAY],
        "security_id": [1, 2, 4],
        "close": [D("100.50"), D("50.00"), D("30.50")],
        "exchange": ["NSE", "BSE", "NSE"],
    }


def test_bad_requests_are_refused(portal: DataPortal) -> None:
    view = portal.at(at(DAY))
    with pytest.raises(ValueError, match="lookback must be at least 1"):
        view.bars([1], ["close"], 0)
    with pytest.raises(ValueError, match=r"unknown fields \['deliv_qty'\]"):
        view.bars([1], ["deliv_qty"], 5)
    with pytest.raises(ValueError, match=r"unknown fields \['cpf'\]"):
        view.bars([1], ["cpf"], 5, "none")
    with pytest.raises(ValueError, match=r"unknown fields \['published_at'\]"):
        view.bars([1], ["published_at"], 5, "none")
    with pytest.raises(ValueError, match=r"unknown fields \['security_id'\]"):
        view.bars([1], ["security_id"], 5)
    assert view.bars([999], ["close"], 5).num_rows == 0


# ------------------------------------------------------------------ universe


@pytest.mark.pitfall("P6")
def test_universe_is_the_membership_announced_by_the_decision_time(portal: DataPortal) -> None:
    def members(day: dt.date, clock: dt.time = dt.time(20, 0)) -> list[int]:
        return portal.at(at(day, clock)).universe(INDEX)

    assert members(dt.date(2023, 8, 31)) == [1, 2, 3, 4, 5]
    assert members(dt.date(2023, 9, 29)) == [1, 2, 3, 4, 5]  # change announced, not effective
    assert members(dt.date(2023, 10, 3), dt.time(9, 0)) == [1, 2, 3, 5, 6]  # the dummy is left out
    assert members(dt.date(2024, 3, 27)) == [1, 2, 3, 5, 6]
    assert members(dt.date(2024, 3, 28)) == [1, 2, 3, 6, 7]


@pytest.mark.pitfall("P6")
def test_a_change_announced_after_it_took_effect_is_not_seen_before(nse: TradingCalendar) -> None:
    effective, told = dt.date(2024, 3, 4), at(DAY, dt.time(18, 0))
    members = {
        INDEX: [
            interval(1, START, effective, exit_announced_at=told),
            interval(2, effective, entry_observed=True, announced_at=told),
            interval(3, START, effective),  # an exit with no announcement time on record
        ]
    }
    portal = make_portal(nse, [one(DAY)], members=members)
    assert portal.at(at(dt.date(2024, 3, 5))).universe(INDEX) == [1]
    assert portal.at(at(DAY, dt.time(17, 59))).universe(INDEX) == [1]
    assert portal.at(at(DAY, dt.time(18, 0))).universe(INDEX) == [2]


def test_an_index_without_history_is_not_available(portal: DataPortal) -> None:
    with pytest.raises(DataNotAvailable, match="no membership history loaded for 'NIFTY 50'"):
        portal.at(at(DAY)).universe("NIFTY 50")


def test_the_history_of_an_index_as_announced_by_then(portal: DataPortal) -> None:
    before = {i.security_id: i for i in portal.at(at(dt.date(2023, 8, 31))).members(INDEX)}
    assert sorted(before) == [1, 2, 3, 4, 5]
    assert (before[4].end, before[4].exit_announced_at) == (None, None)
    after = {i.security_id: i for i in portal.at(at(dt.date(2023, 9, 1))).members(INDEX)}
    assert sorted(after) == [1, 2, 3, 4, 5, 6, 99]
    assert after[4].end == dt.date(2023, 10, 3)
    assert after[5].end is None
    assert after[99].is_dummy


# ------------------------------------------------------------------ dates, facts, tables


def test_the_sessions_run_from_the_first_price_to_the_decision(nse: TradingCalendar) -> None:
    first = dt.date(2024, 2, 27)
    portal = make_portal(nse, [one(DAY, 2), one(first), one(NEXT)])
    view = portal.at(at(DAY))
    assert view.sessions() == nse.sessions_in_range(first, DAY)
    assert view.following == NEXT
    assert portal.at(at(dt.date(2024, 3, 9), dt.time(12))).following == dt.date(2024, 3, 11)
    assert portal.at(at(first)).sessions() == (first,)
    assert portal.at(at(dt.date(2024, 2, 26))).sessions() == ()


def test_the_evening_of_a_session_seen_from_the_next_morning(nse: TradingCalendar) -> None:
    morning = at(NEXT, dt.time(8, 10))
    told = [fact(1, "I", NEXT, attr=Attr.SURV_GSM, told=morning)]
    portal = make_portal(nse, [one(DAY), one(NEXT)], dated=told)
    view = portal.at(morning, DAY)
    assert (view.session, view.following, view.decision_ts) == (DAY, NEXT, to_utc(morning))
    assert view.facts(Attr.SURV_GSM) == told
    assert portal.at(at(DAY), DAY).facts(Attr.SURV_GSM) == []
    late = portal.at(at(NEXT), DAY)
    assert late.sessions() == (DAY,)
    assert late.bars([1], ["close"], 1).column("trade_date").to_pylist() == [DAY]
    with pytest.raises(LookaheadError, match="is no session that was over"):
        portal.at(morning, dt.date(2024, 3, 11))
    with pytest.raises(LookaheadError, match="is no session that was over"):
        portal.at(at(dt.date(2024, 3, 11)), dt.date(2024, 3, 9))  # a Saturday


def test_a_fact_is_seen_from_the_time_it_was_told_until_its_end_is_near(
    nse: TradingCalendar,
) -> None:
    def seen(day: dt.date, clock: dt.time = DECISION) -> list[tuple[str, Period]]:
        return [(f.value, f.period) for f in portal.at(at(day, clock)).facts(Attr.SECTOR)]

    tuesday, thursday, friday = dt.date(2024, 3, 5), NEXT, dt.date(2024, 3, 8)
    portal = make_portal(
        nse,
        [one(DAY)],
        dated=[
            fact(1, "Power", START, thursday, told=at(START)),
            fact(1, "Services", thursday, told=at(DAY, dt.time(18))),
            fact(1, "I", thursday, told=at(START), attr=Attr.SURV_GSM),
        ],
    )
    power, open_end = Period(START, thursday), Period(START)
    assert seen(dt.date(2023, 1, 1)) == []
    assert seen(tuesday) == [("Power", open_end)]  # that it ends is not known yet
    assert seen(DAY, dt.time(17, 59)) == [("Power", power)]
    assert seen(DAY) == [("Power", power), ("Services", Period(thursday))]
    assert seen(friday) == [("Power", power), ("Services", Period(thursday))]
    # Told long before, but it starts after the next session.
    assert portal.at(at(tuesday)).facts(Attr.SURV_GSM) == []
    assert [f.security_id for f in portal.at(at(DAY)).facts(Attr.SURV_GSM)] == [1]
    assert portal.at(at(DAY)).facts(Attr.SURV_ESM) == []


def test_another_daily_table_over_the_last_sessions(nse: TradingCalendar) -> None:
    sizes = size_rows(nse)
    portal = make_portal(nse, [one(DAY)], sizes=size_table(sizes))
    rows = portal.at(at(DAY)).daily("eq_size", 3)
    due = [row for row in sizes if dt.date(2024, 3, 4) <= row["trade_date"] <= DAY]
    known = [row["shares"] for row in due if known_at(row) <= to_utc(at(DAY))]
    assert len(known) < len(due) == 24
    assert sorted(rows.column("shares").to_pylist()) == sorted(known)
    assert set(rows.schema.names) == {
        "trade_date", "exchange", "security_id", "face_value", "shares", "mcap_inr",
        "upper_band_hit", "lower_band_hit",
    }  # fmt: skip
    morning = portal.at(at(DAY, dt.time(9))).daily("eq_size", 1)
    assert morning.num_rows == 0
    with pytest.raises(DataNotAvailable, match="no index_eod table"):
        portal.at(at(DAY)).daily("index_eod", 3)


def test_a_daily_table_inside_the_vault_is_refused(nse: TradingCalendar) -> None:
    vault = VaultWindow(dt.date(2024, 2, 1), dt.date(2024, 3, 4))
    portal = make_portal(nse, [one(DAY)], sizes=size_table(size_rows(nse)), vault=vault)
    assert portal.at(at(DAY)).daily("eq_size", 2).num_rows
    with pytest.raises(VaultAccessError, match="2024-03-04"):
        portal.at(at(DAY)).daily("eq_size", 3)


# ------------------------------------------------------------------ option chain


def test_option_chain_is_the_latest_known_session(portal: DataPortal) -> None:
    evening = portal.at(at(DAY)).option_chain("NIFTY")
    assert set(evening.column("trade_date").to_pylist()) == {DAY}
    assert evening.column("instrument_type").to_pylist() == ["OPTIDX"] * 4
    assert list(
        zip(
            evening.column("expiry_date").to_pylist(),
            evening.column("strike").to_pylist(),
            evening.column("option_type").to_pylist(),
            strict=True,
        )
    ) == [
        (dt.date(2024, 3, 28), D("22000.00"), "CE"),
        (dt.date(2024, 3, 28), D("22000.00"), "PE"),
        (dt.date(2024, 3, 28), D("22500.00"), "CE"),
        (dt.date(2024, 4, 25), D("22000.00"), "CE"),
    ]
    assert "published_at" not in evening.schema.names
    assert KNOWLEDGE not in evening.schema.names
    morning = portal.at(at(DAY, dt.time(9, 15))).option_chain("NIFTY")
    assert set(morning.column("trade_date").to_pylist()) == {dt.date(2024, 3, 5)}
    april = portal.at(at(DAY)).option_chain("NIFTY", dt.date(2024, 4, 25))
    assert april.column("contract_id").to_pylist() == [300]
    assert portal.at(at(DAY)).option_chain("BANKNIFTY").num_rows == 0
    assert portal.at(at(dt.date(2024, 2, 1))).option_chain("NIFTY").num_rows == 0


def test_an_option_chain_from_inside_the_vault_is_refused(nse: TradingCalendar) -> None:
    vault = VaultWindow(dt.date(2024, 2, 1), dt.date(2024, 3, 5))
    portal = make_portal(nse, eq_rows(nse)[:5], fo=fo_rows(nse), vault=vault)
    with pytest.raises(VaultAccessError, match="2024-03-05 is inside"):
        portal.at(at(DAY, dt.time(9, 15))).option_chain("NIFTY")
    assert portal.at(at(DAY)).option_chain("NIFTY").num_rows == 4


def test_no_derivatives_table_and_no_fundamentals(nse: TradingCalendar) -> None:
    view = make_portal(nse, [one(DAY)]).at(at(DAY))
    with pytest.raises(DataNotAvailable, match="no fo_eod table"):
        view.option_chain("NIFTY")
    with pytest.raises(DataNotAvailable, match="P1-13"):
        view.fundamentals([1], ["book_value"])


# ------------------------------------------------------------------ vault


def test_a_decision_inside_the_unopened_vault_raises(
    nse: TradingCalendar, rows: list[dict[str, Any]]
) -> None:
    vault = VaultWindow(dt.date(2024, 1, 1), dt.date(2024, 6, 28))
    portal = make_portal(nse, rows, vault=vault)
    assert portal.at(at(dt.date(2023, 12, 29))).bars([1], ["close"], 5).num_rows == 5
    for day in (dt.date(2024, 1, 1), DAY, dt.date(2024, 6, 28)):
        with pytest.raises(VaultAccessError, match=r"inside the holdout vault 2024-01-01\.\."):
            portal.at(at(day))
    # A Saturday just after the vault still resolves to a session inside it.
    with pytest.raises(VaultAccessError):
        portal.at(at(dt.date(2024, 6, 29)))
    opened = make_portal(nse, rows, vault=vault, vault_open=True)
    assert opened.at(at(DAY)).bars([1], ["close"], 5).num_rows == 5


def test_a_later_decision_cannot_ask_for_bars_ending_inside_the_vault(
    nse: TradingCalendar, rows: list[dict[str, Any]]
) -> None:
    vault = VaultWindow(dt.date(2024, 1, 1), dt.date(2024, 3, 1))
    view = make_portal(nse, rows, vault=vault).at(at(DAY))
    with pytest.raises(VaultAccessError):
        view.bars([1], ["close"], 5, end=dt.date(2024, 2, 15))
    assert view.bars([1], ["close"], 5, end=dt.date(2023, 12, 29)).num_rows == 5
    assert view.bars([1], ["close"], 3).num_rows == 3


def test_a_lookback_that_reaches_into_or_across_the_vault_is_refused(
    nse: TradingCalendar, rows: list[dict[str, Any]]
) -> None:
    vault = VaultWindow(dt.date(2024, 2, 1), dt.date(2024, 3, 1))
    view = make_portal(nse, rows, vault=vault).at(at(dt.date(2024, 3, 4)))
    assert view.bars([1], ["close"], 1).num_rows == 1
    for lookback in (3, 40):  # starts inside the vault, starts before it
        with pytest.raises(VaultAccessError, match="at least partly inside"):
            view.bars([1], ["close"], lookback)
    opened = make_portal(nse, rows, vault=vault, vault_open=True).at(at(dt.date(2024, 3, 4)))
    assert opened.bars([1], ["close"], 40).num_rows == 40


def test_the_vault_is_the_last_months_before_registration() -> None:
    window = VaultWindow.before(dt.date(2026, 12, 8), 12)
    assert (window.start, window.end) == (dt.date(2025, 12, 9), dt.date(2026, 12, 8))
    window = VaultWindow.before(dt.date(2024, 3, 31), 1)
    assert (window.start, window.end) == (dt.date(2024, 3, 1), dt.date(2024, 3, 31))
    window = VaultWindow.before(dt.date(2025, 1, 15), 3)
    assert (window.start, window.end) == (dt.date(2024, 10, 16), dt.date(2025, 1, 15))
    assert window.overlaps(dt.date(2024, 10, 1), dt.date(2024, 10, 16))
    assert not window.overlaps(dt.date(2024, 10, 1), dt.date(2024, 10, 15))
    with pytest.raises(ValueError, match="months must be at least 1"):
        VaultWindow.before(dt.date(2025, 1, 15), 0)
    with pytest.raises(ValueError, match="vault start must not be after its end"):
        VaultWindow(dt.date(2025, 1, 2), dt.date(2025, 1, 1))


# ------------------------------------------------------------------ releases and config


def test_a_portal_built_from_a_release_carries_the_release_as_its_snapshot(
    tmp_path: Path, nse: TradingCalendar
) -> None:
    days = nse.sessions_in_range(dt.date(2024, 3, 1), DAY)
    table = eq_table([one(day, 1, f"{100 + n}.00") for n, day in enumerate(days)])
    clock = FixedClock(dt.datetime(2024, 3, 8, 13, 0, tzinfo=UTC))
    with ReleaseBuilder(
        tmp_path,
        LocalReleaseCatalog(tmp_path),
        parent=None,
        kind="daily",
        code_sha="a" * 40,
        clock=clock,
    ) as builder:
        builder.add("eq_eod", {"exchange": "NSE", "year": 2024}, table)
        release = builder.commit()
    portal = DataPortal.from_release(
        LakeReader(tmp_path), 1, calendar=nse, config=PORTAL, adjustment=ADJUSTMENT
    )
    view = portal.at(at(DAY))
    assert view.snapshot_id() == f"release-00000001:{release.manifest_sha256[:16]}"
    assert view.bars([1], ["close"], 2, "none").column("close").to_pylist() == [
        D(f"{100 + len(days) - 2}.00"),
        D(f"{100 + len(days) - 1}.00"),
    ]
    with pytest.raises(DataNotAvailable):
        view.option_chain("NIFTY")


def test_a_portal_holds_the_securities_and_tables_that_were_asked_for(
    tmp_path: Path, nse: TradingCalendar
) -> None:
    days = nse.sessions_in_range(dt.date(2024, 3, 1), DAY)
    sizes = [row for row in size_rows(nse) if row["trade_date"] in days]
    clock = FixedClock(dt.datetime(2024, 3, 8, 13, 0, tzinfo=UTC))
    with ReleaseBuilder(
        tmp_path,
        LocalReleaseCatalog(tmp_path),
        parent=None,
        kind="daily",
        code_sha="a" * 40,
        clock=clock,
    ) as builder:
        rows = [one(day, security_id) for day in days for security_id in (1, 2, 3)]
        builder.add("eq_eod", {"exchange": "NSE", "year": 2024}, eq_table(rows))
        builder.add("eq_size", {"exchange": "NSE", "year": 2024}, size_table(sizes))
        same = {"exchange": "NSE", "index_code": INDEX, "close": D(22000)}
        levels = [{"trade_date": day, "ingested_at": at(day), **same} for day in days]
        index = pa.Table.from_pylist(levels, schema=INDEX_EOD_SCHEMA)
        builder.add("index_eod", {"exchange": "NSE", "year": 2024}, index)
        builder.commit()

    def portal(**more: Any) -> DataPortal:
        return DataPortal.from_release(
            LakeReader(tmp_path), 1, calendar=nse, config=PORTAL, adjustment=ADJUSTMENT, **more
        )

    told = [fact(1, "Power", START, told=at(START))]
    tables = ["eq_size", "index_eod"]
    view = portal(security_ids={1, 3}, daily=tables, facts=told, start=days[1]).at(at(DAY))
    bars = view.bars([1, 2, 3], ["close"], len(days))
    assert set(bars.column("security_id").to_pylist()) == {1, 3}
    assert view.sessions() == days[1:]
    asked = view.daily("eq_size", 9)
    assert days[0] not in asked.column("trade_date").to_pylist()
    assert set(asked.column("security_id").to_pylist()) == {1, 3}
    assert view.daily("index_eod", 9).column("trade_date").to_pylist() == list(days[1:])
    assert view.facts(Attr.SECTOR) == told
    everything = portal().at(at(DAY)).bars([1, 2, 3], ["close"], 1)
    assert everything.num_rows == 3
    with pytest.raises(DataNotAvailable, match="no eq_size table"):
        portal().at(at(DAY)).daily("eq_size", 1)


def test_the_shipped_config_is_an_assumption_until_real_files_show_the_time() -> None:
    config = load_portal(CONFIG_DIR)
    assert config.eod_known_at == {"NSE": dt.time(19, 0), "BSE": dt.time(19, 0)}
    assert config.status.value == "ASSUMPTION"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("eod_known_at: {NSE: 1900}\nstatus: ASSUMPTION\n", "write the time as text"),
        ('eod_known_at: {NSE: "19:00+05:30"}\nstatus: ASSUMPTION\n', "without an offset"),
        ('eod_known_at: {NSE: "19:00"}\n', "status"),
    ],
)
def test_a_bad_config_is_refused(tmp_path: Path, text: str, message: str) -> None:
    (tmp_path / "portal.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_portal(tmp_path)


def test_the_synthetic_market_has_the_hard_cases(rows: list[dict[str, Any]]) -> None:
    assert len(rows) == len(SECURITIES) * len({row["trade_date"] for row in rows})
    late = [row for row in rows if row["published_at"] is not None]
    assert len(late) > 100
    assert all(known_at(row).date() > row["trade_date"] for row in late)
    assert isinstance(PORTAL, PortalConfig)
    assert np.isfinite([float(row["close"]) for row in rows]).all()
