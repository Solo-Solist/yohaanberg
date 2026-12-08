"""Pure rules of the security master: valid-time planning and identifier attachment."""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.common.errors import NaiveDatetimeError
from bt.common.timeutil import UTC
from bt.data.master.identifiers import (
    Attr,
    IdentifierIndex,
    Method,
    Miss,
    is_valid_isin,
    isin_issuer_code,
)
from bt.data.master.timeline import (
    AttrRow,
    Period,
    Plan,
    TimelineError,
    plan_assertion,
    plan_end,
)

P0 = dt.datetime(2020, 1, 1, tzinfo=UTC)
P1 = dt.datetime(2026, 1, 8, 12, 0, tzinfo=UTC)


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


def period(start: str, end: str | None = None) -> Period:
    return Period(d(start), d(end) if end else None)


def row(
    value: str,
    start: str,
    end: str | None = None,
    *,
    sid: int = 1,
    attr: str = "ISIN",
    published: dt.datetime = P0,
    doc: int | None = None,
) -> AttrRow:
    return AttrRow(sid, attr, value, period(start, end), published, doc)


def apply(current: list[AttrRow], plan: Plan) -> list[AttrRow]:
    kept = [r for r in current if r not in plan.close]
    return sorted([*kept, *plan.insert], key=lambda r: r.period)


# --- Period ----------------------------------------------------------------------------


def test_period_basics() -> None:
    p = period("2020-01-01", "2020-02-01")
    assert p.contains(d("2020-01-01"))
    assert p.contains(d("2020-01-31"))
    assert not p.contains(d("2020-02-01"))  # end is exclusive
    assert not p.contains(d("2019-12-31"))
    assert period("2020-01-01").contains(d("2999-01-01"))
    for bad_end in ("2020-01-01", "2019-01-01"):
        with pytest.raises(TimelineError):
            period("2020-01-01", bad_end)


def test_period_overlap_cover_minus() -> None:
    a = period("2020-01-01", "2020-03-01")
    assert a.overlaps(period("2020-02-01"))
    assert not a.overlaps(period("2020-03-01"))  # touching is not overlapping
    assert not period("2020-03-01", "2020-04-01").overlaps(a)
    assert period("2020-01-01").covers(a)
    assert not a.covers(period("2020-01-01"))
    assert a.covers(period("2020-01-15", "2020-03-01"))

    assert a.minus(period("2021-01-01")) == [a]
    assert a.minus(period("2019-01-01")) == []
    assert a.minus(period("2020-02-01")) == [period("2020-01-01", "2020-02-01")]
    assert a.minus(period("2019-01-01", "2020-02-01")) == [period("2020-02-01", "2020-03-01")]
    assert period("2020-01-01").minus(period("2020-02-01", "2020-03-01")) == [
        period("2020-01-01", "2020-02-01"),
        period("2020-03-01"),
    ]


# --- plan_assertion --------------------------------------------------------------------


def test_first_fact_is_inserted() -> None:
    fact = row("INE237A01028", "2011-01-03")
    assert plan_assertion([], fact) == Plan((), (fact,))


def test_repeating_a_known_fact_is_a_noop() -> None:
    current = [row("INE237A01028", "2011-01-03")]
    later = row("INE237A01028", "2015-01-01", published=P1)
    assert plan_assertion(current, current[0]).is_noop
    assert plan_assertion(current, later).is_noop  # covered: earlier published_at stands


def test_new_value_supersedes_from_its_start_and_keeps_history() -> None:
    old = row("INE237A01028", "2011-01-03", doc=7)
    new = row("INE237A01036", "2026-01-14", published=P1, doc=9)

    plan = plan_assertion([old], new)

    assert plan.close == (old,)
    assert plan.insert == (row("INE237A01028", "2011-01-03", "2026-01-14", doc=7), new)
    after = apply([old], plan)
    assert [(r.value, r.period.start, r.period.end) for r in after] == [
        ("INE237A01028", d("2011-01-03"), d("2026-01-14")),
        ("INE237A01036", d("2026-01-14"), None),
    ]


def test_bounded_fact_inside_a_longer_one_splits_it() -> None:
    eq = row("EQ", "2015-01-01", attr="NSE_SERIES")
    be = row("BE", "2020-03-02", "2020-06-01", attr="NSE_SERIES", published=P1)

    plan = plan_assertion([eq], be)

    assert plan.close == (eq,)
    assert plan.insert == (
        row("EQ", "2015-01-01", "2020-03-02", attr="NSE_SERIES"),
        be,
        row("EQ", "2020-06-01", attr="NSE_SERIES"),
    )


def test_same_value_only_fills_the_uncovered_dates() -> None:
    known = row("A", "2020-01-01", "2021-01-01")
    wider = row("A", "2019-06-01", "2021-06-01", published=P1)

    plan = plan_assertion([known], wider)

    assert plan.close == ()
    assert plan.insert == (
        row("A", "2019-06-01", "2020-01-01", published=P1),
        row("A", "2021-01-01", "2021-06-01", published=P1),
    )


def test_fact_spanning_several_rows() -> None:
    current = [
        row("A", "2020-01-01", "2020-06-01"),
        row("B", "2020-06-01", "2021-01-01"),
        row("C", "2021-01-01"),
    ]
    plan = plan_assertion(current, row("B", "2020-03-01", "2021-03-01", published=P1))
    after = apply(current, plan)
    assert [(r.value, r.period.start, r.period.end) for r in after] == [
        ("A", d("2020-01-01"), d("2020-03-01")),
        ("B", d("2020-03-01"), d("2020-06-01")),
        ("B", d("2020-06-01"), d("2021-01-01")),
        ("B", d("2021-01-01"), d("2021-03-01")),
        ("C", d("2021-03-01"), None),
    ]


def test_plan_rejects_malformed_input() -> None:
    with pytest.raises(TimelineError):
        plan_assertion([row("A", "2020-01-01", sid=2)], row("B", "2020-01-01"))
    with pytest.raises(TimelineError):
        row("", "2020-01-01")
    with pytest.raises(NaiveDatetimeError):
        row("A", "2020-01-01", published=dt.datetime(2020, 1, 1))  # noqa: DTZ001


def test_plan_end() -> None:
    current = [row("A", "2020-01-01", "2020-06-01"), row("B", "2020-06-01")]
    plan = plan_end(current, d("2021-01-01"))
    assert plan.close == (current[1],)
    assert plan.insert == (row("B", "2020-06-01", "2021-01-01"),)
    assert plan_end(current, d("2020-06-01")) == Plan((current[1],), ())
    assert plan_end([current[0]], d("2020-06-01")).is_noop
    cut_both = plan_end(current, d("2020-03-01"))
    assert cut_both.close == tuple(current)
    assert cut_both.insert == (row("A", "2020-01-01", "2020-03-01"),)


_DAY0 = dt.date(2020, 1, 1)
_days = st.integers(min_value=0, max_value=60)


@st.composite
def _facts(draw: st.DrawFn) -> AttrRow:
    start = draw(_days)
    length = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=30)))
    end = None if length is None else _DAY0 + dt.timedelta(days=start + length)
    value = draw(st.sampled_from(["A", "B", "C"]))
    return AttrRow(1, "ISIN", value, Period(_DAY0 + dt.timedelta(days=start), end), P0)


def _value_on(rows: list[AttrRow], day: dt.date) -> list[str]:
    return [r.value for r in rows if r.period.contains(day)]


@settings(max_examples=300, deadline=None)
@given(st.lists(_facts(), min_size=1, max_size=8))
def test_any_sequence_of_facts_keeps_one_value_per_day(facts: list[AttrRow]) -> None:
    current: list[AttrRow] = []
    for fact in facts:
        before = current
        current = apply(current, plan_assertion(current, fact))
        for offset in range(0, 100):
            day = _DAY0 + dt.timedelta(days=offset)
            values = _value_on(current, day)
            assert len(values) <= 1  # never two values on one day
            if fact.period.contains(day):
                assert values == [fact.value]  # the new fact holds on its whole period
            else:
                assert values == _value_on(before, day)  # and nothing else moved


# --- ISIN ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "isin", ["INE237A01028", "INE237A01036", "INE758T01015", "INE002A01018", "US0378331005"]
)
def test_valid_isins(isin: str) -> None:
    assert is_valid_isin(isin)


@pytest.mark.parametrize(
    "isin", ["INE237A01037", "INE237A0103", "ine237a01036", "INE237A0103X", "", "1NE237A01036"]
)
def test_invalid_isins(isin: str) -> None:
    assert not is_valid_isin(isin)


def test_issuer_code_is_stable_across_the_kotak_split() -> None:
    assert isin_issuer_code("INE237A01028") == "237A"
    assert isin_issuer_code("INE237A01036") == "237A"
    assert isin_issuer_code("US0378331005") is None
    assert isin_issuer_code("INE237A01037") is None


# --- attaching rows --------------------------------------------------------------------

KOTAK, ETERNAL, OTHER = 101, 102, 103


@pytest.fixture
def index() -> IdentifierIndex:
    rows = [
        # Kotak Mahindra Bank: new ISIN from the split ex-date 2026-01-14 (NSE circular
        # 0036/2026, https://nsearchives.nseindia.com/content/circulars/CML72216.pdf).
        row("INE237A01028", "2011-01-03", "2026-01-14", sid=KOTAK),
        row("INE237A01036", "2026-01-14", sid=KOTAK, published=P1),
        row("KOTAKBANK", "2011-01-03", sid=KOTAK, attr="NSE_SYMBOL"),
        row("EQ", "2011-01-03", sid=KOTAK, attr="NSE_SERIES"),
        # Zomato -> Eternal: symbol ZOMATO until 2025-04-08, ETERNAL from 2025-04-09.
        row("INE758T01015", "2021-07-23", sid=ETERNAL),
        row("ZOMATO", "2021-07-23", "2025-04-09", sid=ETERNAL, attr="NSE_SYMBOL"),
        row("ETERNAL", "2025-04-09", sid=ETERNAL, attr="NSE_SYMBOL"),
        row("EQ", "2021-07-23", sid=ETERNAL, attr="NSE_SERIES"),
        # A later, unrelated security that takes over a freed symbol (synthetic).
        row("ZOMATO", "2026-06-01", sid=OTHER, attr="NSE_SYMBOL"),
        row("BE", "2026-06-01", sid=OTHER, attr="NSE_SERIES"),
    ]
    return IdentifierIndex(rows)


def test_kotak_isin_change_maps_to_one_security_id(index: IdentifierIndex) -> None:
    before = index.resolve_nse(trade_date=d("2026-01-13"), isin="INE237A01028", symbol="KOTAKBANK")
    after = index.resolve_nse(trade_date=d("2026-01-14"), isin="INE237A01036", symbol="KOTAKBANK")
    assert before.security_id == after.security_id == KOTAK
    assert (before.method, before.symbol_agrees) == (Method.ISIN, True)
    assert after.attached

    # Each ISIN is valid only on its own side of the ex-date.
    stale = index.resolve_nse(trade_date=d("2026-01-14"), isin="INE237A01028")
    early = index.resolve_nse(trade_date=d("2026-01-13"), isin="INE237A01036")
    assert (stale.security_id, stale.miss) == (None, Miss.ISIN_UNKNOWN)
    assert (early.security_id, early.miss) == (None, Miss.ISIN_UNKNOWN)
    assert not stale.attached


def test_rename_keeps_one_security_id(index: IdentifierIndex) -> None:
    old = index.resolve_nse(trade_date=d("2025-04-08"), symbol="ZOMATO", series="EQ")
    new = index.resolve_nse(trade_date=d("2025-04-09"), symbol="ETERNAL", series="EQ")
    assert old.security_id == new.security_id == ETERNAL
    assert old.method is Method.SYMBOL_SERIES

    # The ISIN did not change, so ISIN matches hold through the rename and report
    # whether the file's symbol is the one the master expects on that date.
    by_isin = index.resolve_nse(trade_date=d("2025-04-09"), isin="INE758T01015", symbol="ETERNAL")
    lagging = index.resolve_nse(trade_date=d("2025-04-09"), isin="INE758T01015", symbol="ZOMATO")
    assert (by_isin.security_id, by_isin.symbol_agrees) == (ETERNAL, True)
    assert (lagging.security_id, lagging.symbol_agrees) == (ETERNAL, False)


def test_a_symbol_is_never_matched_on_its_own_across_time(index: IdentifierIndex) -> None:
    gone = index.resolve_nse(trade_date=d("2025-04-09"), symbol="ZOMATO", series="EQ")
    assert (gone.security_id, gone.miss) == (None, Miss.SYMBOL_UNKNOWN)
    not_yet = index.resolve_nse(trade_date=d("2025-04-08"), symbol="ETERNAL", series="EQ")
    assert not_yet.miss is Miss.SYMBOL_UNKNOWN

    # The same ticker later belongs to another security: the date decides.
    reused = index.resolve_nse(trade_date=d("2026-06-01"), symbol="ZOMATO", series="BE")
    assert reused.security_id == OTHER

    assert index.resolve_nse(trade_date=d("2025-01-01"), symbol="ZOMATO").miss is Miss.NO_IDENTIFIER
    assert index.resolve_nse(trade_date=d("2025-01-01")).miss is Miss.NO_IDENTIFIER
    wrong_series = index.resolve_nse(trade_date=d("2025-01-01"), symbol="ZOMATO", series="BE")
    assert wrong_series.miss is Miss.SERIES_MISMATCH


def test_isin_on_the_row_is_never_overridden_by_the_symbol(index: IdentifierIndex) -> None:
    result = index.resolve_nse(
        trade_date=d("2025-01-01"), isin="INE002A01018", symbol="ZOMATO", series="EQ"
    )
    assert (result.security_id, result.miss) == (None, Miss.ISIN_UNKNOWN)


def test_index_helpers(index: IdentifierIndex) -> None:
    assert len(index) == 10
    assert index.value_of(ETERNAL, Attr.NSE_SYMBOL, d("2025-04-08")) == "ZOMATO"
    assert index.value_of(ETERNAL, Attr.NSE_SYMBOL, d("2020-01-01")) is None
    no_symbol = IdentifierIndex([row("INE237A01036", "2026-01-14", sid=KOTAK)])
    result = no_symbol.resolve_nse(trade_date=d("2026-02-01"), isin="INE237A01036", symbol="X")
    assert (result.security_id, result.symbol_agrees) == (KOTAK, None)

    broken = IdentifierIndex([row("X", "2020-01-01", sid=1), row("X", "2020-01-01", sid=2)])
    with pytest.raises(LookupError, match="several securities"):
        broken.lookup(Attr.ISIN, "X", d("2020-06-01"))
