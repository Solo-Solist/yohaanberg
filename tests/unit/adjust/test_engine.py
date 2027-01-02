from __future__ import annotations

import datetime as dt
import itertools
from decimal import Decimal

import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.common.timeutil import IST
from bt.data.adjust.engine import (
    EQ_ADJUSTED_SCHEMA,
    Event,
    FactorCurve,
    Mode,
    adjust_table,
    events_used,
)
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import total_returns
from bt.data.corpactions import factors
from bt.data.corpactions.subject import CaType
from tests.unit.adjust.adjust_fixtures import (
    RIL,
    RIL_CUM_CLOSE,
    RIL_DISCOVERED,
    RIL_EX,
    RIL_PREOPEN_DONE,
    D,
    closes,
    end_of_day,
    eod,
    event,
    row,
)

GENSOL, KOTAK = 101, 102
GENSOL_EX = dt.date(2023, 10, 17)
KOTAK_EX = dt.date(2026, 1, 14)
A0 = dt.date(2024, 3, 4)


def ril_demerger() -> Event:
    computed = factors.demerger_factors_preopen(RIL_DISCOVERED, RIL_CUM_CLOSE)
    return event(
        RIL,
        CaType.DEMERGER,
        RIL_EX,
        r=computed.price,
        m=computed.share,
        status="manual_override",
        published_at=RIL_PREOPEN_DONE,
    )


def ril_prices() -> list[dict[str, object]]:
    return closes(RIL, dt.date(2023, 7, 18), ["2820.00", str(RIL_CUM_CLOSE), "2619.80", "2538.75"])


def column(table: pa.Table, name: str) -> list[float]:
    values: list[float] = table.column(name).to_pylist()
    return values


# --- acceptance -------------------------------------------------------------------------


def test_at03_ril_close_before_the_demerger_adjusts_to_the_discovered_price() -> None:
    adjusted = adjust_table(
        eod(ril_prices()),
        [ril_demerger()],
        as_of=RIL_EX,
        knowledge_ts=end_of_day(RIL_EX),
        mode=Mode.SPLIT_ONLY,
    )
    close = column(adjusted, "close")
    assert close[1] == pytest.approx(2580.00, abs=0.01)  # 2841.85 x 2580 / 2841.85
    assert close[0] == pytest.approx(2820.00 * 2580 / 2841.85, abs=0.01)
    assert close[2] == 2619.80  # the ex-date itself is not adjusted
    assert column(adjusted, "cpf")[1] == pytest.approx(0.907859, abs=1e-6)
    assert column(adjusted, "volume") == [1000.0, 1000.0, 1000.0]  # a demerger adds no shares


@pytest.mark.parametrize(
    ("as_of", "knowledge_ts"),
    [
        # Known only once the special pre-open session has ended.
        (RIL_EX, dt.datetime(2023, 7, 20, 8, 59, tzinfo=IST)),
        (RIL_EX, dt.datetime(2023, 7, 20, 9, 59, tzinfo=IST)),
        # Known, but the series is as of the day before the ex-date.
        (dt.date(2023, 7, 19), end_of_day(dt.date(2023, 7, 21))),
    ],
)
def test_at03_factor_is_not_applied_before_it_is_known_or_due(
    as_of: dt.date, knowledge_ts: dt.datetime
) -> None:
    adjusted = adjust_table(
        eod(ril_prices()),
        [ril_demerger()],
        as_of=as_of,
        knowledge_ts=knowledge_ts,
        mode=Mode.SPLIT_ONLY,
    )
    assert column(adjusted, "close")[1] == 2841.85
    assert set(column(adjusted, "cpf")) == {1.0}


def test_at04_gensol_bonus_divides_prices_by_three_and_triples_volume() -> None:
    bonus = factors.bonus_factors(D(2), D(1))
    prices = closes(GENSOL, dt.date(2023, 10, 16), ["2100.00", "705.00"], volume=900)
    adjusted = adjust_table(
        eod(prices),
        [event(GENSOL, CaType.BONUS, GENSOL_EX, r=bonus.price, m=bonus.share)],
        as_of=GENSOL_EX,
        knowledge_ts=end_of_day(GENSOL_EX),
        mode=Mode.SPLIT_ONLY,
    )
    assert column(adjusted, "close") == pytest.approx([700.0, 705.0])
    assert column(adjusted, "volume") == pytest.approx([2700.0, 900.0])
    assert column(adjusted, "csf") == pytest.approx([3.0, 1.0])


def test_at05_kotak_split_leaves_no_jump_in_the_adjusted_series() -> None:
    split = factors.split_factors(D(5), D(1))
    prices = closes(KOTAK, dt.date(2026, 1, 12), ["2090.00", "2105.00", "424.10", "426.00"])
    adjusted = adjust_table(
        eod(prices),
        [event(KOTAK, CaType.SPLIT, KOTAK_EX, r=split.price, m=split.share)],
        as_of=dt.date(2026, 1, 15),
        knowledge_ts=end_of_day(dt.date(2026, 1, 15)),
        mode=Mode.SPLIT_ONLY,
    )
    close = column(adjusted, "close")
    assert close[1] == pytest.approx(421.0)
    jumps = [abs(b / a - 1) for a, b in itertools.pairwise(close)]
    assert max(jumps) < 0.05
    raw_jump = abs(424.10 / 2105.00 - 1)
    assert raw_jump > 0.75  # what the unadjusted series shows


# --- which events are used --------------------------------------------------------------


def test_dividends_adjust_only_the_fully_adjusted_series() -> None:
    ex = dt.date(2024, 3, 1)
    prices = closes(7, dt.date(2024, 2, 29), ["500.00", "492.00"])
    dividend = event(7, CaType.DIVIDEND, ex, r="0.98", m="1", cash="10")
    split_only = adjust_table(
        eod(prices), [dividend], as_of=A0, knowledge_ts=end_of_day(A0), mode=Mode.SPLIT_ONLY
    )
    split_div = adjust_table(
        eod(prices), [dividend], as_of=A0, knowledge_ts=end_of_day(A0), mode=Mode.SPLIT_DIV
    )
    assert column(split_only, "close") == [500.0, 492.0]
    assert column(split_div, "close") == pytest.approx([490.0, 492.0])
    assert split_div.schema.metadata[b"mode"] == b"SPLIT_DIV"


@pytest.mark.parametrize("status", ["pending_review", "rejected"])
def test_actions_awaiting_review_or_rejected_are_not_applied(status: str) -> None:
    used = events_used(
        [event(7, CaType.BONUS, dt.date(2024, 3, 1), r="0.5", m="2", status=status)],
        as_of=A0,
        knowledge_ts=end_of_day(A0),
        mode=Mode.SPLIT_DIV,
    )
    assert used == []


def test_an_action_without_a_factor_is_not_applied() -> None:
    unfilled = event(7, CaType.RIGHTS, dt.date(2024, 3, 1))
    assert events_used([unfilled], as_of=A0, knowledge_ts=end_of_day(A0), mode=Mode.SPLIT_DIV) == []
    with pytest.raises(ValueError, match="no price factor"):
        FactorCurve([unfilled])


def test_actions_on_one_ex_date_multiply() -> None:
    ex = dt.date(2024, 3, 1)
    curve = FactorCurve(
        [
            event(7, CaType.BONUS, ex, r="0.5", m="2"),
            event(7, CaType.SPLIT, ex, r="0.2", m="5"),
            event(7, CaType.BONUS, dt.date(2024, 6, 3), r="0.5", m="2"),
        ]
    )
    assert curve.at(dt.date(2024, 2, 29)) == (D("0.05"), D(20))
    assert curve.at(ex) == (D("0.5"), D(2))  # only the later bonus is still ahead
    assert curve.at(dt.date(2024, 6, 3)) == (D(1), D(1))


def test_a_missing_share_factor_counts_as_one() -> None:
    curve = FactorCurve([event(7, CaType.DEMERGER, dt.date(2024, 3, 1), r="0.9")])
    assert curve.at(dt.date(2024, 2, 1)) == (D("0.9"), D(1))


# --- the table --------------------------------------------------------------------------


def test_rows_after_the_as_of_date_are_left_out_and_order_is_kept() -> None:
    rows = [
        row(dt.date(2024, 3, 5), 8, "11.00"),
        row(dt.date(2024, 3, 1), 7, "100.00"),
        row(dt.date(2024, 3, 4), 7, "101.00"),
        row(dt.date(2024, 3, 1), 8, "10.00"),
    ]
    adjusted = adjust_table(
        eod(rows), [], as_of=A0, knowledge_ts=end_of_day(A0), mode=Mode.SPLIT_ONLY
    )
    assert adjusted.schema.equals(EQ_ADJUSTED_SCHEMA)
    assert adjusted.column("security_id").to_pylist() == [7, 7, 8]
    assert column(adjusted, "close") == [100.0, 101.0, 10.0]
    assert adjusted.schema.metadata[b"as_of"] == b"2024-03-04"
    assert adjusted.schema.metadata[b"knowledge_ts"] == b"2024-03-04T18:29:00+00:00"


def test_every_price_column_is_adjusted_and_missing_values_stay_missing() -> None:
    ex = dt.date(2024, 3, 4)
    before = row(dt.date(2024, 3, 1), 7, "100.00", "98.00") | {
        "open": D("99.00"),
        "high": D("102.00"),
        "low": D("97.00"),
        "vwap": D("100.50"),
    }
    adjusted = adjust_table(
        eod([before, row(ex, 7, "50.00", "100.00")]),
        [event(7, CaType.BONUS, ex, r="0.5", m="2")],
        as_of=ex,
        knowledge_ts=end_of_day(ex),
        mode=Mode.SPLIT_ONLY,
    )
    # The previous close of the ex-date is the close of the day before, as it was.
    assert column(adjusted, "prev_close") == [49.0, 50.0]
    first = {name: adjusted.column(name)[0].as_py() for name in adjusted.column_names}
    assert (first["open"], first["high"], first["low"], first["close"]) == (49.5, 51.0, 48.5, 50.0)
    assert (first["prev_close"], first["vwap"], first["last"]) == (49.0, 50.25, None)


def test_adjusted_prices_are_not_rounded_to_the_tick() -> None:
    ex = dt.date(2024, 3, 4)
    third = factors.bonus_factors(D(2), D(1))
    adjusted = adjust_table(
        eod([row(dt.date(2024, 3, 1), 7, "100.00"), row(ex, 7, "33.40")]),
        [event(7, CaType.BONUS, ex, r=third.price, m=third.share)],
        as_of=ex,
        knowledge_ts=end_of_day(ex),
        mode=Mode.SPLIT_ONLY,
    )
    assert column(adjusted, "close")[0] == pytest.approx(33.3333333333, abs=1e-9)


# --- property: adjusted prices and total returns tell one story -------------------------

_ratio = st.sampled_from([(1, 1), (2, 1), (1, 2), (3, 2), (1, 10), (5, 1)])


@settings(max_examples=60, deadline=None)
@given(
    prices=st.lists(st.integers(min_value=100, max_value=2_000_000), min_size=3, max_size=25),
    actions=st.lists(st.tuples(st.integers(min_value=1, max_value=24), _ratio), max_size=5),
)
@pytest.mark.pitfall("P9")
def test_split_and_bonus_adjusted_returns_equal_total_returns(
    prices: list[int], actions: list[tuple[int, tuple[int, int]]]
) -> None:
    start = dt.date(2024, 1, 1)
    table = eod(closes(9, start, [str(Decimal(p) / 100) for p in prices]))
    last = start + dt.timedelta(days=len(prices) - 1)
    events = []
    for offset, (new, old) in actions:
        bonus = factors.bonus_factors(D(new), D(old))
        ex = start + dt.timedelta(days=offset)
        events.append(event(9, CaType.BONUS, ex, r=bonus.price, m=bonus.share))

    adjusted = adjust_table(
        table, events, as_of=last, knowledge_ts=end_of_day(last), mode=Mode.SPLIT_ONLY
    )
    close = column(adjusted, "close")
    returns = total_returns(PriceBook.from_table(table), events).rows

    assert column(adjusted, "cpf")[-1] == 1.0  # nothing lies after the as-of date
    for i in range(1, len(close)):
        assert close[i] / close[i - 1] - 1 == pytest.approx(returns[i].ret, rel=1e-9, abs=1e-9)
    reordered = adjust_table(
        table, events[::-1], as_of=last, knowledge_ts=end_of_day(last), mode=Mode.SPLIT_ONLY
    )
    assert column(reordered, "close") == pytest.approx(close, rel=1e-12)
