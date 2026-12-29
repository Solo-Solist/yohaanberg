"""P1-07: contract-master planning rules (pure, no database)."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.common.calendars import Cycle
from bt.common.timeutil import UTC
from bt.data.master.fo_contract import (
    Contract,
    DayPlan,
    FoContractError,
    LotHistoryConflictError,
    LotPoint,
    classify_expiries,
    observe_lot,
    plan_day,
)
from bt.data.parsers.fo_bhavcopy import (
    ContractKey,
    FoEodRow,
    FoFormat,
    parse_fo_legacy,
    parse_fo_udiff,
)
from bt.data.store.canonical import FO_EOD_SCHEMA, fo_eod_table, write_parquet
from tests.unit.data.fo_fixtures import (
    BEFORE_REVISION,
    FIRST_NEW_SESSION,
    INSTRUMENT_TYPES,
    MONTHLY_DEC,
    MONTHLY_FEB,
    MONTHLY_JAN,
    MONTHLY_NOV,
    QUARTERLY_MAR,
    REVISION_DAY,
    WEEKLY_NEW,
    WEEKLY_OLD,
    FoTruth,
    fo_legacy_csv,
    fo_udiff_csv,
    future,
    nifty_day,
    option,
)

D1, D2, D3, D4 = (dt.date(2024, 12, d) for d in (2, 3, 4, 5))


def rows_for(day: dt.date, truths: list[FoTruth], *, legacy: bool = False) -> list[FoEodRow]:
    if legacy:
        return list(parse_fo_legacy(fo_legacy_csv(day, truths).encode(), day).rows)
    result = parse_fo_udiff(
        fo_udiff_csv(day, truths).encode(),
        day,
        instrument_types=INSTRUMENT_TYPES,
        volume_unit="quantity",
    )
    return list(result.rows)


class MemoryMaster:
    """Applies plans to a dict the way ``FoContractMaster`` applies them to Postgres."""

    def __init__(self) -> None:
        self.contracts: dict[ContractKey, Contract] = {}
        self._next_id = 1

    def ingest(self, day: dt.date, rows: list[FoEodRow]) -> DayPlan:
        plan = plan_day(self.contracts, rows, day)
        for new in plan.new:
            lots = () if new.lot_size is None else ((day, new.lot_size),)
            self.contracts[new.key] = Contract(self._next_id, "NSE", new.key, day, day, lots)
            self._next_id += 1
        by_id = {c.contract_id: c for c in self.contracts.values()}
        for contract_id in plan.extend:
            c = by_id[contract_id]
            by_id[contract_id] = self.contracts[c.key] = replace(
                c,
                first_trade_date=min(c.first_trade_date, day),
                last_trade_date=max(c.last_trade_date, day),
            )
        for update in plan.lot_updates:
            c = by_id[update.contract_id]
            self.contracts[c.key] = replace(c, lots=update.lots)
        return plan


# --- lot history -----------------------------------------------------------------------


def test_first_observation_starts_the_history() -> None:
    assert observe_lot((), None, D1, 25) == ((D1, 25),)


def test_same_lot_changes_nothing() -> None:
    lots = ((D1, 25),)
    assert observe_lot(lots, D1, D2, 25) is not None
    assert observe_lot(lots, D1, D2, 25) == lots


def test_a_new_lot_in_date_order_adds_a_change_point() -> None:
    assert observe_lot(((D1, 25),), D2, D3, 75) == ((D1, 25), (D3, 75))


def test_reingesting_the_last_day_corrects_its_point() -> None:
    lots = ((D1, 25), (D3, 75))
    assert observe_lot(lots, D3, D3, 25) == ((D1, 25),)
    assert observe_lot(lots, D3, D3, 50) == ((D1, 25), (D3, 50))


def test_an_earlier_session_extends_the_history_backwards() -> None:
    assert observe_lot(((D3, 75),), D4, D1, 75) == ((D1, 75),)
    assert observe_lot(((D3, 75),), D4, D1, 25) == ((D1, 25), (D3, 75))


def test_a_late_session_that_agrees_changes_nothing() -> None:
    lots = ((D1, 25), (D4, 75))
    assert observe_lot(lots, D4, D2, 25) == lots


def test_a_late_session_that_contradicts_the_history_is_refused() -> None:
    with pytest.raises(LotHistoryConflictError, match="contradicts lot 25"):
        observe_lot(((D1, 25), (D4, 75)), D4, D2, 75)


@pytest.mark.parametrize("lot", [0, -25])
def test_lot_must_be_positive(lot: int) -> None:
    with pytest.raises(FoContractError):
        observe_lot((), None, D1, lot)


@given(
    st.lists(st.sampled_from([25, 50, 75]), min_size=1, max_size=30),
    st.integers(min_value=1, max_value=5),
)
def test_in_date_order_the_history_is_the_run_starts(lots: list[int], step: int) -> None:
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i * step) for i in range(len(lots))]
    history: tuple[LotPoint, ...] = ()
    last: dt.date | None = None
    for day, lot in zip(days, lots, strict=True):
        history = observe_lot(history, last, day, lot)
        last = day
    expected = [
        (day, lot)
        for i, (day, lot) in enumerate(zip(days, lots, strict=True))
        if i == 0 or lots[i - 1] != lot
    ]
    assert list(history) == expected
    contract = Contract(1, "NSE", ("X", "FUTSTK", days[-1], None, None), days[0], days[-1], history)
    for day, lot in zip(days, lots, strict=True):
        assert contract.lot_on(day) == lot
    assert contract.lot_on(days[0] - dt.timedelta(days=1)) is None


# --- planning one session --------------------------------------------------------------


def test_first_session_creates_every_contract() -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    plan = plan_day({}, rows, BEFORE_REVISION)
    assert len(plan.new) == len(rows)
    assert not plan.extend
    assert not plan.lot_updates
    assert plan.unchanged == 0
    assert {n.lot_size for n in plan.new} == {25}


def test_reingesting_a_session_changes_nothing() -> None:
    master = MemoryMaster()
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    master.ingest(BEFORE_REVISION, rows)
    again = master.ingest(BEFORE_REVISION, rows)
    assert not again.new
    assert not again.extend
    assert not again.lot_updates
    assert again.unchanged == len(rows)


def test_next_session_extends_and_adds_new_listings() -> None:
    master = MemoryMaster()
    master.ingest(BEFORE_REVISION, rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION)))
    before = dict(master.contracts)
    plan = master.ingest(
        FIRST_NEW_SESSION, rows_for(FIRST_NEW_SESSION, nifty_day(FIRST_NEW_SESSION))
    )
    assert {n.key[2] for n in plan.new} == {WEEKLY_NEW, MONTHLY_FEB}
    assert len(plan.extend) == len(before)
    assert not plan.lot_updates
    for key, contract in before.items():
        now = master.contracts[key]
        assert now.contract_id == contract.contract_id
        assert (now.first_trade_date, now.last_trade_date) == (BEFORE_REVISION, FIRST_NEW_SESSION)


def test_a_row_of_another_day_is_refused() -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    with pytest.raises(FoContractError, match="in the plan for"):
        plan_day({}, rows, FIRST_NEW_SESSION)


def test_a_contract_listed_twice_is_refused() -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    with pytest.raises(FoContractError, match="listed twice"):
        plan_day({}, [*rows, rows[0]], BEFORE_REVISION)


def test_token_reused_after_expiry_is_a_different_contract() -> None:
    # AT-13: the July future expires, its token is handed to the October future.
    july, october = dt.date(2024, 7, 25), dt.date(2024, 10, 31)
    master = MemoryMaster()
    first_day, later_day = dt.date(2024, 7, 24), dt.date(2024, 8, 1)
    master.ingest(first_day, rows_for(first_day, [future("NIFTY", july, 25, token=35001)]))
    master.ingest(later_day, rows_for(later_day, [future("NIFTY", october, 25, token=35001)]))
    assert len(master.contracts) == 2
    assert len({c.contract_id for c in master.contracts.values()}) == 2
    old = master.contracts[("NIFTY", "FUTIDX", july, None, None)]
    assert old.last_trade_date == first_day


def test_legacy_rows_carry_no_lot_and_udiff_fills_it_in() -> None:
    expiry = dt.date(2024, 7, 25)
    truths = [
        future("NIFTY", expiry, 25, token=1),
        option("NIFTY", expiry, "24000", "CE", 25, token=2),
    ]
    friday, monday = dt.date(2024, 7, 5), dt.date(2024, 7, 8)
    master = MemoryMaster()
    master.ingest(friday, rows_for(friday, truths, legacy=True))
    assert all(c.lots == () for c in master.contracts.values())
    ids = {key: c.contract_id for key, c in master.contracts.items()}
    plan = master.ingest(monday, rows_for(monday, truths))
    assert not plan.new
    assert len(plan.lot_updates) == 2
    for key, contract in master.contracts.items():
        assert contract.contract_id == ids[key]  # same contract across the format switch
        assert contract.lots == ((monday, 25),)
        assert contract.lot_on(friday) is None


# --- the November 2024 revision through the master (P1-07 acceptance) ------------------


def test_nifty_revision_lot_history_per_contract() -> None:
    master = MemoryMaster()
    after = dt.date(2024, 12, 27)
    for day in (BEFORE_REVISION, FIRST_NEW_SESSION, REVISION_DAY, after):
        master.ingest(day, rows_for(day, nifty_day(day)))

    def lots(expiry: dt.date) -> set[tuple[LotPoint, ...]]:
        return {c.lots for key, c in master.contracts.items() if key[2] == expiry}

    # Contracts listed before the revision keep 25 to expiry.
    for expiry in (MONTHLY_NOV, WEEKLY_OLD, MONTHLY_DEC, MONTHLY_JAN):
        assert lots(expiry) == {((BEFORE_REVISION, 25),)}
    # Contracts introduced from 2024-11-21 are listed at 75.
    for expiry in (WEEKLY_NEW, MONTHLY_FEB):
        assert lots(expiry) == {((FIRST_NEW_SESSION, 75),)}
    # The far quarterly changes lot while listed, and stays one contract.
    assert lots(QUARTERLY_MAR) == {((BEFORE_REVISION, 25), (after, 75))}
    march_future = master.contracts[("NIFTY", "FUTIDX", QUARTERLY_MAR, None, None)]
    assert march_future.lot_on(REVISION_DAY) == 25
    assert march_future.lot_on(after) == 75
    assert (march_future.first_trade_date, march_future.last_trade_date) == (BEFORE_REVISION, after)


# --- expiry classification -------------------------------------------------------------


def test_expiries_with_futures_are_monthly_the_rest_weekly() -> None:
    pairs = [
        ("FUTIDX", MONTHLY_NOV), ("OPTIDX", MONTHLY_NOV), ("OPTIDX", WEEKLY_OLD),
        ("FUTIDX", MONTHLY_DEC), ("OPTIDX", MONTHLY_DEC), ("OPTIDX", WEEKLY_NEW),
        ("FUTIDX", MONTHLY_JAN), ("OPTIDX", MONTHLY_JAN),
    ]  # fmt: skip
    assert classify_expiries(pairs) == (
        (MONTHLY_NOV, Cycle.MONTHLY),
        (WEEKLY_OLD, Cycle.WEEKLY),
        (MONTHLY_DEC, Cycle.MONTHLY),
        (WEEKLY_NEW, Cycle.WEEKLY),
        (MONTHLY_JAN, Cycle.MONTHLY),
    )


def test_options_only_month_takes_its_last_expiry_as_monthly() -> None:
    # Far index options list expiries that have no future yet.
    first, last = dt.date(2025, 6, 19), dt.date(2025, 6, 26)
    assert classify_expiries([("OPTIDX", first), ("OPTIDX", last)]) == (
        (first, Cycle.WEEKLY),
        (last, Cycle.MONTHLY),
    )


def test_holiday_shifted_monthly_is_still_monthly() -> None:
    # A monthly expiry moved off the last Thursday still carries the future.
    shifted = dt.date(2024, 7, 24)
    assert classify_expiries([("FUTIDX", shifted), ("OPTIDX", dt.date(2024, 7, 31))]) == (
        (shifted, Cycle.MONTHLY),
        (dt.date(2024, 7, 31), Cycle.WEEKLY),
    )


# --- canonical fo_eod ------------------------------------------------------------------


def test_fo_eod_table_round_trips_through_parquet(tmp_path: Path) -> None:
    day = FIRST_NEW_SESSION
    rows = rows_for(day, nifty_day(day))
    master = MemoryMaster()
    master.ingest(day, rows)
    ids = {key: c.contract_id for key, c in master.contracts.items()}
    stamp = dt.datetime(2024, 11, 21, 13, 0, tzinfo=UTC)
    table = fo_eod_table(
        rows, ids, source_format=FoFormat.UDIFF, source_doc_id=7, published_at=stamp,
        ingested_at=stamp,
    )  # fmt: skip
    assert table.schema.equals(FO_EOD_SCHEMA)
    assert table.num_rows == len(rows)
    path = tmp_path / "fo_eod" / "part-0.parquet"
    write_parquet(table, path)
    back = pq.read_table(path)
    assert back.schema.equals(FO_EOD_SCHEMA)
    records = back.to_pylist()
    assert [r["contract_id"] for r in records] == sorted(ids.values())
    by_id = {r["contract_id"]: r for r in records}
    for row in rows:
        record = by_id[ids[row.key]]
        assert record["settle_price"] == row.settle_price
        assert record["strike"] == row.strike
        assert (record["oi"], record["oi_change"]) == (row.oi, row.oi_change)
        assert record["lot_size"] == row.lot_size
        assert record["turnover_inr"] == row.turnover_inr
        assert record["underlying_security_id"] is None


def test_fo_eod_table_refuses_rows_without_a_contract_id() -> None:
    rows = rows_for(BEFORE_REVISION, nifty_day(BEFORE_REVISION))
    stamp = dt.datetime(2024, 11, 19, 13, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="without a contract_id"):
        fo_eod_table(
            rows, {}, source_format=FoFormat.UDIFF, source_doc_id=None, published_at=None,
            ingested_at=stamp,
        )  # fmt: skip
