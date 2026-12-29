"""AT-10: a computation pinned to a release reproduces, and later dates do not disturb it.

The reference backtest does not exist before phase P2, so the reference computation here
is the adjustment engine (P1-10): adjusted prices and total returns read from a release.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow as pa

from bt.common.manifest import RunManifest, build_manifest
from bt.common.timeutil import UTC, FixedClock
from bt.data.adjust.engine import Event, Mode, adjust_table
from bt.data.adjust.materialise import adjusted_dataset, materialise_release
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import total_return_table, total_returns
from bt.data.corpactions.subject import CaType
from bt.data.store.canonical import write_parquet
from bt.data.store.publish import EQ_EOD, publish
from bt.data.store.release import (
    LakeReader,
    LocalReleaseCatalog,
    Release,
    ReleaseBuilder,
    new_files,
)
from tests.conftest import REPO
from tests.unit.adjust.adjust_fixtures import CONFIG, closes, end_of_day, eod, event

START = dt.date(2024, 3, 4)
CUTOFF = dt.date(2024, 3, 8)  # last date of the first release
LATER = dt.date(2024, 3, 11)
ORDER = ("security_id", "trade_date", "exchange", "series", "symbol")

FIRST = eod(
    [
        *closes(7, START, ["1000.00", "505.00", "510.00", "512.00", "498.00"]),
        *closes(8, START, ["50.00", "50.50", "49.00", "49.50", "51.00"]),
    ]
)
SECOND = eod(
    [
        *closes(7, LATER, ["250.00", "252.00", "251.00"]),
        *closes(8, LATER, ["51.50", "52.00", "50.00"]),
    ]
)
BONUS = event(7, CaType.BONUS, dt.date(2024, 3, 5), r="0.5", m="2")
DIVIDEND = event(8, CaType.DIVIDEND, dt.date(2024, 3, 6), r="0.98", cash="1")
SPLIT_LATER = event(
    7,
    CaType.SPLIT,
    LATER,
    r="0.5",
    m="2",
    published_at=dt.datetime(2024, 3, 9, 6, 0, tzinfo=UTC),  # announced after the cutoff
)


def build(
    root: Path, parent: Release | None, table: pa.Table, events: list[Event], as_of: dt.date
) -> Release:
    stamp = dt.datetime.combine(as_of, dt.time(13), tzinfo=UTC)
    with ReleaseBuilder(
        root,
        LocalReleaseCatalog(root),
        "daily",
        "a" * 40,
        parent=parent,
        clock=FixedClock(stamp),
    ) as b:
        publish(b, EQ_EOD, table)
        materialise_release(
            b,
            events,
            as_of=as_of,
            knowledge_ts=end_of_day(as_of),
            price_series=CONFIG.price_series,
        )
        return b.commit()


def reference_run(root: Path, release_id: int, run_dir: Path, events: list[Event]) -> RunManifest:
    """Adjusted prices and total returns up to CUTOFF, as known at CUTOFF, from one release."""
    eq_eod = LakeReader(root).load("eq_eod", release_id, end=CUTOFF, sort_by=ORDER)
    known = end_of_day(CUTOFF)
    adjusted = adjust_table(eq_eod, events, as_of=CUTOFF, knowledge_ts=known, mode=Mode.SPLIT_DIV)
    usable = [e for e in events if e.published_at <= known]
    book = PriceBook.from_table(eq_eod, series=CONFIG.price_series)
    returns = total_return_table(total_returns(book, usable).rows)
    outputs = [run_dir / "adjusted.parquet", run_dir / "total_return.parquet"]
    write_parquet(adjusted, outputs[0])
    write_parquet(returns, outputs[1])
    return build_manifest(
        run_kind="reference",
        repo=REPO,
        config_hash="0" * 64,
        release_id=str(release_id),
        seeds={},
        params={"end": CUTOFF.isoformat()},
        run_dir=run_dir,
        output_files=outputs,
    )


def test_at10_the_same_release_gives_the_same_output_hashes(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    release = build(lake, None, FIRST, [BONUS, DIVIDEND], CUTOFF)
    one = reference_run(lake, release.release_id, tmp_path / "run1", [BONUS, DIVIDEND])
    two = reference_run(lake, release.release_id, tmp_path / "run2", [BONUS, DIVIDEND])
    assert one.outputs == two.outputs
    assert len(one.outputs) == 2
    assert one.to_bytes() == two.to_bytes()
    assert one.release_id == "1"


def test_at10_a_later_release_that_only_adds_dates_leaves_the_overlap_identical(
    tmp_path: Path,
) -> None:
    lake = tmp_path / "lake"
    first = build(lake, None, FIRST, [BONUS, DIVIDEND], CUTOFF)
    events = [BONUS, DIVIDEND, SPLIT_LATER]
    second = build(lake, first, SECOND, events, dt.date(2024, 3, 13))
    reader = LakeReader(lake)

    # the canonical files of the first release are in the second by reference
    assert set(first.dataset("eq_eod")) < set(second.dataset("eq_eod"))
    assert [f.dataset for f in new_files(second, first)] == [
        "eq_adjusted_split_div",
        "eq_adjusted_split_only",
        "eq_eod",
        "total_return",
    ]
    assert reader.load("eq_eod", 2, end=CUTOFF, sort_by=ORDER).equals(
        reader.load("eq_eod", 1, sort_by=ORDER)
    )

    # the reference computation over the overlapping window gives the same hashes
    old = reference_run(lake, 1, tmp_path / "old", [BONUS, DIVIDEND])
    new = reference_run(lake, 2, tmp_path / "new", events)
    assert old.outputs == new.outputs
    assert (old.release_id, new.release_id) == ("1", "2")

    # and the total returns each release stores agree on the overlap
    order = ("exchange", "security_id", "trade_date")
    stored_old = reader.load("total_return", 1, sort_by=order)
    stored_new = reader.load("total_return", 2, end=CUTOFF, sort_by=order)
    assert stored_old.num_rows == 10
    assert stored_new.equals(stored_old)
    assert reader.load("total_return", 2).num_rows == 16


def test_each_release_holds_one_set_of_derived_files_and_old_ones_stay_readable(
    tmp_path: Path,
) -> None:
    lake = tmp_path / "lake"
    first = build(lake, None, FIRST, [BONUS, DIVIDEND], CUTOFF)
    second = build(lake, first, SECOND, [BONUS, DIVIDEND, SPLIT_LATER], dt.date(2024, 3, 13))
    assert [f.path for f in first.files if f.dataset.startswith("eq_adjusted")] == [
        "derived/eq_adjusted/as_of=20240308/release=1/split_div.parquet",
        "derived/eq_adjusted/as_of=20240308/release=1/split_only.parquet",
    ]
    assert [f.path for f in second.files if f.dataset.startswith("eq_adjusted")] == [
        "derived/eq_adjusted/as_of=20240313/release=2/split_div.parquet",
        "derived/eq_adjusted/as_of=20240313/release=2/split_only.parquet",
    ]
    assert [f.path for f in second.dataset("total_return")] == [
        "derived/total_return/release=2/total_return.parquet"
    ]
    reader = LakeReader(lake)
    assert reader.verify(1) == 4
    assert reader.verify(2) == 5
    # the later split changes the adjusted history, only in the release that knows it
    name = adjusted_dataset(Mode.SPLIT_ONLY)
    then = reader.load(name, 1, end=START).to_pylist()
    now = reader.load(name, 2, end=START).to_pylist()
    assert (len(then), len(now)) == (2, 2)  # one mode: one row per security
    close_then = next(r["close"] for r in then if r["security_id"] == 7)
    close_now = next(r["close"] for r in now if r["security_id"] == 7)
    assert close_then == 500.0  # 1000 before a 1:1 bonus
    assert close_now == 250.0  # and before the 1:2 split the second release knows


def test_a_failed_build_leaves_no_derived_file(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    with ReleaseBuilder(lake, LocalReleaseCatalog(lake), "adhoc", "a" * 40) as b:
        publish(b, EQ_EOD, FIRST)
        materialise_release(b, [BONUS], as_of=CUTOFF, knowledge_ts=end_of_day(CUTOFF))
        assert len(list(lake.rglob("*.parquet"))) == 4
    assert list(lake.rglob("*.parquet")) == []
