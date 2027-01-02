"""Publishing canonical rows into a release: new, unchanged and revised rows (P1-19, AT-11)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow as pa
import pytest

from bt.common.timeutil import UTC, FixedClock
from bt.data.store.canonical import FO_EOD_SCHEMA
from bt.data.store.publish import EQ_EOD, FO_EOD, Revision, compact, publish
from bt.data.store.release import (
    LakeReader,
    LocalReleaseCatalog,
    Release,
    ReleaseBuilder,
    ReleaseError,
    new_files,
)
from tests.unit.adjust.adjust_fixtures import INGESTED, D, eod, row

NOW = dt.datetime(2024, 3, 8, 13, 0, tzinfo=UTC)
DAY1, DAY2, DAY3 = dt.date(2024, 3, 4), dt.date(2024, 3, 5), dt.date(2024, 3, 6)
ORDER = ("security_id", "trade_date", "series")


def builder(root: Path, parent: Release | None = None) -> ReleaseBuilder:
    return ReleaseBuilder(
        root, LocalReleaseCatalog(root), "daily", "a" * 40, parent=parent, clock=FixedClock(NOW)
    )


def session(day: dt.date, prices: dict[int, str], **options: object) -> pa.Table:
    return eod([row(day, sid, price, **options) for sid, price in prices.items()])  # type: ignore[arg-type]


def release_of(root: Path, parent: Release | None, *tables: pa.Table) -> Release:
    with builder(root, parent) as b:
        for table in tables:
            publish(b, EQ_EOD, table)
        return b.commit()


def reread(table: pa.Table) -> pa.Table:
    """The same rows as a later run would build them: other document, later read time."""
    later = pa.array([INGESTED + dt.timedelta(days=1)] * table.num_rows, table.schema.types[-1])
    doc = pa.array([99] * table.num_rows, pa.int64())
    out = table.set_column(table.schema.get_field_index("ingested_at"), "ingested_at", later)
    out = out.set_column(out.schema.get_field_index("source_doc_id"), "source_doc_id", doc)
    return out.cast(table.schema)


def test_rows_go_to_one_file_per_exchange_and_year(tmp_path: Path) -> None:
    table = eod(
        [
            row(dt.date(2023, 12, 29), 7, "99.00"),
            row(DAY1, 8, "50.00"),
            row(DAY1, 7, "100.00"),
            row(DAY1, 7, "100.10", exchange="BSE"),
        ]
    )
    with builder(tmp_path) as b:
        report = publish(b, EQ_EOD, table)
        release = b.commit()
    assert (report.added, report.unchanged, report.changed) == (4, 0, 0)
    assert [f.path for f in release.files] == [
        "canonical/eq_eod/exchange=BSE/year=2024/part-1-0.parquet",
        "canonical/eq_eod/exchange=NSE/year=2023/part-1-0.parquet",
        "canonical/eq_eod/exchange=NSE/year=2024/part-1-0.parquet",
    ]
    assert sorted(report.files) == list(release.files)
    nse_2024 = LakeReader(tmp_path).read_files([release.files[2]])
    assert nse_2024.column("security_id").to_pylist() == [7, 8]  # sorted, whatever the input


def test_at11_re_ingesting_a_published_session_adds_no_row_and_no_file(tmp_path: Path) -> None:
    day1 = session(DAY1, {7: "100.00", 8: "50.00"})
    first = release_of(tmp_path, None, day1)
    files_before = sorted(tmp_path.rglob("*.parquet"))
    with builder(tmp_path, first) as b:
        again = publish(b, EQ_EOD, reread(day1))
        assert (again.added, again.unchanged, again.changed, again.files) == (0, 2, 0, [])
        assert not b.changed
        second = b.commit()
    assert new_files(second, first) == []
    assert second.files == first.files
    assert sorted(tmp_path.rglob("*.parquet")) == files_before
    # the rows keep the provenance of the first ingest
    kept = LakeReader(tmp_path).load("eq_eod", second.release_id)
    assert kept.column("source_doc_id").to_pylist() == [None, None]


def test_a_new_session_is_appended_as_a_new_file(tmp_path: Path) -> None:
    first = release_of(tmp_path, None, session(DAY1, {7: "100.00", 8: "50.00"}))
    with builder(tmp_path, first) as b:
        # a file that repeats day 1 and brings day 2: only day 2 is written
        both = pa.concat_tables(
            [reread(session(DAY1, {7: "100.00", 8: "50.00"})), session(DAY2, {7: "101.00"})]
        )
        report = publish(b, EQ_EOD, both)
        second = b.commit()
    assert (report.added, report.unchanged, report.changed) == (1, 2, 0)
    (added,) = new_files(second, first)
    assert (added.rows, added.min_date, added.max_date) == (1, DAY2, DAY2)
    reader = LakeReader(tmp_path)
    assert reader.load("eq_eod", 2, sort_by=ORDER).column("close").to_pylist() == [
        D("100.00"),
        D("101.00"),
        D("50.00"),
    ]
    assert reader.load("eq_eod", 2, end=DAY1, sort_by=ORDER).equals(
        reader.load("eq_eod", 1, sort_by=ORDER)
    )


def test_a_revised_row_rewrites_its_partition_and_old_releases_keep_reading_the_old_value(
    tmp_path: Path,
) -> None:
    first = release_of(tmp_path, None, session(DAY1, {7: "100.00", 8: "50.00"}))
    second = release_of(tmp_path, first, session(DAY2, {7: "101.00", 8: "51.00"}))
    reissued = pa.concat_tables([session(DAY1, {7: "100.00", 8: "50.50"}), session(DAY3, {7: "9"})])
    with builder(tmp_path, second) as b:
        report = publish(b, EQ_EOD, reissued)
        third = b.commit()
    assert (report.added, report.unchanged) == (1, 1)
    (revision,) = report.revisions
    assert revision == Revision(
        "eq_eod",
        (DAY1, "NSE", "S8", "EQ"),
        ("open", "high", "low", "close", "prev_close", "turnover_inr"),
    )
    assert len(third.files) == 1  # the partition is one file again
    assert third.files[0].rows == 5
    reader = LakeReader(tmp_path)

    def close_of_8_on_day1(release_id: int) -> list[object]:
        table = reader.load("eq_eod", release_id, start=DAY1, end=DAY1, sort_by=ORDER)
        return table.column("close").to_pylist()[1:]

    assert close_of_8_on_day1(2) == [D("50.00")]
    assert close_of_8_on_day1(3) == [D("50.50")]
    assert reader.verify(1) == 1
    assert reader.verify(2) == 2
    assert reader.load("eq_eod", 3, sort_by=ORDER).column("security_id").to_pylist() == [
        7,
        7,
        7,
        8,
        8,
    ]


def test_only_the_file_with_the_day_is_written_again(tmp_path: Path) -> None:
    release = None
    for day, price in ((DAY1, "100.00"), (DAY2, "101.00"), (DAY3, "102.00")):
        release = release_of(tmp_path, release, session(day, {7: price, 8: "50.00"}))
    assert release is not None
    corrected = release_of(tmp_path, release, session(DAY2, {7: "101.50", 8: "50.00"}))
    (new,) = new_files(corrected, release)
    assert (new.min_date, new.max_date, new.rows) == (DAY2, DAY2, 2)
    assert set(corrected.files) - {new} == {f for f in release.files if f.min_date != DAY2}
    closes = LakeReader(tmp_path).load("eq_eod", corrected.release_id, sort_by=ORDER)
    assert closes.column("close").to_pylist()[:3] == [D("100.00"), D("101.50"), D("102.00")]


def test_a_value_where_there_was_none_is_no_revision(tmp_path: Path) -> None:
    first = release_of(tmp_path, None, session(DAY1, {7: "100.00", 8: "50.00", 9: "20.00"}))

    def later(close: str, delivered: int | None) -> dict[str, object]:
        return row(DAY1, 8, close) | {"deliv_qty": delivered}

    for close, delivered, filled in (("50.00", 400, 1), ("50.50", 400, 0), ("50.00", None, 0)):
        with builder(tmp_path, first) as b:
            table = eod([row(DAY1, 7, "100.00"), later(close, delivered), row(DAY1, 9, "20.00")])
            report = publish(b, EQ_EOD, table, whole_days=True)
            release = b.commit()
        assert report.filled == filled
        assert [one.key[2] for one in report.revisions] == ["S8"] * (close == "50.50")
        assert report.unchanged == 3 - filled - report.changed
        table = LakeReader(tmp_path).load("eq_eod", release.release_id, sort_by=ORDER)
        assert table.column("deliv_qty").to_pylist() == [None, delivered, None]
        assert table.column("close").to_pylist() == [D("100.00"), D(close), D("20.00")]
    # The value that is lost again is one.
    with builder(tmp_path, release_of(tmp_path, first, eod([later("50.00", 400)]))) as b:
        (lost,) = publish(b, EQ_EOD, eod([later("50.00", None)])).revisions
    assert (lost.columns, lost.filled) == (("deliv_qty",), False)


def test_a_row_that_the_source_took_back_goes_when_the_days_are_whole(tmp_path: Path) -> None:
    before = release_of(
        tmp_path,
        None,
        session(DAY1, {7: "100.00", 8: "50.00"}),
        session(DAY2, {7: "101.00", 8: "51.00", 9: "10.00"}),
    )
    again = session(DAY2, {7: "101.00", 8: "51.50"})
    with builder(tmp_path, before) as b:
        report = publish(b, EQ_EOD, again)
        assert (report.changed, report.unchanged) == (1, 1)
    with builder(tmp_path, before) as b:
        report = publish(b, EQ_EOD, again, whole_days=True)
        after = b.commit()
    changed, gone = report.revisions
    assert (changed.key[2], changed.gone) == ("S8", False)
    assert (gone.key[2], gone.gone) == ("S9", True)
    assert gone.key[0] == DAY2
    assert "close" in gone.columns
    assert not {*gone.columns} & {"symbol", "ingested_at"}
    assert (report.added, report.unchanged) == (0, 1)
    rows = LakeReader(tmp_path).load("eq_eod", after.release_id, sort_by=ORDER)
    held = [(r["trade_date"], r["security_id"], str(r["close"])) for r in rows.to_pylist()]
    assert held == [
        (DAY1, 7, "100.0000"), (DAY2, 7, "101.0000"), (DAY1, 8, "50.0000"), (DAY2, 8, "51.5000")
    ]  # fmt: skip
    assert LakeReader(tmp_path).load("eq_eod", before.release_id).num_rows == 5
    # The same once more is nothing new, and another day says nothing about this one.
    with builder(tmp_path, after) as b:
        assert publish(b, EQ_EOD, reread(again), whole_days=True).revisions == []
        assert publish(b, EQ_EOD, session(DAY3, {7: "1.00"}), whole_days=True).revisions == []


def test_compact_makes_one_file_with_the_same_rows(tmp_path: Path) -> None:
    first = release_of(tmp_path, None, session(DAY1, {7: "100.00", 8: "50.00"}))
    second = release_of(tmp_path, first, session(DAY2, {7: "101.00", 8: "51.00"}))
    partition = {"exchange": "NSE", "year": 2024}
    with builder(tmp_path, second) as b:
        assert compact(b, EQ_EOD, {"exchange": "BSE", "year": 2024}) is None
        merged = compact(b, EQ_EOD, partition)
        assert compact(b, EQ_EOD, partition) is None  # already one file
        third = b.commit()
    assert merged is not None
    assert third.files == (merged,)
    reader = LakeReader(tmp_path)
    assert reader.load("eq_eod", 3, sort_by=ORDER).equals(reader.load("eq_eod", 2, sort_by=ORDER))
    # compacting is repeatable: the same rows always give the same bytes
    with builder(tmp_path, second) as b:
        twin = compact(b, EQ_EOD, partition)
    assert twin is not None
    assert twin.sha256 == merged.sha256


def test_many_small_files_become_one_when_the_next_row_comes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("bt.data.store.publish.MOST_FILES", 2)
    first = release_of(tmp_path, None, session(DAY1, {7: "100.00"}))
    second = release_of(tmp_path, first, session(DAY2, {7: "101.00"}))
    assert len(second.files) == 2
    assert release_of(tmp_path, second, session(DAY2, {7: "101.00"})).files == second.files
    third = release_of(tmp_path, second, session(DAY3, {7: "102.00", 8: "50.00"}))
    assert [f.rows for f in third.files] == [4]
    reader = LakeReader(tmp_path)
    assert reader.load("eq_eod", third.release_id, sort_by=ORDER).select(
        ["trade_date", "security_id", "close"]
    ).to_pylist() == [
        {"trade_date": day, "security_id": sid, "close": D(close)}
        for sid, day, close in (
            (7, DAY1, "100.00"), (7, DAY2, "101.00"), (7, DAY3, "102.00"), (8, DAY3, "50.00")
        )
    ]  # fmt: skip


def test_publish_refuses_a_wrong_schema_or_a_repeated_key(tmp_path: Path) -> None:
    with builder(tmp_path) as b:
        with pytest.raises(ReleaseError, match="canonical schema"):
            publish(b, EQ_EOD, session(DAY1, {7: "100.00"}).drop_columns(["vwap"]))
        twice = eod([row(DAY1, 7, "100.00"), row(DAY1, 7, "100.50")])
        with pytest.raises(ReleaseError, match="share one key"):
            publish(b, EQ_EOD, twice)
        # two series of one symbol on one day are two rows
        report = publish(b, EQ_EOD, eod([row(DAY1, 7, "100.00"), row(DAY1, 7, "1", series="BL")]))
    assert report.added == 2


def test_files_with_an_older_schema_are_not_merged_silently(tmp_path: Path) -> None:
    old_schema = session(DAY1, {7: "100.00"}).drop_columns(["vwap"])
    with builder(tmp_path) as b:
        b.add("eq_eod", {"exchange": "NSE", "year": 2024}, old_schema)
        first = b.commit()
    with builder(tmp_path, first) as b, pytest.raises(ReleaseError, match="older schema"):
        publish(b, EQ_EOD, session(DAY2, {7: "101.00"}))


def fo_row(day: dt.date, contract_id: int, settle: str) -> dict[str, object]:
    price = D(settle)
    return {
        "trade_date": day,
        "exchange": "NSE",
        "contract_id": contract_id,
        "underlying_security_id": None,
        "underlying_symbol": "NIFTY",
        "instrument_type": "IDF",
        "expiry_date": dt.date(2024, 4, 25),
        "strike": None,
        "option_type": None,
        "open": price,
        "high": price,
        "low": price,
        "close": price,
        "settle_price": price,
        "underlying_price": None,
        "contracts": 10,
        "quantity": 500,
        "lot_size": 50,
        "turnover_inr": D("1.00"),
        "oi": 100,
        "oi_change": 0,
        "exch_token": None,
        "source_format": "TEST",
        "source_doc_id": None,
        "published_at": None,
        "ingested_at": INGESTED,
    }


def test_fo_eod_is_partitioned_by_month_and_keyed_by_contract(tmp_path: Path) -> None:
    table = pa.Table.from_pylist(
        [
            fo_row(DAY1, 1, "22000"),
            fo_row(DAY1, 2, "22100"),
            fo_row(dt.date(2024, 4, 1), 1, "22500"),
        ],
        schema=FO_EOD_SCHEMA,
    )
    with builder(tmp_path) as b:
        report = publish(b, FO_EOD, table)
        first = b.commit()
    assert report.added == 3
    assert [f.path for f in first.files] == [
        "canonical/fo_eod/exchange=NSE/year=2024/month=03/part-1-0.parquet",
        "canonical/fo_eod/exchange=NSE/year=2024/month=04/part-1-0.parquet",
    ]
    changed = pa.Table.from_pylist([fo_row(DAY1, 2, "22150")], schema=FO_EOD_SCHEMA)
    with builder(tmp_path, first) as b:
        report = publish(b, FO_EOD, changed)
    assert [r.key for r in report.revisions] == [(DAY1, "NSE", 2)]


def test_a_row_without_a_partition_value_is_refused(tmp_path: Path) -> None:
    loose = pa.schema([f.with_nullable(True) for f in EQ_EOD.schema])
    table = session(DAY1, {7: "100.00"}).cast(loose)
    blank = table.set_column(1, "exchange", pa.array([None], pa.string()))
    spec = type(EQ_EOD)(
        name="eq_eod",
        schema=loose,
        key=EQ_EOD.key,
        partition_by=EQ_EOD.partition_by,
        sort_by=EQ_EOD.sort_by,
    )
    with builder(tmp_path) as b, pytest.raises(ReleaseError, match="has no exchange"):
        publish(b, spec, blank)
