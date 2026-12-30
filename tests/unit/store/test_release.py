"""Release manifests, the builder and the reader (P1-19)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pyarrow as pa
import pytest

from bt.common.hashing import sha256_file, sha256_hex
from bt.common.timeutil import UTC, FixedClock
from bt.data.store.release import (
    LakeReader,
    LocalReleaseCatalog,
    Release,
    ReleaseBuilder,
    ReleaseError,
    ReleaseFile,
    ReleaseIntegrityError,
    latest_release,
    list_releases,
    manifest_path,
    new_files,
    partition_dir,
    read_release,
)
from tests.unit.adjust.adjust_fixtures import closes, eod

NOW = dt.datetime(2024, 3, 8, 13, 0, tzinfo=UTC)
SHA = "a" * 40
MARCH, APRIL = dt.date(2024, 3, 4), dt.date(2024, 4, 1)
NSE_2024 = {"exchange": "NSE", "year": 2024}


def builder(root: Path, parent: Release | None = None, **options: object) -> ReleaseBuilder:
    values: dict[str, object] = {"kind": "daily", "code_sha": SHA, "clock": FixedClock(NOW)}
    values.update(options)
    return ReleaseBuilder(root, LocalReleaseCatalog(root), parent=parent, **values)  # type: ignore[arg-type]


def march(security_id: int = 7) -> pa.Table:
    return eod(closes(security_id, MARCH, ["100.00", "101.00", "102.00"]))


def first_release(root: Path) -> Release:
    with builder(root) as b:
        b.add("eq_eod", NSE_2024, march())
        return b.commit()


def test_a_release_lists_each_file_with_hash_rows_and_date_span(tmp_path: Path) -> None:
    release = first_release(tmp_path)
    (file,) = release.files
    assert file.path == "canonical/eq_eod/exchange=NSE/year=2024/part-1-0.parquet"
    assert file.sha256 == sha256_file(tmp_path / file.path)
    assert (file.rows, file.min_date, file.max_date) == (3, MARCH, dt.date(2024, 3, 6))
    assert (release.release_id, release.kind, release.code_sha) == (1, "daily", SHA)
    assert (release.parent_id, release.created_at, release.datasets) == (None, NOW, ("eq_eod",))


def test_the_manifest_in_the_lake_is_the_release_and_its_hash_identifies_it(
    tmp_path: Path,
) -> None:
    release = first_release(tmp_path)
    stored = manifest_path(tmp_path, 1).read_bytes()
    assert manifest_path(tmp_path, 1).name == "00000001.json"
    assert stored == release.to_bytes()
    assert release.manifest_sha256 == sha256_hex(stored)
    assert read_release(tmp_path, 1) == release
    assert latest_release(tmp_path) == release
    assert not list(tmp_path.glob("releases/*.tmp"))


def test_a_child_release_refers_to_its_parents_files_and_adds_its_own(tmp_path: Path) -> None:
    parent = first_release(tmp_path)
    before = {p: sha256_file(p) for p in tmp_path.rglob("*.parquet")}
    with builder(tmp_path, parent) as b:
        added = b.add("eq_eod", NSE_2024, eod(closes(7, APRIL, ["110.00"])))
        child = b.commit()
    assert added is not None
    assert added.path.endswith("part-2-0.parquet")
    assert child.parent_id == 1
    assert set(parent.files) < set(child.files)
    assert new_files(child, parent) == [added]
    assert new_files(parent, None) == list(parent.files)
    # the parent's files were not copied or touched
    assert {p: sha256_file(p) for p in before} == before
    assert len(list(tmp_path.rglob("*.parquet"))) == 2
    assert read_release(tmp_path, 1) == parent
    assert list_releases(tmp_path) == [1, 2]


def test_adding_bytes_the_partition_already_holds_adds_nothing(tmp_path: Path) -> None:
    parent = first_release(tmp_path)
    with builder(tmp_path, parent) as b:
        assert b.add("eq_eod", NSE_2024, march()) is None
        assert not b.changed
        assert b.files() == parent.files
    assert len(list(tmp_path.rglob("*.parquet"))) == 1
    # the same bytes in another partition are a different file
    with builder(tmp_path, parent) as b:
        assert b.add("eq_eod", {"exchange": "BSE", "year": 2024}, march()) is not None
        assert b.changed


def test_leaving_the_block_without_commit_removes_what_was_written(tmp_path: Path) -> None:
    with builder(tmp_path) as b:
        b.add("eq_eod", NSE_2024, march())
        assert len(list(tmp_path.rglob("*.parquet"))) == 1
    assert list(tmp_path.rglob("*.parquet")) == []
    assert list_releases(tmp_path) == []
    with pytest.raises(ReleaseError, match="already closed"):
        b.add("eq_eod", NSE_2024, march())
    with pytest.raises(ReleaseError, match="already closed"):
        b.commit()


def test_what_else_there_is_to_save_comes_before_readers_see_the_release(tmp_path: Path) -> None:
    seen: list[tuple[int, list[int]]] = []

    class Catalog(LocalReleaseCatalog):
        def record(self, release: Release) -> None:
            seen.append((0, list_releases(tmp_path)))

    with ReleaseBuilder(tmp_path, Catalog(tmp_path), "daily", SHA, clock=FixedClock(NOW)) as b:
        b.add("eq_eod", NSE_2024, march())
        release = b.commit(lambda r: seen.append((r.release_id, list_releases(tmp_path))))
    assert seen == [(0, []), (1, [])]
    assert list_releases(tmp_path) == [1]
    assert read_release(tmp_path, 1) == release


def test_a_release_whose_rest_cannot_be_saved_does_not_exist(tmp_path: Path) -> None:
    parent = first_release(tmp_path)

    def fail(_: Release) -> None:
        raise OSError("the database is gone")

    with builder(tmp_path, parent) as b:
        b.add("eq_eod", NSE_2024, march(8))
        with pytest.raises(OSError, match="gone"):
            b.commit(fail)
    assert list_releases(tmp_path) == [1]
    assert [p.name for p in tmp_path.rglob("*.parquet")] == ["part-1-0.parquet"]
    with builder(tmp_path, parent) as b:
        b.add("eq_eod", NSE_2024, march(8))
        assert b.commit().release_id == 2


def test_replace_partition_supersedes_the_old_files_without_deleting_them(
    tmp_path: Path,
) -> None:
    parent = first_release(tmp_path)
    corrected = eod(closes(7, MARCH, ["100.00", "101.50", "102.00"]))
    with builder(tmp_path, parent) as b:
        assert b.replace_partition("eq_eod", NSE_2024, march()) is None  # no change
        assert not b.changed
        replaced = b.replace_partition("eq_eod", NSE_2024, corrected)
        child = b.commit()
    assert replaced is not None
    assert child.files == (replaced,)
    assert (tmp_path / parent.files[0].path).is_file()
    reader = LakeReader(tmp_path)
    assert reader.load("eq_eod", 1).column("close").to_pylist() != (
        reader.load("eq_eod", 2).column("close").to_pylist()
    )


def test_drop_and_register(tmp_path: Path) -> None:
    parent = first_release(tmp_path)
    derived = tmp_path / "derived" / "total_return" / "release=2" / "total_return.parquet"
    derived.parent.mkdir(parents=True)
    derived.write_bytes(b"not parquet, only bytes")
    with builder(tmp_path, parent) as b:
        b.drop("eq_eod", parent.files[0].path)
        with pytest.raises(ReleaseError, match="is not a eq_eod file"):
            b.drop("eq_eod", parent.files[0].path)
        with pytest.raises(ReleaseIntegrityError, match="hash it was given"):
            b.register("total_return", derived, rows=1, sha256="0" * 64)
        with pytest.raises(ReleaseError, match="not inside the lake"):
            b.register("total_return", tmp_path.parent / "elsewhere.parquet", rows=1)
        listed = b.register("total_return", derived, rows=1, sha256=sha256_file(derived))
        child = b.commit()
    assert child.files == (listed,)
    assert listed.path == "derived/total_return/release=2/total_return.parquet"
    assert (listed.min_date, listed.max_date) == (None, None)


def test_an_owned_registered_file_goes_with_an_abort(tmp_path: Path) -> None:
    kept, owned = tmp_path / "derived" / "kept.parquet", tmp_path / "derived" / "owned.parquet"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"k")
    owned.write_bytes(b"o")
    with builder(tmp_path) as b:
        b.register("x", kept, rows=1)
        b.register("x", owned, rows=1, owned=True)
    assert kept.is_file()
    assert not owned.exists()


def test_builder_refuses_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="kind"):
        builder(tmp_path, kind="hourly")
    with pytest.raises(ReleaseError, match="code version"):
        builder(tmp_path, code_sha="")
    release = first_release(tmp_path)
    later = Release(5, NOW, "daily", SHA, None, None, ())
    with pytest.raises(ReleaseError, match="not older"):
        builder(tmp_path, later)
    with pytest.raises(ReleaseError, match="bad partition"):
        partition_dir("eq_eod", {"exchange": "N/SE"})
    with pytest.raises(ReleaseError, match="bad partition"):
        partition_dir("eq_eod", {"exchange": ""})
    with builder(tmp_path, release) as b, pytest.raises(ReleaseError, match="no 'trade_date'"):
        b.add("eq_eod", NSE_2024, pa.table({"x": [1]}))
    with builder(tmp_path, release) as b:
        undated = b.add("notes", {}, pa.table({"x": [1]}), date_column=None)
        empty = b.add("eq_eod", {"exchange": "BSE", "year": 2024}, march().slice(0, 0))
    assert undated is not None
    assert undated.path == "canonical/notes/part-2-0.parquet"
    assert empty is not None
    assert (empty.rows, empty.min_date) == (0, None)


def test_a_manifest_is_never_overwritten(tmp_path: Path) -> None:
    first_release(tmp_path)
    with builder(tmp_path) as b:
        b.add("eq_eod", {"exchange": "BSE", "year": 2024}, march())
        manifest_path(tmp_path, b.release_id).write_bytes(b"{}")  # another writer got there
        with pytest.raises(ReleaseError, match="already exists"):
            b.commit()


def test_reading_a_missing_or_mislabelled_release_fails(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="does not exist"):
        read_release(tmp_path, 9)
    assert latest_release(tmp_path) is None
    release = first_release(tmp_path)
    body = json.loads(release.to_bytes())
    manifest_path(tmp_path, 3).write_bytes(json.dumps(body).encode())
    with pytest.raises(ReleaseIntegrityError, match="describes release 1"):
        read_release(tmp_path, 3)


def two_files(root: Path) -> Release:
    parent = first_release(root)
    with builder(root, parent) as b:
        b.add("eq_eod", NSE_2024, eod(closes(7, APRIL, ["110.00", "111.00"])))
        b.add("eq_eod", NSE_2024, eod(closes(8, MARCH, ["50.00"])))
        return b.commit()


def test_load_by_release_and_date_range(tmp_path: Path) -> None:
    two_files(tmp_path)
    reader = LakeReader(tmp_path)
    assert reader.load("eq_eod", 1).num_rows == 3
    whole = reader.load("eq_eod", 2, sort_by=("security_id", "trade_date"))
    assert whole.num_rows == 6
    assert whole.column("security_id").to_pylist() == [7, 7, 7, 7, 7, 8]
    assert whole.schema.equals(march().schema, check_metadata=False)
    window = reader.load(
        "eq_eod", 2, start=dt.date(2024, 3, 5), end=APRIL, sort_by=("security_id", "trade_date")
    )
    assert window.column("trade_date").to_pylist() == [
        dt.date(2024, 3, 5),
        dt.date(2024, 3, 6),
        APRIL,
    ]
    assert reader.load("eq_eod", 2, end=dt.date(2024, 3, 4)).num_rows == 2
    assert reader.load("eq_eod", 2, start=dt.date(2024, 4, 2)).num_rows == 1
    assert reader.load("eq_eod", 2, columns=["close"], start=APRIL).column_names == ["close"]
    assert reader.load("eq_eod", 2, columns=["close", "trade_date"]).num_rows == 6


def test_a_range_outside_the_data_gives_an_empty_table_with_the_schema(tmp_path: Path) -> None:
    two_files(tmp_path)
    reader = LakeReader(tmp_path)
    none = reader.load("eq_eod", 2, start=dt.date(2025, 1, 1))
    assert none.num_rows == 0
    assert none.schema.equals(march().schema, check_metadata=False)
    few = reader.load("eq_eod", 2, start=dt.date(2025, 1, 1), columns=["close"])
    assert (few.num_rows, few.column_names) == (0, ["close"])
    with pytest.raises(ReleaseError, match="no dataset 'fo_eod'"):
        reader.load("fo_eod", 2)
    with pytest.raises(ReleaseError, match="no files"):
        reader.read_files(())


def test_a_changed_or_missing_file_is_refused(tmp_path: Path) -> None:
    release = two_files(tmp_path)
    assert LakeReader(tmp_path).verify(2) == 3
    target = tmp_path / release.files[0].path
    original = target.read_bytes()
    target.write_bytes(original + b"x")
    with pytest.raises(ReleaseIntegrityError, match="recorded hash"):
        LakeReader(tmp_path).load("eq_eod", 2)
    with pytest.raises(ReleaseIntegrityError, match="recorded hash"):
        LakeReader(tmp_path).verify(2)
    target.unlink()
    with pytest.raises(ReleaseIntegrityError, match="missing"):
        LakeReader(tmp_path, verify=False).load("eq_eod", 2)
    with pytest.raises(ReleaseIntegrityError, match="missing"):
        LakeReader(tmp_path).verify(2)


def test_a_file_overlaps_a_range_when_its_span_touches_it() -> None:
    file = ReleaseFile("d", "p", "0" * 64, 1, dt.date(2024, 3, 4), dt.date(2024, 3, 6))
    assert file.overlaps(None, None)
    assert file.overlaps(dt.date(2024, 3, 6), None)
    assert not file.overlaps(dt.date(2024, 3, 7), None)
    assert file.overlaps(None, dt.date(2024, 3, 4))
    assert not file.overlaps(None, dt.date(2024, 3, 3))
    assert ReleaseFile("d", "p", "0" * 64, 1).overlaps(dt.date(2030, 1, 1), None)
