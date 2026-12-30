"""Data releases: an immutable list of lake files with their hashes (spec 02 s10; P1-19).

A release names every Parquet file that makes up the data at one moment. Files are written
once and never changed; a new release lists its parent's files again (by reference, no
copy) plus the files it adds, minus the ones it replaces. Reading "by release" therefore
always returns the same bytes, and a backtest that records the ``release_id`` can be
re-run exactly.

- The manifest is a JSON file in the lake (``releases/{id:08d}.json``). It is the source
  of truth for readers; its sha256 identifies the snapshot.
- ``ops.release`` and ``ops.release_file`` hold the same facts for queries, when a
  database catalog is used. ``created_at`` is also the system-time cutoff for reference
  data read with the release (``sys_period @> created_at``); it is the moment the build
  started, not the moment it was committed.
- Adding a file whose bytes are already in the release adds nothing, so re-ingesting an
  already ingested source produces no new release file (AT-11).

Canonical files are named ``canonical/{dataset}/{k=v}/.../part-{release_id}-{n}.parquet``.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bt.common.errors import BTError
from bt.common.hashing import canonical_json, sha256_file, sha256_hex
from bt.common.timeutil import Clock, SystemClock, to_utc
from bt.data.store.canonical import write_parquet

Kind = Literal["daily", "weekly", "adhoc"]
KINDS: tuple[str, ...] = ("daily", "weekly", "adhoc")
MANIFEST_DIR = "releases"


class ReleaseError(BTError):
    """A release cannot be built or read as asked."""


class ReleaseIntegrityError(ReleaseError):
    """A file of a release is missing or does not have the recorded hash."""


@dataclass(frozen=True, slots=True, order=True)
class ReleaseFile:
    dataset: str
    path: str  # posix, relative to the lake root
    sha256: str
    rows: int
    min_date: dt.date | None = None
    max_date: dt.date | None = None

    def overlaps(self, start: dt.date | None, end: dt.date | None) -> bool:
        if self.min_date is None or self.max_date is None:
            return True
        return (end is None or self.min_date <= end) and (start is None or self.max_date >= start)


@dataclass(frozen=True, slots=True)
class Release:
    release_id: int
    created_at: dt.datetime
    kind: str
    code_sha: str
    parent_id: int | None
    notes: str | None
    files: tuple[ReleaseFile, ...]

    def to_bytes(self) -> bytes:
        body = asdict(self)
        body["created_at"] = to_utc(self.created_at).isoformat()
        for file in body["files"]:
            for key in ("min_date", "max_date"):
                file[key] = None if file[key] is None else file[key].isoformat()
        return canonical_json(body)

    @property
    def manifest_sha256(self) -> str:
        return sha256_hex(self.to_bytes())

    @property
    def snapshot_id(self) -> str:
        """Its name in the logs, with its content."""
        return f"release-{self.release_id:08d}:{self.manifest_sha256[:16]}"

    def dataset(self, name: str) -> tuple[ReleaseFile, ...]:
        return tuple(f for f in self.files if f.dataset == name)

    @property
    def datasets(self) -> tuple[str, ...]:
        return tuple(sorted({f.dataset for f in self.files}))


def _release(raw: Mapping[str, Any]) -> Release:
    def day(value: str | None) -> dt.date | None:
        return None if value is None else dt.date.fromisoformat(value)

    files = tuple(
        ReleaseFile(
            f["dataset"], f["path"], f["sha256"], f["rows"], day(f["min_date"]), day(f["max_date"])
        )
        for f in raw["files"]
    )
    return Release(
        release_id=raw["release_id"],
        created_at=dt.datetime.fromisoformat(raw["created_at"]),
        kind=raw["kind"],
        code_sha=raw["code_sha"],
        parent_id=raw["parent_id"],
        notes=raw["notes"],
        files=files,
    )


def manifest_path(lake_root: Path, release_id: int) -> Path:
    return lake_root / MANIFEST_DIR / f"{release_id:08d}.json"


def read_release(lake_root: Path, release_id: int) -> Release:
    path = manifest_path(lake_root, release_id)
    try:
        raw = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ReleaseError(f"release {release_id} does not exist in {lake_root}") from exc
    release = _release(raw)
    if release.release_id != release_id:
        raise ReleaseIntegrityError(f"{path} describes release {release.release_id}")
    return release


def list_releases(lake_root: Path) -> list[int]:
    directory = lake_root / MANIFEST_DIR
    if not directory.is_dir():
        return []
    return sorted(int(p.stem) for p in directory.glob("*.json") if p.stem.isdigit())


def latest_release(lake_root: Path) -> Release | None:
    ids = list_releases(lake_root)
    return read_release(lake_root, ids[-1]) if ids else None


class ReleaseCatalog(Protocol):
    def next_id(self) -> int: ...

    def record(self, release: Release) -> None: ...


class LocalReleaseCatalog:
    """Ids from the manifests in the lake. One writer at a time."""

    def __init__(self, lake_root: Path) -> None:
        self._root = lake_root

    def next_id(self) -> int:
        return max(list_releases(self._root), default=0) + 1

    def record(self, release: Release) -> None:
        """Nothing to do: the manifest in the lake is the record."""


class PgReleaseCatalog:
    """Ids from ``ops.release``; the release and its files are also written there.

    The rows are written on the caller's connection and the caller commits it. If that
    commit never happens the manifest in the lake still stands (readers use it) and the id
    is not reused, because the sequence does not roll back.
    """

    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def next_id(self) -> int:
        row = self._conn.execute(
            "SELECT nextval(pg_get_serial_sequence('ops.release', 'release_id'))"
        ).fetchone()
        if row is None:  # pragma: no cover
            raise ReleaseError("no release id")
        return int(row[0])

    def record(self, release: Release) -> None:
        with self._conn.transaction():
            self._conn.execute(
                "INSERT INTO ops.release (release_id, created_at, kind, code_sha, parent_id, "
                "notes, manifest_sha256) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    release.release_id,
                    release.created_at,
                    release.kind,
                    release.code_sha,
                    release.parent_id,
                    release.notes,
                    release.manifest_sha256,
                ),
            )
            with self._conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO ops.release_file (release_id, dataset, path, sha256, "
                    "row_count, min_date, max_date) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [
                        (release.release_id, f.dataset, f.path, f.sha256, f.rows, f.min_date,
                         f.max_date)
                        for f in release.files
                    ],
                )  # fmt: skip


def partition_dir(dataset: str, partition: Mapping[str, str | int], zone: str = "canonical") -> str:
    """``canonical/eq_eod/exchange=NSE/year=2024``: keys in the order given."""
    parts = [zone, dataset]
    for key, value in partition.items():
        text = str(value)
        if not key or "/" in key or "=" in key or not text or "/" in text:
            raise ReleaseError(f"bad partition {key!r}={value!r}")
        parts.append(f"{key}={text}")
    return "/".join(parts)


def _date_span(table: pa.Table, date_column: str | None) -> tuple[dt.date | None, dt.date | None]:
    if date_column is None or table.num_rows == 0:
        return None, None
    if date_column not in table.column_names:
        raise ReleaseError(f"table has no {date_column!r} column")
    span = pc.min_max(table.column(date_column))
    low: dt.date | None = span["min"].as_py()
    high: dt.date | None = span["max"].as_py()
    return low, high


@dataclass(slots=True)
class ReleaseBuilder:
    """Collects the files of one new release. Use as a context manager, then ``commit``.

    Leaving the block without a commit removes the files this builder wrote.

    ``cutoff`` is fixed when the builder opens and becomes the release's ``created_at``.
    Reference data that goes into the release (corporate actions for the derived files)
    is read as the database held it at ``cutoff``, so a reader that later asks for
    ``sys_period @> created_at`` sees the same rows.
    """

    lake_root: Path
    catalog: ReleaseCatalog
    kind: str
    code_sha: str
    parent: Release | None = None
    notes: str | None = None
    clock: Clock = field(default_factory=SystemClock)
    release_id: int = field(init=False)
    cutoff: dt.datetime = field(init=False)
    _files: dict[tuple[str, str], ReleaseFile] = field(init=False)
    _written: list[Path] = field(init=False, default_factory=list)
    _counters: dict[str, int] = field(init=False, default_factory=dict)
    _done: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ReleaseError(f"release kind {self.kind!r} is not one of {KINDS}")
        if not self.code_sha:
            raise ReleaseError("a release records the code version that built it")
        self.release_id = self.catalog.next_id()
        self.cutoff = to_utc(self.clock.now())
        if self.parent is not None and self.parent.release_id >= self.release_id:
            raise ReleaseError(
                f"parent {self.parent.release_id} is not older than release {self.release_id}"
            )
        self._files = {(f.dataset, f.path): f for f in (self.parent.files if self.parent else ())}

    def __enter__(self) -> ReleaseBuilder:
        return self

    def __exit__(self, *exc: object) -> None:
        if not self._done:
            self.abort()

    def _open(self) -> None:
        if self._done:
            raise ReleaseError(f"release {self.release_id} is already closed")

    def files(self, dataset: str | None = None) -> tuple[ReleaseFile, ...]:
        """The files the release holds so far, in manifest order."""
        return tuple(sorted(f for f in self._files.values() if dataset in (None, f.dataset)))

    def partition_files(
        self, dataset: str, partition: Mapping[str, str | int], zone: str = "canonical"
    ) -> tuple[ReleaseFile, ...]:
        directory = partition_dir(dataset, partition, zone) + "/"
        return tuple(f for f in self.files(dataset) if f.path.startswith(directory))

    @property
    def changed(self) -> bool:
        """False while the release lists exactly its parent's files."""
        inherited = self.parent.files if self.parent else ()
        return self.files() != tuple(sorted(inherited))

    def add(
        self,
        dataset: str,
        partition: Mapping[str, str | int],
        table: pa.Table,
        *,
        date_column: str | None = "trade_date",
        zone: str = "canonical",
    ) -> ReleaseFile | None:
        """Write ``table`` as a new file of ``partition``.

        Returns ``None``, writing nothing, when the partition already holds a file with
        exactly these bytes.
        """
        self._open()
        directory = partition_dir(dataset, partition, zone)
        number = self._counters.get(directory, 0)
        relative = f"{directory}/part-{self.release_id}-{number}.parquet"
        path = self.lake_root / relative
        if path.exists():
            raise ReleaseError(f"{relative} already exists; a lake file is never rewritten")
        write_parquet(table, path)
        digest = sha256_file(path)
        if any(
            f.sha256 == digest and f.dataset == dataset and f.path.startswith(directory + "/")
            for f in self._files.values()
        ):
            path.unlink()
            return None
        self._written.append(path)
        self._counters[directory] = number + 1
        low, high = _date_span(table, date_column)
        file = ReleaseFile(dataset, relative, digest, table.num_rows, low, high)
        self._files[(dataset, relative)] = file
        return file

    def register(
        self,
        dataset: str,
        path: Path,
        *,
        rows: int,
        sha256: str | None = None,
        min_date: dt.date | None = None,
        max_date: dt.date | None = None,
        owned: bool = False,
    ) -> ReleaseFile:
        """List a file that is already in the lake (a derived file written elsewhere).

        ``owned`` says the file was written for this release, so an abort removes it.
        """
        self._open()
        try:
            relative = path.resolve().relative_to(self.lake_root.resolve()).as_posix()
        except ValueError as exc:
            raise ReleaseError(f"{path} is not inside the lake {self.lake_root}") from exc
        actual = sha256_file(path)
        if sha256 is not None and sha256 != actual:
            raise ReleaseIntegrityError(f"{relative} does not have the hash it was given")
        file = ReleaseFile(dataset, relative, actual, rows, min_date, max_date)
        self._files[(dataset, relative)] = file
        if owned:
            self._written.append(path)
        return file

    def drop(self, dataset: str, path: str) -> None:
        """Leave a parent's file out of this release (it is superseded, not deleted)."""
        self._open()
        if (dataset, path) not in self._files:
            raise ReleaseError(f"{path} is not a {dataset} file of this release")
        del self._files[(dataset, path)]

    def replace_partition(
        self,
        dataset: str,
        partition: Mapping[str, str | int],
        table: pa.Table,
        *,
        date_column: str | None = "trade_date",
        zone: str = "canonical",
    ) -> ReleaseFile | None:
        """Make ``table`` the whole content of ``partition`` (a correction or a compaction).

        Returns ``None``, changing nothing, when the partition is already one file with
        exactly these bytes.
        """
        self._open()
        before = self.partition_files(dataset, partition, zone)
        for old in before:
            del self._files[(dataset, old.path)]
        added = self.add(dataset, partition, table, date_column=date_column, zone=zone)
        if added is None:  # pragma: no cover - the partition was emptied just above
            raise ReleaseError(f"{dataset} partition {dict(partition)} could not be replaced")
        if len(before) == 1 and before[0].sha256 == added.sha256:
            path = self.lake_root / added.path
            path.unlink()
            self._written.remove(path)
            del self._files[(dataset, added.path)]
            self._files[(dataset, before[0].path)] = before[0]
            return None
        return added

    def abort(self) -> None:
        for path in self._written:
            path.unlink(missing_ok=True)
        self._written.clear()
        self._done = True

    def commit(self, save: Callable[[Release], None] | None = None) -> Release:
        """Write the release. Readers see it with the last step, the name of its manifest.
        ``save`` runs just before that: a caller with more to write to the database does it
        there and commits, so no reader finds a release that the database does not know."""
        self._open()
        release = Release(
            release_id=self.release_id,
            created_at=self.cutoff,
            kind=self.kind,
            code_sha=self.code_sha,
            parent_id=None if self.parent is None else self.parent.release_id,
            notes=self.notes,
            files=tuple(sorted(self._files.values())),
        )
        path = manifest_path(self.lake_root, release.release_id)
        if path.exists():
            raise ReleaseError(f"release {release.release_id} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(release.to_bytes())
        self.catalog.record(release)
        if save is not None:
            save(release)
        temporary.rename(path)
        self._done = True
        return release


def new_files(release: Release, parent: Release | None) -> list[ReleaseFile]:
    """Files of ``release`` that its parent does not list."""
    inherited = set(parent.files) if parent else set()
    return [f for f in release.files if f not in inherited]


class LakeReader:
    """Reads datasets by release (spec 02 s10: ``load(dataset, release_id, start, end)``)."""

    def __init__(self, lake_root: Path, *, verify: bool = True) -> None:
        self._root = lake_root
        self._verify = verify
        self._verified: set[tuple[str, str]] = set()
        self._releases: dict[int, Release] = {}

    def release(self, release_id: int) -> Release:
        if release_id not in self._releases:
            self._releases[release_id] = read_release(self._root, release_id)
        return self._releases[release_id]

    def _check(self, file: ReleaseFile) -> Path:
        path = self._root / file.path
        if not path.is_file():
            raise ReleaseIntegrityError(f"{file.path} is missing from the lake")
        if self._verify and (file.path, file.sha256) not in self._verified:
            if sha256_file(path) != file.sha256:
                raise ReleaseIntegrityError(f"{file.path} does not have the recorded hash")
            self._verified.add((file.path, file.sha256))
        return path

    def verify(self, release_id: int) -> int:
        """Check every file of the release against its hash. Returns the number checked."""
        files = self.release(release_id).files
        for file in files:
            path = self._root / file.path
            if not path.is_file():
                raise ReleaseIntegrityError(f"{file.path} is missing from the lake")
            if sha256_file(path) != file.sha256:
                raise ReleaseIntegrityError(f"{file.path} does not have the recorded hash")
            self._verified.add((file.path, file.sha256))
        return len(files)

    def load(
        self,
        dataset: str,
        release_id: int,
        *,
        start: dt.date | None = None,
        end: dt.date | None = None,
        columns: Sequence[str] | None = None,
        date_column: str | None = "trade_date",
        sort_by: Iterable[str] = (),
        where: pc.Expression | None = None,
    ) -> pa.Table:
        """Rows of ``dataset`` in the release, with ``start <= date <= end``, and only those
        that fit ``where``.

        Files are read in manifest order; ``sort_by`` gives a stable order across them.
        """
        files = self.release(release_id).dataset(dataset)
        if not files:
            raise ReleaseError(f"release {release_id} has no dataset {dataset!r}")
        return self.read_files(
            files,
            start=start,
            end=end,
            columns=columns,
            date_column=date_column,
            sort_by=sort_by,
            where=where,
        )

    def read_files(
        self,
        files: Sequence[ReleaseFile],
        *,
        start: dt.date | None = None,
        end: dt.date | None = None,
        columns: Sequence[str] | None = None,
        date_column: str | None = "trade_date",
        sort_by: Iterable[str] = (),
        where: pc.Expression | None = None,
    ) -> pa.Table:
        """The rows of ``files`` (of one dataset), each file checked against its hash."""
        if not files:
            raise ReleaseError("no files to read")
        ranged = date_column is not None and (start is not None or end is not None)
        wanted = list(columns) if columns is not None else None
        if wanted is not None and ranged and date_column not in wanted:
            wanted.append(str(date_column))
        tables: list[pa.Table] = []
        for file in files:
            if ranged and not file.overlaps(start, end):
                continue
            table = pq.read_table(self._check(file), columns=wanted, filters=where)
            if ranged:
                dates = table.column(str(date_column))
                mask = pc.true_unless_null(dates)
                if start is not None:
                    mask = pc.and_(mask, pc.greater_equal(dates, pa.scalar(start, dates.type)))
                if end is not None:
                    mask = pc.and_(mask, pc.less_equal(dates, pa.scalar(end, dates.type)))
                table = table.filter(mask)
            tables.append(table)
        if not tables:
            empty = pq.read_schema(self._check(files[0])).empty_table()
            return empty if columns is None else empty.select(list(columns))
        merged = pa.concat_tables(
            [t.unify_dictionaries() for t in tables], promote_options="permissive"
        )
        if columns is not None:
            merged = merged.select(list(columns))
        keys = [(name, "ascending") for name in sort_by]
        return merged.sort_by(keys) if keys else merged
