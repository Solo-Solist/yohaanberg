"""Publishing canonical rows into a release, row by row (spec 02 s6.1 and s10; P1-19).

``publish`` compares incoming rows with what the release already holds, by the dataset's
key:

- a key the release does not hold is added, in a new file of its partition. A partition
  that has ``MOST_FILES`` files already is written again as one, or a year of evenings
  would be 250 files that every reader opens and every manifest lists;
- a key it holds with the same values is left alone, so re-ingesting a source that is
  already in the lake adds no row and no file (AT-11);
- a key it holds with different values is a revision by the source: the files with the days of
  the incoming rows are written again as one, and the old ones stay in the lake for the
  releases that list them. The changed keys are returned for the revision log;
- a key whose only difference is a value where there was none is filled in the same way, and
  is no revision: a second file, with more on the same day, came later.

Provenance columns (which document a row came from and when it was read) do not make a
row different.

A key that the incoming rows no longer have stays, unless they are ``whole_days``: then the
source took it back, which is a revision too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from bt.data.store.canonical import (
    EQ_EOD_SCHEMA,
    EQ_SIZE_SCHEMA,
    FO_EOD_SCHEMA,
    INDEX_EOD_SCHEMA,
)
from bt.data.store.release import LakeReader, ReleaseBuilder, ReleaseError, ReleaseFile

MOST_FILES = 60


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    schema: pa.Schema
    key: tuple[str, ...]
    partition_by: tuple[str, ...]  # columns, or "year" / "month" of ``date_column``
    sort_by: tuple[str, ...]
    date_column: str = "trade_date"
    provenance: tuple[str, ...] = ("source_doc_id", "published_at", "ingested_at")

    @property
    def order(self) -> list[tuple[str, str]]:
        """``sort_by`` then the rest of the key: a total order, so files are deterministic."""
        names = [*self.sort_by, *(k for k in self.key if k not in self.sort_by)]
        return [(name, "ascending") for name in names]

    @property
    def compared(self) -> list[str]:
        return [n for n in self.schema.names if n not in self.provenance]


EQ_EOD = DatasetSpec(
    name="eq_eod",
    schema=EQ_EOD_SCHEMA,
    key=("trade_date", "exchange", "symbol", "series"),
    partition_by=("exchange", "year"),
    sort_by=("security_id", "trade_date", "series"),
)
FO_EOD = DatasetSpec(
    name="fo_eod",
    schema=FO_EOD_SCHEMA,
    key=("trade_date", "exchange", "contract_id"),
    partition_by=("exchange", "year", "month"),
    sort_by=("contract_id", "trade_date"),
)
INDEX_EOD = DatasetSpec(
    name="index_eod",
    schema=INDEX_EOD_SCHEMA,
    key=("trade_date", "exchange", "index_code"),
    partition_by=("exchange", "year"),
    sort_by=("index_code", "trade_date"),
)
EQ_SIZE = DatasetSpec(
    name="eq_size",
    schema=EQ_SIZE_SCHEMA,
    key=("trade_date", "exchange", "security_id"),
    partition_by=("exchange", "year"),
    sort_by=("security_id", "trade_date"),
)


@dataclass(frozen=True, slots=True)
class Revision:
    """A row the source changed after it was published, or took back."""

    dataset: str
    key: tuple[Any, ...]
    columns: tuple[str, ...]
    gone: bool = False
    filled: bool = False  # there was no value in these columns


@dataclass(slots=True)
class PublishReport:
    dataset: str
    added: int = 0
    unchanged: int = 0
    filled: int = 0
    revisions: list[Revision] = field(default_factory=list)
    files: list[ReleaseFile] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return len(self.revisions)


def _partitions(spec: DatasetSpec, table: pa.Table) -> list[tuple[dict[str, str | int], pa.Table]]:
    dates = table.column(spec.date_column)
    parts: dict[str, pa.ChunkedArray] = {}
    for name in spec.partition_by:
        if name == "year":
            parts[name] = pc.year(dates)
        elif name == "month":
            parts[name] = pc.month(dates)
        else:
            parts[name] = table.column(name)
    labels = pa.table(parts)
    out: list[tuple[dict[str, str | int], pa.Table]] = []
    for combo in sorted(
        labels.group_by(list(parts)).aggregate([]).to_pylist(),
        key=lambda c: tuple(str(c[n]) for n in parts),
    ):
        mask = None
        for name, value in combo.items():
            if value is None:
                raise ReleaseError(f"{spec.name}: a row has no {name}")
            hit = pc.equal(labels.column(name), pa.scalar(value, labels.column(name).type))
            mask = hit if mask is None else pc.and_(mask, hit)
        partition = {
            name: f"{combo[name]:02d}" if name == "month" else combo[name] for name in parts
        }
        out.append((partition, table.filter(mask)))
    return out


def _check(spec: DatasetSpec, table: pa.Table) -> None:
    if not table.schema.equals(spec.schema, check_metadata=False):
        raise ReleaseError(f"{spec.name}: the table does not have the canonical schema")
    keys = list(spec.key)
    if table.select(keys).group_by(keys).aggregate([]).num_rows != table.num_rows:
        raise ReleaseError(f"{spec.name}: two rows share one key {spec.key}")


def _differences(spec: DatasetSpec, new: pa.Table, old: pa.Table) -> list[Revision]:
    """Rows of ``new`` whose compared columns differ from ``old`` (same keys, same order)."""
    if new.equals(old):
        return []
    out: list[Revision] = []
    for a, b in zip(new.to_pylist(), old.to_pylist(), strict=True):
        columns = tuple(name for name in a if a[name] != b[name])
        if columns:
            filled = all(b[name] is None for name in columns)
            key = tuple(a[k] for k in spec.key)
            out.append(Revision(spec.name, key, columns, filled=filled))
    return out


def _taken_back(spec: DatasetSpec, new: pa.Table, old: pa.Table) -> list[Revision]:
    """Rows of ``old`` on the days of ``new`` that ``new`` does not have."""
    keys = list(spec.key)
    days = new.select([spec.date_column]).group_by(spec.date_column).aggregate([])
    same_days = old.select(keys).join(days, keys=spec.date_column, join_type="left semi")
    gone = same_days.join(new.select(keys), keys=keys, join_type="left anti")
    columns = tuple(name for name in spec.compared if name not in keys)
    return [
        Revision(spec.name, tuple(row[k] for k in keys), columns, gone=True)
        for row in gone.sort_by([(k, "ascending") for k in keys]).to_pylist()
    ]


def _upsert(
    builder: ReleaseBuilder,
    reader: LakeReader,
    spec: DatasetSpec,
    partition: Mapping[str, str | int],
    incoming: pa.Table,
    report: PublishReport,
    whole_days: bool,
) -> None:
    keys = list(spec.key)
    held = builder.partition_files(spec.name, partition)
    if not held:
        added = builder.add(
            spec.name, partition, incoming.sort_by(spec.order), date_column=spec.date_column
        )
        if added is not None:  # always, for a partition with no files
            report.files.append(added)
        report.added += incoming.num_rows
        return
    days = pc.min_max(incoming.column(spec.date_column)).as_py()
    # The date is part of every key, so only these files can hold one of them.
    near = [
        file
        for file in held
        if (file.min_date or days["min"]) <= days["max"]
        and (file.max_date or days["max"]) >= days["min"]
    ]
    existing = reader.read_files(near or held[-1:], date_column=spec.date_column)
    if not existing.schema.equals(spec.schema, check_metadata=False):
        raise ReleaseError(
            f"{spec.name} {dict(partition)}: the files in the lake have an older schema; "
            "write the partition again with replace_partition"
        )
    known = existing.select(keys)
    fresh = incoming.join(known, keys=keys, join_type="left anti").select(spec.schema.names)
    again = incoming.join(known, keys=keys, join_type="left semi").select(spec.schema.names)
    differences: list[Revision] = []
    if again.num_rows:
        before = existing.join(again.select(keys), keys=keys, join_type="left semi")
        order = [(k, "ascending") for k in keys]
        differences = _differences(
            spec,
            again.select(spec.compared).sort_by(order),
            before.select(spec.compared).sort_by(order),
        )
    report.unchanged += again.num_rows - len(differences)
    if whole_days:
        differences += _taken_back(spec, incoming, existing)
    report.added += fresh.num_rows
    report.filled += sum(one.filled for one in differences)
    report.revisions.extend(one for one in differences if not one.filled)
    if fresh.num_rows and len(held) >= MOST_FILES:
        near, existing = [*held], reader.read_files(held, date_column=spec.date_column)
    elif not differences:
        near, existing = [], spec.schema.empty_table()
    if not (fresh.num_rows or differences):
        return
    changed_keys = pa.Table.from_pylist(
        [dict(zip(keys, one.key, strict=True)) for one in differences],
        schema=pa.schema([spec.schema.field(k) for k in keys]),
    )
    kept = existing.join(changed_keys, keys=keys, join_type="left anti")
    changed = again.join(changed_keys, keys=keys, join_type="left semi")
    whole = pa.concat_tables(
        [t.select(spec.schema.names).cast(spec.schema) for t in (kept, changed, fresh)]
    )
    for file in near:
        builder.drop(spec.name, file.path)
    added = builder.add(
        spec.name, partition, whole.sort_by(spec.order), date_column=spec.date_column
    )
    if added is not None:
        report.files.append(added)


def publish(
    builder: ReleaseBuilder,
    spec: DatasetSpec,
    table: pa.Table,
    *,
    reader: LakeReader | None = None,
    whole_days: bool = False,
) -> PublishReport:
    """Put the rows of ``table`` into the release being built. See the module text."""
    _check(spec, table)
    report = PublishReport(spec.name)
    lake = reader or LakeReader(builder.lake_root)
    for partition, rows in _partitions(spec, table):
        _upsert(builder, lake, spec, partition, rows, report, whole_days)
    return report


def compact(
    builder: ReleaseBuilder,
    spec: DatasetSpec,
    partition: Mapping[str, str | int],
    *,
    reader: LakeReader | None = None,
) -> ReleaseFile | None:
    """Rewrite a partition's files as one sorted file. The rows read back are the same."""
    held = builder.partition_files(spec.name, partition)
    if len(held) < 2:
        return None
    lake = reader or LakeReader(builder.lake_root)
    whole = lake.read_files(held, date_column=spec.date_column).cast(spec.schema)
    return builder.replace_partition(
        spec.name, partition, whole.sort_by(spec.order), date_column=spec.date_column
    )
