"""Derived files for one release (spec 02 s5.2): adjusted prices and total returns.

    derived/eq_adjusted/as_of={YYYYMMDD}/release={id}/{mode}.parquet
    derived/total_return/release={id}/total_return.parquet

A release file is written once. ``materialise_release`` computes them from the ``eq_eod``
files of a release that is being built and lists them in its manifest.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from bt.common.hashing import sha256_file
from bt.data.adjust.delisting import TerminalEvent
from bt.data.adjust.engine import Event, Mode, adjust_table
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import total_return_table, total_returns
from bt.data.store.canonical import write_parquet
from bt.data.store.release import LakeReader, ReleaseBuilder, ReleaseFile


@dataclass(frozen=True, slots=True)
class DerivedFile:
    dataset: str
    path: Path
    sha256: str
    rows: int


def adjusted_dataset(mode: Mode) -> str:
    """One dataset per mode, so that reading a dataset never mixes the two series."""
    return f"eq_adjusted_{mode.value.lower()}"


def adjusted_path(lake_root: Path, as_of: dt.date, release_id: str, mode: Mode) -> Path:
    return (
        lake_root
        / "derived"
        / "eq_adjusted"
        / f"as_of={as_of:%Y%m%d}"
        / f"release={release_id}"
        / f"{mode.value.lower()}.parquet"
    )


def total_return_path(lake_root: Path, release_id: str) -> Path:
    return lake_root / "derived" / "total_return" / f"release={release_id}" / "total_return.parquet"


def _write_once(dataset: str, table: pa.Table, path: Path) -> DerivedFile:
    if path.exists():
        raise FileExistsError(f"{path} already exists; a release file is never rewritten")
    write_parquet(table, path)
    return DerivedFile(dataset, path, sha256_file(path), table.num_rows)


def materialise(
    lake_root: Path,
    release_id: str,
    eq_eod: pa.Table,
    events: Iterable[Event],
    *,
    as_of: dt.date,
    knowledge_ts: dt.datetime,
    price_series: Mapping[str, Sequence[str]] | None = None,
    sessions: Mapping[str, Sequence[dt.date]] | None = None,
    terminal: Mapping[int, TerminalEvent] | None = None,
    modes: Sequence[Mode] = (Mode.SPLIT_ONLY, Mode.SPLIT_DIV),
) -> list[DerivedFile]:
    """Write the adjusted series for each mode and the total returns of one release."""
    known = list(events)
    files = [
        _write_once(
            adjusted_dataset(mode),
            adjust_table(eq_eod, known, as_of=as_of, knowledge_ts=knowledge_ts, mode=mode),
            adjusted_path(lake_root, as_of, release_id, mode),
        )
        for mode in modes
    ]
    book = PriceBook.from_table(eq_eod, series=price_series)
    returns = total_returns(book, known, sessions=sessions, terminal=terminal)
    files.append(
        _write_once(
            "total_return",
            total_return_table(returns.rows),
            total_return_path(lake_root, release_id),
        )
    )
    return files


DERIVED_DATASETS = (*(adjusted_dataset(mode) for mode in Mode), "total_return")
_EQ_EOD_ORDER = ("security_id", "trade_date", "exchange", "series", "symbol")


def materialise_release(
    builder: ReleaseBuilder,
    events: Iterable[Event],
    *,
    as_of: dt.date,
    knowledge_ts: dt.datetime,
    reader: LakeReader | None = None,
    price_series: Mapping[str, Sequence[str]] | None = None,
    sessions: Mapping[str, Sequence[dt.date]] | None = None,
    terminal: Mapping[int, TerminalEvent] | None = None,
    modes: Sequence[Mode] = (Mode.SPLIT_ONLY, Mode.SPLIT_DIV),
) -> list[ReleaseFile]:
    """Derive adjusted prices and total returns from the release's ``eq_eod`` and list them.

    The derived files of the parent release are left out of this release: a release holds
    one set of derived files, computed from its own canonical rows.
    """
    lake = reader or LakeReader(builder.lake_root)
    eq_eod = lake.read_files(builder.files("eq_eod"), sort_by=_EQ_EOD_ORDER)
    for dataset in DERIVED_DATASETS:
        for inherited in builder.files(dataset):
            builder.drop(dataset, inherited.path)
    written = materialise(
        builder.lake_root,
        str(builder.release_id),
        eq_eod,
        events,
        as_of=as_of,
        knowledge_ts=knowledge_ts,
        price_series=price_series,
        sessions=sessions,
        terminal=terminal,
        modes=modes,
    )
    return [
        builder.register(f.dataset, f.path, rows=f.rows, sha256=f.sha256, owned=True)
        for f in written
    ]
