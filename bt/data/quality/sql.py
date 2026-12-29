"""DuckDB over Arrow tables: the query engine of the row checks (spec 02 D5, s8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import duckdb
import pyarrow as pa


def rows(
    query: str, tables: Mapping[str, pa.Table], params: Sequence[Any] = ()
) -> list[dict[str, Any]]:
    """Run ``query`` with each table registered under its name; rows as dicts.

    Decimals and dates come back exact. Table names come from code, never from data.
    """
    connection = duckdb.connect(":memory:")
    try:
        for name, table in tables.items():
            connection.register(name, table)
        cursor = connection.execute(query, list(params))
        names = [column[0] for column in cursor.description or ()]
        return [dict(zip(names, record, strict=True)) for record in cursor.fetchall()]
    finally:
        connection.close()


def series_table(series: Mapping[str, Sequence[str]]) -> pa.Table:
    """``(exchange, series)`` pairs a rule applies to; see ``SERIES_FILTER``."""
    pairs = [(exchange, name) for exchange, names in sorted(series.items()) for name in names]
    return pa.table(
        {
            "exchange": pa.array([p[0] for p in pairs], pa.string()),
            "series": pa.array([p[1] for p in pairs], pa.string()),
        }
    )


# An exchange with no entry uses every series. ``t`` is the row being judged.
SERIES_FILTER = (
    "(t.exchange NOT IN (SELECT exchange FROM allowed) "
    "OR (t.exchange, t.series) IN (SELECT exchange, series FROM allowed))"
)


def id_table(ids: Sequence[int]) -> pa.Table:
    return pa.table({"security_id": pa.array(sorted(set(ids)), pa.int64())})
