"""Postgres catalog for the RAW store: ``raw.source_document`` and ``raw.fetch_log``.

The caller owns the connection and the transaction. ``register`` is idempotent on
``(source, sha256)`` (spec 02 s5.1, AT-11).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from bt.data.store.raw import FetchLogEntry, RawDocument

_COLUMNS = (
    "doc_id, source, sha256, bytes, ext, url, fetched_at, http_status, http_headers, "
    "business_date, published_at, storage_path"
)


def _document(row: tuple[Any, ...]) -> RawDocument:
    return RawDocument(
        doc_id=row[0],
        source=row[1],
        sha256=row[2],
        size=row[3],
        ext=row[4],
        url=row[5],
        fetched_at=row[6],
        http_status=row[7],
        http_headers=dict(row[8] or {}),
        business_date=row[9],
        published_at=row[10],
        storage_key=row[11],
    )


class PgRawCatalog:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def find(self, source: str, sha256: str) -> RawDocument | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM raw.source_document WHERE source = %s AND sha256 = %s",  # noqa: S608 - fixed column list
            (source, sha256),
        ).fetchone()
        return _document(row) if row else None

    def find_by_date(self, source: str, business_date: dt.date) -> list[RawDocument]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM raw.source_document "  # noqa: S608 - fixed column list
            "WHERE source = %s AND business_date = %s ORDER BY fetched_at, doc_id",
            (source, business_date),
        ).fetchall()
        return [_document(r) for r in rows]

    def register(self, document: RawDocument) -> RawDocument:
        self._conn.execute(
            """
            INSERT INTO raw.source_document
              (source, url, business_date, fetched_at, http_status, http_headers, sha256,
               bytes, ext, storage_path, published_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source, sha256) DO NOTHING
            """,
            (
                document.source,
                document.url,
                document.business_date,
                document.fetched_at,
                document.http_status,
                Jsonb(dict(document.http_headers)),
                document.sha256,
                document.size,
                document.ext,
                document.storage_key,
                document.published_at,
            ),
        )
        stored = self.find(document.source, document.sha256)
        if stored is None:  # pragma: no cover - the row was just inserted or already there
            raise RuntimeError("raw.source_document row vanished inside the transaction")
        return stored

    def log_fetch(self, entry: FetchLogEntry) -> None:
        self._conn.execute(
            """
            INSERT INTO raw.fetch_log
              (source, url, business_date, fetched_at, http_status, outcome, sha256, bytes,
               detail)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                entry.source,
                entry.url,
                entry.business_date,
                entry.fetched_at,
                entry.http_status,
                entry.outcome.value,
                entry.sha256,
                entry.size,
                entry.detail,
            ),
        )
