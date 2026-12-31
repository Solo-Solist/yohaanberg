"""RAW store against the Postgres catalog (migration 0002). Needs `make up`."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import psycopg
import pytest

from bt.common.timeutil import UTC
from bt.data.store.catalog_pg import PgRawCatalog
from bt.data.store.raw import FetchOutcome, LocalBackend, RawStore
from tests.integration.test_core_stack import _dsn

pytestmark = [pytest.mark.integration, pytest.mark.shared]

T0 = dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC)
D0 = dt.date(2024, 7, 8)
SOURCE = "IT_RAW_CATALOG"


def test_register_is_idempotent_and_fetches_are_logged(tmp_path: Path) -> None:
    with psycopg.connect(_dsn()) as conn:
        store = RawStore(LocalBackend(tmp_path), PgRawCatalog(conn))
        args = {
            "source": SOURCE,
            "content": b"a,b\n1,2\n",
            "ext": "csv",
            "url": "https://archive.example/a.csv",
            "business_date": D0,
            "http_headers": {"Last-Modified": "Mon, 08 Jul 2024 12:30:00 GMT"},
            "published_at": T0 - dt.timedelta(minutes=30),
        }
        first = store.put(fetched_at=T0, **args)  # type: ignore[arg-type]
        second = store.put(fetched_at=T0 + dt.timedelta(hours=1), **args)  # type: ignore[arg-type]
        store.record_miss(
            source=SOURCE,
            url="https://archive.example/b.csv",
            fetched_at=T0,
            outcome=FetchOutcome.NOT_FOUND,
            http_status=404,
            business_date=D0,
        )

        assert first.document.doc_id is not None
        assert not first.deduplicated
        assert second.deduplicated
        assert second.document == first.document
        assert first.document.fetched_at == T0
        assert first.document.http_headers == {"last-modified": "Mon, 08 Jul 2024 12:30:00 GMT"}
        assert store.find_by_date(SOURCE, D0) == [first.document]
        assert store.find(SOURCE, "0" * 64) is None
        assert store.read(first.document) == b"a,b\n1,2\n"
        docs = conn.execute(
            "SELECT count(*) FROM raw.source_document WHERE source = %s", (SOURCE,)
        ).fetchone()
        log = conn.execute(
            "SELECT outcome FROM raw.fetch_log WHERE source = %s ORDER BY fetch_id", (SOURCE,)
        ).fetchall()
        assert docs == (1,)
        assert [r[0] for r in log] == ["STORED", "DUPLICATE", "NOT_FOUND"]
        conn.rollback()
