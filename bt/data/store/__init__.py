"""Storage: the RAW landing zone (P1-01); canonical and derived layers arrive later."""

from __future__ import annotations

import importlib
from typing import Any

import psycopg

from bt.common.errors import ConfigError
from bt.common.settings import Settings
from bt.data.store.catalog_pg import PgRawCatalog
from bt.data.store.raw import BlobBackend, LocalBackend, LocalCatalog, RawCatalog, RawStore
from bt.data.store.s3 import S3Backend

__all__ = ["open_raw_store"]


def open_raw_store(
    settings: Settings, conn: psycopg.Connection[tuple[Any, ...]] | None = None
) -> RawStore:
    """Build the RAW store from settings.

    With a connection the catalog is Postgres (``raw.source_document``); without one it is
    the file catalog next to the blobs, which only works for the local backend.
    """
    backend: BlobBackend
    catalog: RawCatalog
    if settings.raw_backend == "s3":
        if not settings.raw_s3_bucket:
            raise ConfigError("BT_RAW_BACKEND=s3 needs BT_RAW_S3_BUCKET")
        if conn is None:
            raise ConfigError("BT_RAW_BACKEND=s3 needs the Postgres catalog (a connection)")
        try:
            boto3 = importlib.import_module("boto3")
        except ImportError as exc:
            raise ConfigError("BT_RAW_BACKEND=s3 needs boto3: uv sync --extra s3") from exc
        backend = S3Backend(boto3.client("s3"), settings.raw_s3_bucket, settings.raw_s3_prefix)
        catalog = PgRawCatalog(conn)
    else:
        backend = LocalBackend(settings.raw_root)
        catalog = PgRawCatalog(conn) if conn is not None else LocalCatalog(settings.raw_root)
    return RawStore(backend, catalog)
