"""Immutable, content-addressed RAW landing zone (spec 02 s1, s5.2, s6.1; ticket P1-01).

Every byte-stream fetched from an exchange, regulator or vendor is stored once, keyed by
its sha256, before anything parses it. Layout (spec 02 s5.2)::

    {source}/{YYYY}/{MM}/{DD}/{sha256}.{ext}
    {source}/{YYYY}/{MM}/{DD}/{sha256}.meta.json

Rules:

- Blobs are written once and never overwritten or deleted.
- Identity is ``(source, sha256)``, the same key as ``raw.source_document``. Storing the
  same bytes again is a no-op that returns the first record, whatever date the caller
  asked for. That is how a stale copy served for a holiday is recognised (the archive
  answers some non-session dates with the previous session's file).
- Every fetch attempt, stored or not, goes to the fetch log.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import enum
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from bt.common.errors import BTError
from bt.common.hashing import canonical_json, sha256_hex
from bt.common.timeutil import ist_date, parse_iso, to_utc

META_SCHEMA_VERSION = 1

_SOURCE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,47}$")
_EXT_RE = re.compile(r"^[a-z0-9]{1,8}(\.[a-z0-9]{1,8}){0,2}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# Response headers that can carry session material. Never persisted.
_DROPPED_HEADERS = frozenset({"set-cookie", "cookie", "authorization", "proxy-authorization"})


class RawStoreError(BTError):
    """The RAW store was asked to do something that would break its guarantees."""


class RawIntegrityError(RawStoreError):
    """Stored bytes do not match the sha256 they are filed under."""


class RawNotFoundError(RawStoreError, LookupError):
    """No document with that ``(source, sha256)`` is in the catalog."""


class FetchOutcome(enum.StrEnum):
    STORED = "STORED"  # new bytes, written to RAW
    DUPLICATE = "DUPLICATE"  # bytes already in RAW for this source; nothing written
    NOT_FOUND = "NOT_FOUND"  # the source answered 404
    REJECTED = "REJECTED"  # the response was not storable (empty body, wrong status)
    ERROR = "ERROR"  # transport failure, circuit open, retries exhausted


@dataclass(frozen=True, slots=True)
class RawDocument:
    """One stored byte-stream; mirrors a row of ``raw.source_document``."""

    source: str
    sha256: str
    size: int
    ext: str
    url: str
    fetched_at: dt.datetime
    http_status: int
    http_headers: Mapping[str, str]
    business_date: dt.date | None
    published_at: dt.datetime | None
    storage_key: str
    doc_id: int | None = None  # set by a catalog that assigns ids (Postgres)

    def to_meta(self) -> dict[str, Any]:
        return {
            "schema_version": META_SCHEMA_VERSION,
            "source": self.source,
            "sha256": self.sha256,
            "bytes": self.size,
            "ext": self.ext,
            "url": self.url,
            "fetched_at": to_utc(self.fetched_at).isoformat(),
            "http_status": self.http_status,
            "http_headers": dict(sorted(self.http_headers.items())),
            "business_date": self.business_date.isoformat() if self.business_date else None,
            "published_at": (to_utc(self.published_at).isoformat() if self.published_at else None),
            "storage_key": self.storage_key,
        }

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> RawDocument:
        if meta.get("schema_version") != META_SCHEMA_VERSION:
            raise RawStoreError(f"unsupported meta schema_version: {meta.get('schema_version')!r}")
        business_date = meta["business_date"]
        published_at = meta["published_at"]
        return cls(
            source=meta["source"],
            sha256=meta["sha256"],
            size=meta["bytes"],
            ext=meta["ext"],
            url=meta["url"],
            fetched_at=parse_iso(meta["fetched_at"]),
            http_status=meta["http_status"],
            http_headers=dict(meta["http_headers"]),
            business_date=dt.date.fromisoformat(business_date) if business_date else None,
            published_at=parse_iso(published_at) if published_at else None,
            storage_key=meta["storage_key"],
        )


@dataclass(frozen=True, slots=True)
class FetchLogEntry:
    """One fetch attempt. ``sha256``/``size`` are set only when a body was received."""

    source: str
    url: str
    business_date: dt.date | None
    fetched_at: dt.datetime
    http_status: int | None
    outcome: FetchOutcome
    sha256: str | None = None
    size: int | None = None
    detail: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "url": self.url,
            "business_date": self.business_date.isoformat() if self.business_date else None,
            "fetched_at": to_utc(self.fetched_at).isoformat(),
            "http_status": self.http_status,
            "outcome": self.outcome.value,
            "sha256": self.sha256,
            "bytes": self.size,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class PutResult:
    document: RawDocument
    deduplicated: bool


class BlobBackend(Protocol):
    """Write-once object storage."""

    def exists(self, key: str) -> bool: ...

    def read(self, key: str) -> bytes: ...

    def write_new(self, key: str, data: bytes) -> bool:
        """Store ``data`` under ``key`` unless the key exists. True if this call wrote it."""
        ...

    def uri(self, key: str) -> str: ...


class RawCatalog(Protocol):
    """Index of stored documents plus the fetch log."""

    def find(self, source: str, sha256: str) -> RawDocument | None: ...

    def find_by_date(self, source: str, business_date: dt.date) -> list[RawDocument]: ...

    def register(self, document: RawDocument) -> RawDocument:
        """Record ``document`` if ``(source, sha256)`` is new; return the stored record."""
        ...

    def log_fetch(self, entry: FetchLogEntry) -> None: ...


def _check_key(key: str) -> None:
    parts = key.split("/")
    if key.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in key:
        raise RawStoreError(f"unsafe storage key: {key!r}")


class LocalBackend:
    """Files under one root directory. Writes are atomic and never replace a file."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def _path(self, key: str) -> Path:
        _check_key(key)
        return self._root / key

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def write_new(self, key: str, data: bytes) -> bool:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            tmp.chmod(0o444)
            try:
                # link() fails if the target exists, so a concurrent writer cannot be
                # overwritten; rename() would replace it silently.
                path.hardlink_to(tmp)
            except FileExistsError:
                return False
            return True
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    def uri(self, key: str) -> str:
        return self._path(key).resolve().as_uri()


class LocalCatalog:
    """File catalog for a :class:`LocalBackend` root: no database needed.

    ``_index/{source}/{sha256}.json`` holds the meta record, so lookup by hash does not
    depend on the date the document was filed under. The fetch log is one JSON-lines file
    per UTC day under ``_fetch_log/``.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    def _index_path(self, source: str, sha256: str) -> Path:
        return self._root / "_index" / source / f"{sha256}.json"

    def find(self, source: str, sha256: str) -> RawDocument | None:
        path = self._index_path(source, sha256)
        if not path.is_file():
            return None
        return RawDocument.from_meta(json.loads(path.read_bytes()))

    def find_by_date(self, source: str, business_date: dt.date) -> list[RawDocument]:
        folder = self._root / source / business_date.strftime("%Y/%m/%d")
        if not folder.is_dir():
            return []
        found = (
            RawDocument.from_meta(json.loads(p.read_bytes())) for p in folder.glob("*.meta.json")
        )
        # Oldest first, so the last element is the latest version the source served.
        return sorted(
            (d for d in found if d.business_date == business_date),
            key=lambda d: (d.fetched_at, d.sha256),
        )

    def register(self, document: RawDocument) -> RawDocument:
        existing = self.find(document.source, document.sha256)
        if existing is not None:
            return existing
        path = self._index_path(document.source, document.sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as fh:
                fh.write(canonical_json(document.to_meta()))
        except FileExistsError:  # pragma: no cover - lost a race; the winner's record stands
            found = self.find(document.source, document.sha256)
            if found is None:
                raise
            return found
        return document

    def log_fetch(self, entry: FetchLogEntry) -> None:
        day = to_utc(entry.fetched_at).date().isoformat()
        path = self._root / "_fetch_log" / f"{day}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            fh.write(canonical_json(entry.to_json()) + b"\n")

    def read_fetch_log(self, day: dt.date) -> list[dict[str, Any]]:
        path = self._root / "_fetch_log" / f"{day.isoformat()}.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def clean_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Lower-case header names and drop anything that can carry session material."""
    if not headers:
        return {}
    return {k.lower(): v for k, v in sorted(headers.items()) if k.lower() not in _DROPPED_HEADERS}


class RawStore:
    """Content-addressed store: a blob backend plus a catalog."""

    def __init__(self, backend: BlobBackend, catalog: RawCatalog) -> None:
        self._backend = backend
        self._catalog = catalog

    @property
    def catalog(self) -> RawCatalog:
        return self._catalog

    @staticmethod
    def storage_key(source: str, day: dt.date, sha256: str, ext: str) -> str:
        return f"{source}/{day:%Y/%m/%d}/{sha256}.{ext}"

    def put(
        self,
        *,
        source: str,
        content: bytes,
        ext: str,
        url: str,
        fetched_at: dt.datetime,
        http_status: int = 200,
        http_headers: Mapping[str, str] | None = None,
        business_date: dt.date | None = None,
        published_at: dt.datetime | None = None,
    ) -> PutResult:
        """Store ``content`` once. Re-storing known bytes returns the first record."""
        if not _SOURCE_RE.fullmatch(source):
            raise RawStoreError(f"invalid source name: {source!r}")
        if not _EXT_RE.fullmatch(ext):
            raise RawStoreError(f"invalid extension: {ext!r}")
        if not content:
            raise RawStoreError(f"refusing to store an empty body for {source} {url}")
        fetched_at = to_utc(fetched_at)
        published_at = to_utc(published_at) if published_at else None
        digest = sha256_hex(content)

        existing = self._catalog.find(source, digest)
        if existing is not None:
            if not self._backend.exists(existing.storage_key):  # lost with a disk
                self._write(existing, content)
            self._catalog.log_fetch(
                FetchLogEntry(
                    source=source,
                    url=url,
                    business_date=business_date,
                    fetched_at=fetched_at,
                    http_status=http_status,
                    outcome=FetchOutcome.DUPLICATE,
                    sha256=digest,
                    size=len(content),
                    detail=_duplicate_detail(existing, business_date),
                )
            )
            return PutResult(existing, deduplicated=True)

        # Undated documents (circulars, masters) are filed under the IST fetch date.
        day = business_date or ist_date(fetched_at)
        key = self.storage_key(source, day, digest, ext)
        document = RawDocument(
            source=source,
            sha256=digest,
            size=len(content),
            ext=ext,
            url=url,
            fetched_at=fetched_at,
            http_status=http_status,
            http_headers=clean_headers(http_headers),
            business_date=business_date,
            published_at=published_at,
            storage_key=key,
        )
        self._write(document, content)
        registered = self._catalog.register(document)
        self._catalog.log_fetch(
            FetchLogEntry(
                source=source,
                url=url,
                business_date=business_date,
                fetched_at=fetched_at,
                http_status=http_status,
                outcome=FetchOutcome.STORED,
                sha256=digest,
                size=len(content),
            )
        )
        return PutResult(registered, deduplicated=False)

    def _write(self, document: RawDocument, content: bytes) -> None:
        key = document.storage_key
        if not self._backend.write_new(key, content) and (
            sha256_hex(self._backend.read(key)) != document.sha256
        ):
            # A blob without a catalog record: an earlier run died between the two writes.
            # Same bytes means the write already happened; anything else is corruption.
            raise RawIntegrityError(f"{key} exists with different content")
        meta_key = key.removesuffix(f".{document.ext}") + ".meta.json"
        self._backend.write_new(meta_key, canonical_json(document.to_meta()))

    def record_miss(
        self,
        *,
        source: str,
        url: str,
        fetched_at: dt.datetime,
        outcome: FetchOutcome,
        http_status: int | None = None,
        business_date: dt.date | None = None,
        detail: str | None = None,
    ) -> None:
        """Log a fetch that stored nothing (404, rejected body, transport error)."""
        if outcome in (FetchOutcome.STORED, FetchOutcome.DUPLICATE):
            raise RawStoreError("record_miss is for fetches that stored nothing")
        self._catalog.log_fetch(
            FetchLogEntry(
                source=source,
                url=url,
                business_date=business_date,
                fetched_at=to_utc(fetched_at),
                http_status=http_status,
                outcome=outcome,
                detail=detail,
            )
        )

    def find(self, source: str, sha256: str) -> RawDocument | None:
        return self._catalog.find(source, sha256)

    def find_by_date(self, source: str, business_date: dt.date) -> list[RawDocument]:
        """Without those whose bytes were lost with a disk: they have to be fetched again."""
        found = self._catalog.find_by_date(source, business_date)
        return [document for document in found if self._backend.exists(document.storage_key)]

    def read(self, document: RawDocument) -> bytes:
        """The document's bytes, verified against its sha256 on every read."""
        data = self._backend.read(document.storage_key)
        if sha256_hex(data) != document.sha256:
            raise RawIntegrityError(f"{document.storage_key} does not match its sha256")
        return data

    def read_by_hash(self, source: str, sha256: str) -> bytes:
        if not _SHA_RE.fullmatch(sha256):
            raise RawStoreError(f"not a sha256: {sha256!r}")
        document = self._catalog.find(source, sha256)
        if document is None:
            raise RawNotFoundError(f"{source} {sha256} is not in the catalog")
        return self.read(document)

    def uri(self, document: RawDocument) -> str:
        return self._backend.uri(document.storage_key)


def _duplicate_detail(existing: RawDocument, requested: dt.date | None) -> str | None:
    if existing.business_date != requested:
        return f"same bytes already stored for business_date={existing.business_date}"
    return None


def manifest_entries(documents: Iterable[RawDocument]) -> dict[str, str]:
    """``storage_key -> sha256`` for a run manifest, sorted by key."""
    entries: dict[str, str] = {}
    for document in documents:
        known = entries.setdefault(document.storage_key, document.sha256)
        if known != document.sha256:
            raise RawStoreError(f"two hashes for {document.storage_key}")
    return dict(sorted(entries.items()))
