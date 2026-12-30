from __future__ import annotations

import dataclasses
import datetime as dt
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from bt.common import manifest as m
from bt.common.errors import ConfigError, NaiveDatetimeError
from bt.common.hashing import sha256_hex
from bt.common.settings import Settings
from bt.common.timeutil import IST, UTC, SystemClock
from bt.data.store import open_raw_store
from bt.data.store.raw import (
    FetchOutcome,
    LocalBackend,
    LocalCatalog,
    RawDocument,
    RawIntegrityError,
    RawNotFoundError,
    RawStore,
    RawStoreError,
    clean_headers,
    manifest_entries,
)
from bt.data.store.s3 import S3Backend

T0 = dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC)
D0 = dt.date(2024, 7, 8)
BODY = b"TradDt,BizDt\n2024-07-08,2024-07-08\n"
URL = "https://archive.example/content/cm/file.csv.zip"


def make_store(root: Path) -> tuple[RawStore, LocalCatalog]:
    catalog = LocalCatalog(root)
    return RawStore(LocalBackend(root), catalog), catalog


def put(store: RawStore, body: bytes = BODY, **kw: Any) -> Any:
    args: dict[str, Any] = {
        "source": "NSE_CM_UDIFF",
        "content": body,
        "ext": "csv.zip",
        "url": URL,
        "fetched_at": T0,
        "business_date": D0,
    }
    args.update(kw)
    return store.put(**args)


def test_put_writes_blob_and_meta_at_the_spec_path(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    result = put(store, http_headers={"Last-Modified": "x", "Set-Cookie": "session=1"})
    doc = result.document
    digest = sha256_hex(BODY)

    assert not result.deduplicated
    assert doc.sha256 == digest
    assert doc.size == len(BODY)
    assert doc.storage_key == f"NSE_CM_UDIFF/2024/07/08/{digest}.csv.zip"
    assert (tmp_path / doc.storage_key).read_bytes() == BODY
    meta = json.loads((tmp_path / f"NSE_CM_UDIFF/2024/07/08/{digest}.meta.json").read_bytes())
    assert meta["sha256"] == digest
    assert meta["bytes"] == len(BODY)
    assert meta["business_date"] == "2024-07-08"
    assert meta["fetched_at"] == "2024-07-08T13:00:00+00:00"
    assert meta["http_headers"] == {"last-modified": "x"}  # cookies are never persisted
    assert store.read(doc) == BODY
    assert store.read_by_hash("NSE_CM_UDIFF", digest) == BODY
    assert store.uri(doc).startswith("file://")


def test_refetch_of_same_file_dedupes(tmp_path: Path) -> None:
    store, catalog = make_store(tmp_path)
    first = put(store)
    blob = tmp_path / first.document.storage_key
    mtime = blob.stat().st_mtime_ns

    second = put(store, fetched_at=T0 + dt.timedelta(hours=1))

    assert second.deduplicated
    assert second.document == first.document  # the first record stands, incl. fetched_at
    assert blob.stat().st_mtime_ns == mtime
    assert len(list(tmp_path.glob("NSE_CM_UDIFF/**/*.csv.zip"))) == 1
    log = catalog.read_fetch_log(D0)
    assert [e["outcome"] for e in log] == ["STORED", "DUPLICATE"]
    assert {e["sha256"] for e in log} == {first.document.sha256}


def test_a_file_that_was_lost_with_a_disk_is_stored_again(tmp_path: Path) -> None:
    """The catalog comes back as it was in the last second, the files in the last minute."""
    store, _ = make_store(tmp_path)
    first = put(store).document
    blob = tmp_path / first.storage_key
    meta = next(blob.parent.glob("*.meta.json"))
    said = meta.read_bytes()
    blob.unlink()
    assert store.find_by_date("NSE_CM_UDIFF", D0) == []
    meta.unlink()

    again = put(store, fetched_at=T0 + dt.timedelta(hours=1))

    assert (again.document, again.deduplicated) == (first, True)
    assert store.read(first) == BODY
    assert meta.read_bytes() == said
    assert store.find_by_date("NSE_CM_UDIFF", D0) == [first]


def test_stale_copy_for_another_date_is_flagged_not_stored(tmp_path: Path) -> None:
    store, catalog = make_store(tmp_path)
    first = put(store)
    holiday = dt.date(2024, 7, 9)

    again = put(store, business_date=holiday)

    assert again.deduplicated
    assert again.document.business_date == D0
    assert store.find_by_date("NSE_CM_UDIFF", holiday) == []
    assert store.find_by_date("NSE_CM_UDIFF", D0) == [first.document]
    assert "business_date=2024-07-08" in catalog.read_fetch_log(D0)[-1]["detail"]


def test_same_bytes_under_two_sources_are_two_documents(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    a = put(store)
    b = put(store, source="NSE_FO_UDIFF")
    assert not b.deduplicated
    assert a.document.storage_key != b.document.storage_key
    assert store.find("NSE_FO_UDIFF", a.document.sha256) == b.document


def test_undated_document_is_filed_under_ist_fetch_date(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    late = dt.datetime(2024, 7, 8, 20, 0, tzinfo=UTC)  # 01:30 IST next day
    doc = put(store, business_date=None, fetched_at=late).document
    assert doc.business_date is None
    assert doc.storage_key.startswith("NSE_CM_UDIFF/2024/07/09/")


def test_timestamps_are_stored_in_utc_and_naive_is_rejected(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    doc = put(
        store,
        fetched_at=dt.datetime(2024, 7, 8, 18, 30, tzinfo=IST),
        published_at=dt.datetime(2024, 7, 8, 18, 0, tzinfo=IST),
    ).document
    assert doc.fetched_at == T0
    assert doc.fetched_at.utcoffset() == dt.timedelta(0)
    assert doc.published_at == dt.datetime(2024, 7, 8, 12, 30, tzinfo=UTC)
    with pytest.raises(NaiveDatetimeError):
        put(store, body=b"other", fetched_at=dt.datetime(2024, 7, 8, 13, 0))  # noqa: DTZ001


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "nse"),
        ("source", "NSE CM"),
        ("source", "../X"),
        ("ext", "CSV"),
        ("ext", "../csv"),
        ("ext", ""),
        ("content", b""),
    ],
)
def test_put_rejects_bad_input(tmp_path: Path, field: str, value: Any) -> None:
    store, _ = make_store(tmp_path)
    with pytest.raises(RawStoreError):
        put(store, **{"body" if field == "content" else field: value})
    assert not list(tmp_path.glob("**/*.csv.zip"))


def test_tampered_blob_fails_on_read(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    doc = put(store).document
    blob = tmp_path / doc.storage_key
    blob.chmod(0o644)
    blob.write_bytes(b"tampered")
    with pytest.raises(RawIntegrityError):
        store.read(doc)


def test_orphan_blob_from_a_crashed_run_is_adopted_only_if_identical(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    digest = sha256_hex(BODY)
    key = RawStore.storage_key("NSE_CM_UDIFF", D0, digest, "csv.zip")
    backend = LocalBackend(tmp_path)

    assert backend.write_new(key, BODY)  # blob written, catalog never updated
    adopted = put(store)
    assert not adopted.deduplicated
    assert store.read(adopted.document) == BODY

    other = sha256_hex(b"other")
    bad_key = RawStore.storage_key("NSE_CM_UDIFF", D0, other, "csv.zip")
    assert backend.write_new(bad_key, b"not what the name says")
    with pytest.raises(RawIntegrityError):
        put(store, body=b"other")


def test_backend_never_overwrites_and_rejects_unsafe_keys(tmp_path: Path) -> None:
    backend = LocalBackend(tmp_path)
    assert backend.root == tmp_path
    assert backend.write_new("A/1.bin", b"one")
    assert not backend.write_new("A/1.bin", b"two")
    assert backend.read("A/1.bin") == b"one"
    assert backend.exists("A/1.bin")
    assert not backend.exists("A/2.bin")
    assert not list(tmp_path.glob("A/.tmp-*"))
    for key in ("/etc/passwd", "A/../../x", "A//x", "A\\x", ""):
        with pytest.raises(RawStoreError):
            backend.write_new(key, b"x")


def test_record_miss_logs_without_storing(tmp_path: Path) -> None:
    store, catalog = make_store(tmp_path)
    store.record_miss(
        source="NSE_CM_UDIFF",
        url=URL,
        fetched_at=T0,
        outcome=FetchOutcome.NOT_FOUND,
        http_status=404,
        business_date=D0,
    )
    (entry,) = catalog.read_fetch_log(D0)
    assert (entry["outcome"], entry["http_status"], entry["sha256"]) == ("NOT_FOUND", 404, None)
    assert catalog.read_fetch_log(dt.date(2000, 1, 1)) == []
    with pytest.raises(RawStoreError):
        store.record_miss(source="X", url=URL, fetched_at=T0, outcome=FetchOutcome.STORED)


def test_lookup_errors(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path)
    assert store.find("NSE_CM_UDIFF", "0" * 64) is None
    with pytest.raises(RawNotFoundError):
        store.read_by_hash("NSE_CM_UDIFF", "0" * 64)
    with pytest.raises(RawStoreError):
        store.read_by_hash("NSE_CM_UDIFF", "zz")
    with pytest.raises(RawStoreError, match="schema_version"):
        RawDocument.from_meta({"schema_version": 99})


def test_manifest_lists_raw_hashes(tmp_path: Path) -> None:
    store, _ = make_store(tmp_path / "raw")
    docs = [put(store).document, put(store, body=b"second file").document]
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    entries = manifest_entries([*docs, docs[0]])
    manifest = m.RunManifest(
        run_kind="ingest",
        git_sha="a" * 40,
        git_dirty=False,
        config_hash="b" * 64,
        release_id=None,
        seeds={},
        params={},
        python="3.12",
        platform="test",
        packages={},
        inputs=entries,
        outputs={},
    )
    m.write_manifest(run_dir, manifest)

    listed = m.read_manifest(run_dir).inputs
    assert listed == {d.storage_key: d.sha256 for d in docs}
    assert list(listed) == sorted(listed)
    with pytest.raises(RawStoreError):
        manifest_entries([docs[0], dataclasses.replace(docs[0], sha256="f" * 64)])


def test_clean_headers() -> None:
    assert clean_headers(None) == {}
    assert clean_headers({"ETag": "1", "Authorization": "x", "Cookie": "y"}) == {"etag": "1"}


# --- S3 backend against an in-memory client that behaves like boto3 -----------------


class _ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _Body:
    def __init__(self, data: Any) -> None:
        self._data = data

    def read(self) -> Any:
        return self._data


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], Any] = {}
        self.fail_with: Exception | None = None

    def put_object(self, **kw: Any) -> Any:
        if self.fail_with:
            raise self.fail_with
        key = (kw["Bucket"], kw["Key"])
        if kw.get("IfNoneMatch") == "*" and key in self.objects:
            raise _ClientError("PreconditionFailed")
        self.objects[key] = kw["Body"]
        return {}

    def get_object(self, **kw: Any) -> Any:
        return {"Body": _Body(self.objects[(kw["Bucket"], kw["Key"])])}

    def head_object(self, **kw: Any) -> Any:
        if self.fail_with:
            raise self.fail_with
        if (kw["Bucket"], kw["Key"]) not in self.objects:
            raise _ClientError("404")
        return {}


def test_s3_backend_is_write_once(tmp_path: Path) -> None:
    client = FakeS3()
    backend = S3Backend(client, "bucket", "/raw/")
    store = RawStore(backend, LocalCatalog(tmp_path))

    first = put(store)
    second = put(store)

    key = f"raw/{first.document.storage_key}"
    assert client.objects[("bucket", key)] == BODY
    assert ("bucket", key.replace(".csv.zip", ".meta.json")) in client.objects
    assert second.deduplicated
    assert not backend.write_new(first.document.storage_key, b"other")
    assert backend.exists(first.document.storage_key)
    assert not backend.exists("NSE_CM_UDIFF/none.bin")
    assert store.uri(first.document) == f"s3://bucket/{key}"
    assert store.read(first.document) == BODY
    assert S3Backend(client, "b").uri("A/x") == "s3://b/A/x"


def test_s3_backend_locks_what_must_be_kept() -> None:
    calls: list[dict[str, Any]] = []

    class Recorder(FakeS3):
        def put_object(self, **kw: Any) -> Any:
            calls.append(kw)
            return super().put_object(**kw)

    S3Backend(Recorder(), "b").write_new("A/x", b"1")
    S3Backend(Recorder(), "b", retention=dt.timedelta(days=10)).write_new("A/x", b"1")
    plain, locked = calls
    assert plain == {"Bucket": "b", "Key": "A/x", "Body": b"1", "IfNoneMatch": "*"}
    until = locked.pop("ObjectLockRetainUntilDate") - SystemClock().now()
    assert dt.timedelta(days=9, hours=23) < until <= dt.timedelta(days=10)
    assert locked == plain | {"ObjectLockMode": "COMPLIANCE", "ChecksumAlgorithm": "SHA256"}


def test_s3_backend_surfaces_real_errors() -> None:
    client = FakeS3()
    backend = S3Backend(client, "bucket")
    client.fail_with = _ClientError("AccessDenied")
    with pytest.raises(_ClientError):
        backend.write_new("A/x", b"1")
    with pytest.raises(_ClientError):
        backend.exists("A/x")
    client.fail_with = RuntimeError("network")
    with pytest.raises(RuntimeError):
        backend.exists("A/x")
    client.fail_with = None
    client.objects[("bucket", "A/y")] = "not bytes"
    with pytest.raises(RawStoreError):
        backend.read("A/y")
    with pytest.raises(RawStoreError):
        S3Backend(client, "")


# --- factory ---------------------------------------------------------------------------


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    return Settings(_env_file=None, raw_root=tmp_path, **kw)  # type: ignore[call-arg]


def test_open_raw_store_local(tmp_path: Path) -> None:
    store = open_raw_store(_settings(tmp_path))
    assert isinstance(store.catalog, LocalCatalog)
    assert put(store).document.storage_key.startswith("NSE_CM_UDIFF/")


def test_open_raw_store_s3_requirements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError, match="BT_RAW_S3_BUCKET"):
        open_raw_store(_settings(tmp_path, raw_backend="s3"))
    with pytest.raises(ConfigError, match="Postgres catalog"):
        open_raw_store(_settings(tmp_path, raw_backend="s3", raw_s3_bucket="b"))

    conn: Any = object()
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(ConfigError, match="boto3"):
        open_raw_store(_settings(tmp_path, raw_backend="s3", raw_s3_bucket="b"), conn)

    fake = types.ModuleType("boto3")
    fake.client = lambda name: FakeS3()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake)
    store = open_raw_store(_settings(tmp_path, raw_backend="s3", raw_s3_bucket="b"), conn)
    assert type(store.catalog).__name__ == "PgRawCatalog"
    local_pg = open_raw_store(_settings(tmp_path), conn)
    assert type(local_pg.catalog).__name__ == "PgRawCatalog"
