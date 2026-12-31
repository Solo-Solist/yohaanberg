"""S3 blob backend for the RAW store (ticket P1-01).

The client is injected (``boto3.client("s3")`` in production) so this module needs no AWS
dependency and no credentials at import time. Writes use ``If-None-Match: *``: S3 rejects
the put when the key exists, which gives the same write-once guarantee as the local
backend. Buckets should also have versioning and object lock enabled (spec 11). With
``retention`` nobody can delete the object or shorten the time, not even the account's root
user (Object Lock in compliance mode; the bucket must have been created with it).
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Protocol

from bt.common.timeutil import SystemClock
from bt.data.store.raw import RawStoreError, _check_key

_MISSING = frozenset({"404", "NoSuchKey", "NotFound"})
_EXISTS = frozenset({"PreconditionFailed", "412", "ConditionalRequestConflict"})


class S3Client(Protocol):
    """The three calls used, as boto3 spells them."""

    def put_object(self, **kwargs: Any) -> Any: ...

    def get_object(self, **kwargs: Any) -> Any: ...

    def head_object(self, **kwargs: Any) -> Any: ...


def _error_code(exc: Exception) -> str | None:
    """Error code of a botocore ``ClientError`` without importing botocore."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    code = response.get("Error", {}).get("Code")
    return str(code) if code is not None else None


class S3Backend:
    def __init__(
        self,
        client: S3Client,
        bucket: str,
        prefix: str = "",
        retention: dt.timedelta | None = None,
    ) -> None:
        if not bucket:
            raise RawStoreError("S3 bucket name is empty")
        self._client = client
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._retention = retention

    def _key(self, key: str) -> str:
        _check_key(key)
        return f"{self._prefix}/{key}" if self._prefix else key

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=self._key(key))
        except Exception as exc:
            if _error_code(exc) in _MISSING:
                return False
            raise
        return True

    def read(self, key: str) -> bytes:
        response = self._client.get_object(Bucket=self._bucket, Key=self._key(key))
        data = response["Body"].read()
        if not isinstance(data, bytes):
            raise RawStoreError(f"S3 returned {type(data).__name__} for {key}, expected bytes")
        return data

    def write_new(self, key: str, data: bytes) -> bool:
        lock: dict[str, Any] = {}
        if self._retention is not None:
            lock = {
                "ObjectLockMode": "COMPLIANCE",
                "ObjectLockRetainUntilDate": SystemClock().now() + self._retention,
                "ChecksumAlgorithm": "SHA256",  # S3 refuses a lock without a checksum
            }
        try:
            self._client.put_object(
                Bucket=self._bucket, Key=self._key(key), Body=data, IfNoneMatch="*", **lock
            )
        except Exception as exc:
            if _error_code(exc) in _EXISTS:
                return False
            raise
        return True

    def uri(self, key: str) -> str:
        return f"s3://{self._bucket}/{self._key(key)}"
