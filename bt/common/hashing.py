"""Canonical serialisation and hashing, used for config hashes and run manifests."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePath
from typing import Any

from bt.common.timeutil import to_utc

_CHUNK = 1 << 20


def _normalise(obj: Any) -> Any:
    """Map ``obj`` onto JSON types with exactly one representation per value."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, Enum):
        return _normalise(obj.value)
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("NaN and infinity cannot be hashed canonically")
        # 1.0 and 1 must hash the same: YAML authors write either.
        return int(obj) if obj == int(obj) and abs(obj) < 2**53 else obj
    if isinstance(obj, Decimal):
        return format(obj.normalize(), "f")
    if isinstance(obj, dt.datetime):
        return to_utc(obj).isoformat()
    if isinstance(obj, (dt.date, dt.time)):
        return obj.isoformat()
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            skey = str(_normalise(key))
            if skey in out:
                raise ValueError(f"duplicate key after normalisation: {skey!r}")
            out[skey] = _normalise(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_normalise(v) for v in obj]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
    raise TypeError(f"cannot canonicalise {type(obj).__name__}")


def canonical_json(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON: sorted keys, no whitespace, normalised scalars."""
    return json.dumps(
        _normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_object(obj: Any) -> str:
    return sha256_hex(canonical_json(obj))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
