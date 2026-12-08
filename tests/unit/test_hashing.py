from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum
from pathlib import Path, PurePosixPath

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.common.hashing import canonical_json, hash_object, sha256_file, sha256_hex
from bt.common.timeutil import IST, UTC


class Colour(StrEnum):
    RED = "red"


def test_known_answer() -> None:
    assert canonical_json({"b": 1, "a": [True, None, "x"]}) == b'{"a":[true,null,"x"],"b":1}'
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_key_order_and_number_spelling_do_not_change_the_hash() -> None:
    assert hash_object({"a": 1, "b": 2.0}) == hash_object({"b": 2, "a": 1.0})
    assert hash_object({"a": 0.1}) != hash_object({"a": 0.2})


def test_scalar_normalisation() -> None:
    instant = dt.datetime(2026, 1, 1, 5, 30, tzinfo=IST)
    out = canonical_json(
        {
            "when": instant,
            "day": dt.date(2026, 1, 1),
            "dec": Decimal("1.50"),
            "enum": Colour.RED,
            "path": PurePosixPath("a/b"),
            "set": {3, 1, 2},
            "tuple": (1, 2),
            5: "int key",
        }
    )
    assert out == (
        b'{"5":"int key","day":"2026-01-01","dec":"1.5","enum":"red","path":"a/b",'
        b'"set":[1,2,3],"tuple":[1,2],"when":"2026-01-01T00:00:00+00:00"}'
    )
    assert canonical_json(instant) == canonical_json(instant.astimezone(UTC))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object(), {1: "a", "1": "b"}])
def test_unhashable_inputs_raise(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        canonical_json(bad)


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValueError, match="naive"):
        canonical_json(dt.datetime(2026, 1, 1))  # noqa: DTZ001


_json = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=12,
)


@given(_json)
def test_canonical_json_is_deterministic(value: object) -> None:
    assert canonical_json(value) == canonical_json(value)


@given(st.dictionaries(st.text(), st.integers(), max_size=6))
def test_dict_insertion_order_is_irrelevant(value: dict[str, int]) -> None:
    assert hash_object(value) == hash_object(dict(reversed(list(value.items()))))


def test_sha256_file(tmp_path: Path) -> None:
    file = tmp_path / "x.bin"
    file.write_bytes(b"abc" * 1_000_000)
    assert sha256_file(file) == sha256_hex(b"abc" * 1_000_000)
