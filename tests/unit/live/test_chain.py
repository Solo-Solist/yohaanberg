"""Canonical JSON (RFC 8785) and the stored heads. The chain itself needs the database:
tests/integration/test_signal_log.py."""

from __future__ import annotations

import datetime as dt
import json
import random
import struct
from decimal import Decimal
from pathlib import Path

import pytest

from bt.data.store.raw import LocalBackend
from bt.live.chain import Anchor, canonical, read_anchors, write_anchor

# RFC 8785, appendix B
SAMPLES = {
    "0000000000000000": "0",
    "8000000000000000": "0",
    "0000000000000001": "5e-324",
    "8000000000000001": "-5e-324",
    "7fefffffffffffff": "1.7976931348623157e+308",
    "ffefffffffffffff": "-1.7976931348623157e+308",
    "4340000000000000": "9007199254740992",
    "c340000000000000": "-9007199254740992",
    "4430000000000000": "295147905179352830000",
    "44b52d02c7e14af5": "9.999999999999997e+22",
    "44b52d02c7e14af6": "1e+23",
    "44b52d02c7e14af7": "1.0000000000000001e+23",
    "444b1ae4d6e2ef4e": "999999999999999700000",
    "444b1ae4d6e2ef4f": "999999999999999900000",
    "444b1ae4d6e2ef50": "1e+21",
    "3eb0c6f7a0b5ed8c": "9.999999999999997e-7",
    "3eb0c6f7a0b5ed8d": "0.000001",
    "41b3de4355555553": "333333333.3333332",
    "41b3de4355555554": "333333333.33333325",
    "41b3de4355555555": "333333333.3333333",
    "41b3de4355555556": "333333333.3333334",
    "41b3de4355555557": "333333333.33333343",
    "becbf647612f3696": "-0.0000033333333333333333",
    "43143ff3c1cb0959": "1424953923781206.2",
}


def number(value: float) -> Decimal:
    return Decimal(repr(value))


@pytest.mark.parametrize(("bits", "text"), SAMPLES.items())
def test_numbers_as_in_the_standard(bits: str, text: str) -> None:
    (value,) = struct.unpack(">d", bytes.fromhex(bits))
    assert canonical(number(value)) == text


def test_numbers_keep_their_value_and_every_digit() -> None:
    rng = random.Random(1)
    for _ in range(2000):
        value = rng.uniform(-1, 1) * 10.0 ** rng.randint(-30, 30)
        assert float(canonical(number(value))) == value
    assert canonical(Decimal("0.12345678901234567890123")) == "0.12345678901234567890123"
    assert canonical(Decimal("1.500")) == canonical(Decimal("1.5")) == "1.5"
    assert canonical(12_000) == "12000"
    with pytest.raises(ValueError, match="no JSON form"):
        canonical(Decimal("NaN"))


def test_text_order_and_types() -> None:
    # U+1F600 is above U+FB33 as a character and below it in UTF-16
    value = {
        "\ufb33": 1,
        "\U0001f600": 2,
        "b": [True, None, []],
        "a": {"z": '\x01\n"\\/\x7f', "": {}},
    }
    assert canonical(value) == (
        '{"a":{"":{},"z":"\\u0001\\n\\"\\\\/\x7f"},"b":[true,null,[]],"\U0001f600":2,"\ufb33":1}'
    )
    assert json.loads(canonical(value)) == value
    with pytest.raises(TypeError):
        canonical(1.5)  # a float has lost digits already


def test_heads_are_stored_once_and_read_back(tmp_path: Path) -> None:
    store = LocalBackend(tmp_path)
    first = Anchor("live.x", dt.date(2026, 12, 29), 5, "ab" * 32)
    later = Anchor("live.x", dt.date(2026, 12, 30), 9, "cd" * 32)
    for anchor in (later, first, first):
        write_anchor([store], anchor)
    write_anchor([store], Anchor("live.other", first.date, 1, "ef" * 32))
    assert read_anchors(tmp_path, "live.x") == [first, later]
    assert read_anchors(tmp_path, "live.none") == []
