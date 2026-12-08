"""Rule Q21 and the monthly re-download (spec 02 s8): are the stored files still the files.

- ``q21_reverify``: re-hash a sample of stored documents; a mismatch is bit rot or
  tampering and blocks.
- ``reissue_check``: compare a fresh download of a historical date with what was stored;
  a difference is a silent re-issue by the source, which becomes a revision.

The sample is a pure function of the document hash and a period label (``2024-W10``), so
a run can be repeated and every document is drawn sooner or later.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from bt.common.hashing import sha256_hex
from bt.data.quality.result import CheckResult, Severity, result
from bt.data.store.raw import RawDocument, RawStore, RawStoreError

_BUCKETS = 10_000


def in_sample(sha256: str, period: str, fraction: float) -> bool:
    """True for about ``fraction`` of all hashes; which ones changes with ``period``."""
    draw = int(sha256_hex(f"{period}:{sha256}".encode())[:8], 16) % _BUCKETS
    return draw < round(fraction * _BUCKETS)


def week_label(day: dt.date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def sample(documents: Iterable[RawDocument], period: str, fraction: float) -> list[RawDocument]:
    return [d for d in documents if in_sample(d.sha256, period, fraction)]


def q21_reverify(
    store: RawStore, documents: Sequence[RawDocument], day: dt.date, *, fraction: float
) -> CheckResult:
    """Read each sampled document again and compare it with its recorded hash."""
    chosen = sample(documents, week_label(day), fraction)
    bad: list[dict[str, Any]] = []
    for document in chosen:
        try:
            store.read(document)  # verifies the hash
        except (RawStoreError, OSError, KeyError) as exc:
            bad.append(
                {
                    "source": document.source,
                    "storage_key": document.storage_key,
                    "sha256": document.sha256,
                    "problem": f"{type(exc).__name__}: {exc}",
                }
            )
    note = None if chosen else f"no document of {len(documents)} fell in this week's sample"
    return result("Q21", "raw", day, Severity.BLOCK, bad, len(chosen), note)


def reissue_check(
    stored: Mapping[tuple[str, dt.date], Sequence[RawDocument]],
    refetched: Mapping[tuple[str, dt.date], str],
    day: dt.date,
) -> CheckResult:
    """A date downloaded again must give bytes that are already stored for it.

    ``stored`` maps ``(source, business date)`` to its documents, ``refetched`` maps the
    same key to the sha256 of today's download.
    """
    bad = [
        {
            "source": source,
            "business_date": business_date,
            "stored": sorted(d.sha256 for d in stored.get((source, business_date), ())),
            "refetched": digest,
        }
        for (source, business_date), digest in sorted(refetched.items())
        if digest not in {d.sha256 for d in stored.get((source, business_date), ())}
    ]
    return result("REISSUE", "raw", day, Severity.WARN, bad, len(refetched))
