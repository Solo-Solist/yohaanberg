"""Where check results and source revisions are kept: ``ops.dq_result``, ``ops.revision_log``."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable, Sequence
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from bt.common.hashing import canonical_json
from bt.data.quality.result import CheckResult, Severity
from bt.data.store.publish import DatasetSpec, Revision

ACCEPTED = "accepted by hand: "  # in front of the reason, in the note of a result


def _json(value: Any) -> Jsonb:
    """Decimals, dates and times in one fixed text form (as the run manifests use)."""
    return Jsonb(json.loads(canonical_json(value)))


class DqStore:
    """Results are appended, never updated: every run of a rule leaves its own row."""

    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def write(
        self,
        results: Iterable[CheckResult],
        *,
        run_at: dt.datetime,
        release_id: int | None = None,
    ) -> int:
        rows = [
            (
                run_at,
                r.check_id,
                r.dataset,
                r.business_date,
                r.severity.value,
                r.n_fail,
                r.n_checked,
                _json(list(r.sample)),
                r.note,
                release_id,
            )
            for r in results
        ]
        with self._conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO ops.dq_result (run_at, check_id, dataset, business_date, severity, "
                "n_fail, n_checked, sample_json, note, release_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
        return len(rows)

    def accepted(self, found: CheckResult) -> str | None:
        """What a person has said when they let exactly this finding into a release."""
        row = self._conn.execute(
            "SELECT note FROM ops.dq_result WHERE business_date = %s AND check_id = %s "
            "AND dataset = %s AND n_fail = %s AND n_checked = %s AND sample_json = %s "
            "AND release_id IS NOT NULL AND starts_with(note, %s) ORDER BY result_id DESC LIMIT 1",
            (
                found.business_date,
                found.check_id,
                found.dataset,
                found.n_fail,
                found.n_checked,
                _json(list(found.sample)),
                ACCEPTED,
            ),
        ).fetchone()
        return row[0].removeprefix(ACCEPTED) if row else None

    def failures(
        self, business_date: dt.date, *, severity: Severity | None = None
    ) -> list[tuple[str, str, str, int]]:
        """``(check_id, dataset, severity, n_fail)`` of the latest run of each rule that day."""
        found = self._conn.execute(
            "SELECT check_id, dataset, severity, n_fail FROM ("
            "SELECT DISTINCT ON (check_id, dataset) check_id, dataset, severity, n_fail "
            "FROM ops.dq_result WHERE business_date = %s "
            "ORDER BY check_id, dataset, run_at DESC, result_id DESC) latest "
            "WHERE n_fail > 0 AND (%s::text IS NULL OR severity = %s) "
            "ORDER BY check_id, dataset",
            (business_date, severity and severity.value, severity and severity.value),
        ).fetchall()
        return [(r[0], r[1], r[2], int(r[3])) for r in found]


class RevisionLog:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def write(
        self,
        spec: DatasetSpec,
        revisions: Sequence[Revision],
        *,
        release_id: int,
        logged_at: dt.datetime,
        note: str | None = None,
    ) -> int:
        """One row per revised key, in the release that carries the new values."""
        rows = [
            (
                logged_at,
                r.dataset,
                _json(dict(zip(spec.key, r.key, strict=True))),
                list(r.columns),
                release_id,
                "no longer in the file" if r.gone else note,
            )
            for r in revisions
        ]
        with self._conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO ops.revision_log (logged_at, dataset, row_key, columns, release_id, "
                "note) VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )
        return len(rows)

    def for_release(self, release_id: int) -> list[tuple[str, dict[str, Any], list[str]]]:
        found = self._conn.execute(
            "SELECT dataset, row_key, columns FROM ops.revision_log WHERE release_id = %s "
            "ORDER BY revision_id",
            (release_id,),
        ).fetchall()
        return [(r[0], r[1], list(r[2])) for r in found]
