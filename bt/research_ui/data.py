"""What the research UI shows, as plain rows (ticket P2-16). No Streamlit in here.

Two sources: the Stage A reports that ``bt.factors.stage_a.save_report`` writes as JSON,
and the data-quality results in ``ops.dq_result``. Everything is read-only.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg

from bt.common.errors import BTError
from bt.factors.stage_a import REPORT_PREFIX

Row = dict[str, Any]
Outcome = Literal["PASS", "FAIL", "NOT JUDGED"]
_REPORT_KEYS = {"first", "last", "sessions", "primary_horizon", "status", "results", "notes"}


class ReportError(BTError):
    """A file in the reports directory is not a Stage A report."""


# ------------------------------------------------------------------- factor explorer


def list_reports(directory: Path) -> list[Path]:
    """The Stage A reports of a directory, newest first (the name carries the date)."""
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"{REPORT_PREFIX}*.json"), reverse=True)


def load_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReportError(f"{path.name} cannot be read as JSON: {error}") from error
    if not isinstance(report, dict) or not set(report) >= _REPORT_KEYS:
        raise ReportError(f"{path.name} is not a Stage A report")
    return report


def horizons(report: dict[str, Any]) -> list[int]:
    return sorted({int(result["horizon"]) for result in report["results"]})


def factor_names(report: dict[str, Any]) -> list[str]:
    return [str(status["factor"]) for status in report["status"]]


def factor_result(report: dict[str, Any], factor: str, horizon: int) -> dict[str, Any]:
    for result in report["results"]:
        if result["factor"] == factor and int(result["horizon"]) == horizon:
            found: dict[str, Any] = result
            return found
    raise ReportError(f"the report has no result for {factor} at {horizon} sessions")


def _percent(value: float | None) -> float | None:
    return None if value is None else 100.0 * value


def summary_rows(report: dict[str, Any], horizon: int) -> list[Row]:
    """One row per factor. The status is the one of the report's primary horizon, the
    statistics are those of ``horizon``."""
    rows = []
    for status in report["status"]:
        result = factor_result(report, status["factor"], horizon)
        rows.append(
            {
                "factor": status["factor"],
                "status": status["status"],
                "mean IC": result["ic"]["mean"],
                "ICIR": result["ic"]["icir"],
                "t (NW)": result["ic"]["t_nw"],
                "t (every h-th date)": result["ic"]["t_non_overlapping"],
                "monotonicity": result["monotonicity"],
                "spread p.a. (%)": _percent(result["spread_equal"]["annualised"]),
                "top decile turnover (%)": _percent(result["turnover_top"]),
                "half-life": result["half_life"],
                "coverage (%)": _percent(result["coverage"]),
                "dates": result["ic"]["observations"],
                "not live because": "; ".join(status["reasons"]),
            }
        )
    return rows


def decile_rows(result: dict[str, Any], weights: Literal["equal", "cap"]) -> list[Row]:
    """Mean forward return per decile in percent; a decile without a value is left out."""
    means = result["deciles_equal" if weights == "equal" else "deciles_cap"]
    return [
        {"decile": number, "mean forward return (%)": 100.0 * value}
        for number, value in enumerate(means, start=1)
        if value is not None
    ]


def decay_rows(result: dict[str, Any]) -> list[Row]:
    """Mean IC of the factor as it was ``lag`` sessions earlier, by rising lag."""
    return [
        {"lag": lag, "mean IC": result["decay"][str(lag)]}
        for lag in sorted(int(key) for key in result["decay"])
        if result["decay"][str(lag)] is not None
    ]


def slice_rows(result: dict[str, Any], key: Literal["sub_periods", "size", "regimes"]) -> list[Row]:
    return [
        {
            "": piece["label"],
            "mean IC": piece["mean_ic"],
            "t (NW)": piece["t_nw"],
            "dates": piece["observations"],
        }
        for piece in result[key]
    ]


# -------------------------------------------------------------------- data validation


@dataclass(frozen=True, slots=True)
class DqRow:
    check_id: str
    dataset: str
    severity: str
    n_fail: int
    n_checked: int
    note: str | None
    run_at: dt.datetime
    release_id: int | None

    @property
    def outcome(self) -> Outcome:
        """A rule that checked nothing and failed nothing was not judged: never a pass."""
        if self.n_fail > 0:
            return "FAIL"
        return "PASS" if self.n_checked > 0 else "NOT JUDGED"

    def as_row(self) -> Row:
        return {
            "rule": self.check_id,
            "dataset": self.dataset,
            "outcome": self.outcome,
            "severity": self.severity,
            "failed": self.n_fail,
            "checked": self.n_checked,
            "note": self.note or "",
            "run at (UTC)": self.run_at.astimezone(dt.UTC).strftime("%Y-%m-%d %H:%M"),
            "release": self.release_id,
        }


_LATEST = (
    "SELECT DISTINCT ON (business_date, check_id, dataset) business_date, check_id, dataset, "
    "severity, n_fail, n_checked, note, run_at, release_id FROM ops.dq_result "
    "WHERE business_date IS NOT NULL "
    "ORDER BY business_date, check_id, dataset, run_at DESC, result_id DESC"
)


def dq_dates(conn: psycopg.Connection[tuple[Any, ...]], limit: int = 60) -> list[dt.date]:
    """Business dates that have results, newest first."""
    found = conn.execute(
        "SELECT DISTINCT business_date FROM ops.dq_result WHERE business_date IS NOT NULL "
        "ORDER BY business_date DESC LIMIT %s",
        (limit,),
    ).fetchall()
    return [row[0] for row in found]


def dq_latest(conn: psycopg.Connection[tuple[Any, ...]], business_date: dt.date) -> list[DqRow]:
    """The latest run of each rule and dataset for one business date; failures first,
    blocking ones before warnings."""
    found = conn.execute(
        f"SELECT check_id, dataset, severity, n_fail, n_checked, note, run_at, release_id "  # noqa: S608 - constant SQL
        f"FROM ({_LATEST}) latest WHERE business_date = %s",
        (business_date,),
    ).fetchall()
    rows = [DqRow(r[0], r[1], r[2], int(r[3]), int(r[4]), r[5], r[6], r[7]) for r in found]
    rank = {"FAIL": 0, "NOT JUDGED": 1, "PASS": 2}
    order = {"BLOCK": 0, "WARN": 1, "INFO": 2}
    rows.sort(key=lambda r: (rank[r.outcome], order.get(r.severity, 3), r.check_id, r.dataset))
    return rows


def dq_overview(conn: psycopg.Connection[tuple[Any, ...]], limit: int = 30) -> list[Row]:
    """Per business date, newest first: rules run, blocking failures, warnings, rules
    that could not be judged. Each rule counts once, by its latest run."""
    found = conn.execute(
        f"SELECT business_date, count(*), "  # noqa: S608 - constant SQL
        f"count(*) FILTER (WHERE n_fail > 0 AND severity = 'BLOCK'), "
        f"count(*) FILTER (WHERE n_fail > 0 AND severity = 'WARN'), "
        f"count(*) FILTER (WHERE n_fail = 0 AND n_checked = 0) "
        f"FROM ({_LATEST}) latest GROUP BY business_date ORDER BY business_date DESC LIMIT %s",
        (limit,),
    ).fetchall()
    return [
        {
            "business date": row[0],
            "rules run": int(row[1]),
            "blocking failures": int(row[2]),
            "warnings": int(row[3]),
            "not judged": int(row[4]),
        }
        for row in found
    ]
