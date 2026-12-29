"""Rules Q14 to Q19 on reference data (spec 02 s8).

Q14, Q16 and Q17 turn the reports of the steps that already do the work (the factor check
of P1-10, the membership checks of P1-12) into check results. Q18 reads Postgres. Q19
takes a table of balance-sheet totals; the fundamentals store (P1-13) will supply it.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

import psycopg
import pyarrow as pa

from bt.data.adjust.engine import Event
from bt.data.adjust.factor_fill import CheckReport
from bt.data.corpactions.subject import CaType
from bt.data.master.index_membership import CountBreak, Residual, breaches
from bt.data.quality.config import DqConfig
from bt.data.quality.result import CheckResult, Severity, result
from bt.data.quality.sql import rows

_BELOW_ONE = frozenset({CaType.SPLIT, CaType.BONUS})
IDENTIFIER_ATTRS = ("ISIN", "NSE_SYMBOL", "BSE_SCRIP")


def q14_factors_confirmed(report: CheckReport, day: dt.date) -> CheckResult:
    """Every automatic factor agrees with the ratio the exchange's prices show.

    The comparison itself is ``check_against_exchange`` (tolerance in
    ``config/adjustment.yaml``); an action that fails it is already ``pending_review``.
    """
    bad = [
        {
            "ca_id": ca.ca_id,
            "security_id": ca.record.security_id,
            "ca_type": ca.record.ca_type.value,
            "ex_date": ca.record.ex_date,
            "price_factor": ca.record.price_factor,
        }
        for ca in report.failed
    ]
    note = f"{len(report.unchecked)} actions without prices to check" if report.unchecked else None
    return result("Q14", "corporate_action", day, Severity.WARN, bad, report.checked, note)


def q15_factor_range(events: Iterable[Event], day: dt.date, config: DqConfig) -> CheckResult:
    """Price factor in ``(0, max]``; a split or bonus factor is below one."""
    limit = Decimal(str(config.corporate_action.max_factor))
    judged = [e for e in events if e.price_factor is not None]
    bad: list[dict[str, Any]] = []
    for event in judged:
        factor = event.price_factor
        if factor is None:  # pragma: no cover - filtered above
            continue
        problem = None
        if not Decimal(0) < factor <= limit:
            problem = "outside the allowed range"
        elif event.ca_type in _BELOW_ONE and factor >= 1:
            problem = "a split or bonus cannot raise the price"
        if problem:
            bad.append(
                {
                    "ca_id": event.ca_id,
                    "security_id": event.security_id,
                    "ca_type": event.ca_type.value,
                    "ex_date": event.ex_date,
                    "price_factor": factor,
                    "problem": problem,
                }
            )
    return result("Q15", "corporate_action", day, Severity.BLOCK, bad, len(judged))


def q16_member_count(
    index_code: str, breaks: Sequence[CountBreak], sessions: int, day: dt.date
) -> CheckResult:
    """The index has its target number of real members on every session."""
    bad = [
        {"index_code": index_code, "date": b.day, "members": b.members, "dummies": b.dummies}
        for b in breaks
    ]
    return result("Q16", "index_membership", day, Severity.BLOCK, bad, sessions)


def q17_replication(
    index_code: str, residuals: Sequence[Residual], day: dt.date, tolerance_bps: float
) -> CheckResult:
    """Replicated return within the tolerance of the official index return."""
    bad = [
        {
            "index_code": index_code,
            "date": r.day,
            "bps": r.bps,
            "official": r.official,
            "missing": list(r.missing),
        }
        for r in breaches(residuals, tolerance_bps)
    ]
    return result("Q17", "index_membership", day, Severity.WARN, bad, len(residuals))


def q18_identifier_conflicts(
    conn: psycopg.Connection[tuple[Any, ...]], day: dt.date
) -> CheckResult:
    """No identifier value points to two securities at one valid and system time.

    The database refuses such a row (constraint ``symbol_unique_in_time``); this query
    proves it still holds, for example after a restore.
    """
    checked = conn.execute(
        "SELECT count(*) FROM ref.security_attr WHERE attr = ANY(%s)", (list(IDENTIFIER_ATTRS),)
    ).fetchone()
    found = conn.execute(
        "SELECT a.attr, a.value, a.security_id, b.security_id, "
        "(a.valid_period * b.valid_period)::text "
        "FROM ref.security_attr a JOIN ref.security_attr b "
        "ON a.attr = b.attr AND a.value = b.value AND a.security_id < b.security_id "
        "AND a.valid_period && b.valid_period AND a.sys_period && b.sys_period "
        "WHERE a.attr = ANY(%s) ORDER BY 1, 2, 3, 4",
        (list(IDENTIFIER_ATTRS),),
    ).fetchall()
    bad = [
        {"attr": r[0], "value": r[1], "security_ids": [r[2], r[3]], "valid_overlap": r[4]}
        for r in found
    ]
    return result(
        "Q18", "security_attr", day, Severity.BLOCK, bad, int(checked[0]) if checked else 0
    )


BALANCE_COLUMNS = ("filing", "total_assets", "total_equity", "total_liabilities")


def q19_balance_identity(balances: pa.Table, day: dt.date, config: DqConfig) -> CheckResult:
    """Total assets equal total equity plus liabilities, within the tolerance.

    ``balances`` has the columns of ``BALANCE_COLUMNS``. A filing with a missing total is
    counted in the note and not judged.
    """
    missing = [c for c in BALANCE_COLUMNS if c not in balances.column_names]
    if missing:
        raise ValueError(f"balances lacks the columns {missing}")
    tables = {"balances": balances}
    complete = (
        "SELECT filing, CAST(total_assets AS DOUBLE) AS total_assets, "
        "CAST(total_equity AS DOUBLE) AS total_equity, "
        "CAST(total_liabilities AS DOUBLE) AS total_liabilities FROM balances "
        "WHERE total_assets IS NOT NULL AND total_equity IS NOT NULL "
        "AND total_liabilities IS NOT NULL"
    )
    judged = rows(f"SELECT count(*) AS n FROM ({complete})", tables)[0]["n"]
    bad = rows(
        f"SELECT *, total_assets - total_equity - total_liabilities AS difference "
        f"FROM ({complete}) WHERE abs(total_assets - total_equity - total_liabilities) "
        "> ? * abs(total_assets) ORDER BY filing",
        tables,
        [config.fundamentals.balance_tolerance],
    )
    unknown = balances.num_rows - judged
    note = f"{unknown} filings with a missing total" if unknown else None
    return result("Q19", "fin.fact", day, Severity.WARN, bad, judged, note)
