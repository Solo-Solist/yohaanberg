"""Rules Q22 to Q25, for the evening run (ticket P4-03). The spec's list ends at Q21; these
four are ours, for the files it has no rule for (ADR 0066)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal
from typing import Any

from bt.data.parsers.common import QuarantinedRow
from bt.data.parsers.nse_daily import SizeRow
from bt.data.quality.config import EqEodChecks, EqSizeChecks
from bt.data.quality.result import CheckResult, Severity, result


def q22_sequence(q05: CheckResult, config: EqEodChecks) -> CheckResult:
    """The previous closes are the last closes held, for nearly every share. Else a session
    is missing in between, one that the calendar does not know."""
    share = q05.n_fail / q05.n_checked if q05.n_checked else 0.0
    bad = [{"differ": q05.n_fail, "compared": q05.n_checked}]
    note = None if q05.n_checked else "no earlier session"
    failed = share > config.sequence_fraction
    return result(
        "Q22", "eq_eod", q05.business_date, Severity.BLOCK, bad if failed else [],
        min(q05.n_checked, 1), note,
    )  # fmt: skip


def q23_index_levels(
    levels: Collection[str], wanted: Collection[str], needed: Collection[str], day: dt.date
) -> CheckResult:
    """Every index of ``config/indices.yaml`` has a level. The day can do without those that
    are not ``needed``."""
    missing = [code for code in wanted if code not in levels]
    spare = missing and not set(missing) & set(needed)
    severity = Severity.WARN if spare else Severity.BLOCK
    bad = [{"index_code": code} for code in missing]
    return result("Q23", "index_eod", day, severity, bad, len(wanted))


def q24_sizes(
    sizes: Mapping[int, SizeRow], shares: Mapping[int, str], day: dt.date, config: EqSizeChecks
) -> CheckResult:
    """Every share that traded has a market cap, and it is the shares issued times the close."""
    bad: list[dict[str, Any]] = []
    for security_id, symbol in shares.items():
        row = sizes.get(security_id)
        if row is None:
            bad.append({"security_id": security_id, "symbol": symbol, "problem": "not in the file"})
            continue
        product = row.shares * row.close
        if abs(row.mcap_inr - product) > Decimal(str(config.tolerance)) * product:
            bad.append(
                {
                    "security_id": security_id,
                    "symbol": symbol,
                    "problem": "market cap is not shares times close",
                    "mcap_inr": row.mcap_inr,
                    "shares": row.shares,
                    "close": row.close,
                }
            )
    return result("Q24", "eq_size", day, Severity.WARN, bad, len(shares))


def q25_lines(
    source: str, quarantined: Sequence[QuarantinedRow], lines: int, day: dt.date
) -> CheckResult:
    """Every line of a file can be read. The bhavcopy has its own rule for this (Q08)."""
    bad = [{"line": q.line, "reason": q.reason.value, "detail": q.detail} for q in quarantined]
    return result("Q25", source, day, Severity.WARN, bad, lines)
