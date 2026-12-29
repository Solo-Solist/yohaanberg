"""The checks of one session in one call (spec 02 s6.1: PARSED -> VALIDATED -> PUBLISHED).

``check_eq_session`` and ``check_fo_session`` run every rule that needs only the
session's rows and the ones before. Call ``report.gate()`` before publishing: it raises
when a BLOCK rule failed.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import pyarrow as pa

from bt.data.quality import eq_checks, fo_checks
from bt.data.quality.config import DqConfig
from bt.data.quality.result import DqReport


def check_eq_session(
    eq: pa.Table,
    previous: pa.Table,
    day: dt.date,
    config: DqConfig,
    *,
    ca_security_ids: Collection[int],
    row_count_history: Sequence[int],
    attached: int | None = None,
    unattached: Sequence[Mapping[str, Any]] = (),
) -> DqReport:
    """Q01 to Q03 and Q05 to Q09 for one session of ``eq_eod`` (all exchanges together).

    ``ca_security_ids`` are the securities with a corporate action going ex on ``day``.
    ``attached`` and ``unattached`` come from the attach step; without them Q08 is left out.
    Q04 (calendar coverage) is judged over a date range, not per session.
    """
    rules = config.eq_eod
    report = DqReport()
    report.add(
        eq_checks.q01_ohlc(eq, day, rules),
        eq_checks.q02_unique(eq, day),
        eq_checks.q03_row_count(day, eq.num_rows, row_count_history, rules),
        eq_checks.q05_prev_close(eq, previous, day, ca_security_ids),
        eq_checks.q06_jump(eq, previous, day, ca_security_ids, rules),
        eq_checks.q07_delivery(eq, day),
    )
    if attached is not None:
        report.add(eq_checks.q08_unmapped(day, attached, unattached, rules))
    report.add(eq_checks.q09_cross_exchange(eq, day, rules))
    return report


def check_fo_session(
    fo: pa.Table,
    previous: pa.Table,
    day: dt.date,
    config: DqConfig,
    *,
    underlying_closes: pa.Table | None = None,
) -> DqReport:
    """Q10 to Q13 for one session of ``fo_eod``. ``previous`` is the session before."""
    rules = config.fo_eod
    report = DqReport()
    report.add(
        fo_checks.q10_contract_terms(fo, day),
        fo_checks.q11_open_interest(fo, previous, day),
        fo_checks.q12_basis(fo, day, rules, underlying_closes=underlying_closes),
        fo_checks.q13_parity(fo, day, rules),
    )
    return report
