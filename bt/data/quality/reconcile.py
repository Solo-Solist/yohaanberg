"""Reconciliation of parsed CM bhavcopies (P1-04/P1-05 acceptance, spec 02 AT-01/AT-02).

- :func:`compare_formats`: the same session parsed from the legacy file and from the UDiFF
  file must give the same canonical rows (the overlap period).
- :func:`continuity`: across consecutive sessions, today's previous close equals
  yesterday's close unless a corporate action intervened (AT-01, the format switch).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal

from bt.data.parsers.cm_bhavcopy import EqEodRow, ParseResult

_EXACT_FIELDS = ("isin", "open", "high", "low", "close", "last", "prev_close", "volume", "trades")


@dataclass(frozen=True, slots=True)
class FieldMismatch:
    symbol: str
    series: str
    field: str
    left: object
    right: object


@dataclass(frozen=True, slots=True)
class FormatComparison:
    common: int
    only_left: tuple[tuple[str, str], ...]
    only_right: tuple[tuple[str, str], ...]
    mismatches: tuple[FieldMismatch, ...]

    @property
    def rows_matching(self) -> int:
        return self.common - len({(m.symbol, m.series) for m in self.mismatches})

    @property
    def match_rate(self) -> float:
        return self.rows_matching / self.common if self.common else 0.0

    @property
    def by_field(self) -> dict[str, int]:
        return dict(sorted(Counter(m.field for m in self.mismatches).items()))

    @property
    def identical(self) -> bool:
        return not (self.only_left or self.only_right or self.mismatches)


def _turnover_agrees(left: Decimal, right: Decimal, rel_tol: Decimal, abs_tol: Decimal) -> bool:
    if left == right:
        return True
    scale = max(abs(left), abs(right))
    return abs(left - right) <= max(rel_tol * scale, abs_tol)


def compare_formats(
    left: ParseResult, right: ParseResult, *, turnover_rel_tol: Decimal = Decimal("0.001")
) -> FormatComparison:
    """Compare two parses of one session key by key (legacy vs UDiFF)."""
    if left.trade_date != right.trade_date:
        raise ValueError(f"different sessions: {left.trade_date} vs {right.trade_date}")
    return compare_rows(left.by_key(), right.by_key(), turnover_rel_tol=turnover_rel_tol)


def compare_rows(
    a: Mapping[tuple[str, str], EqEodRow],
    b: Mapping[tuple[str, str], EqEodRow],
    *,
    turnover_rel_tol: Decimal = Decimal("0.001"),
    turnover_abs_tol: Decimal = Decimal(0),
) -> FormatComparison:
    """Compare two sets of rows for one session, keyed by ``(symbol, series)``.

    Prices, volume, trades and ISIN must be equal. Turnover may differ by ``turnover_rel_tol``
    (0.1% by default, the AT-02 tolerance): the files round it differently, and
    ``TURNOVER_LACS`` carries only two decimals of a lakh. A value that is absent on one
    side (``None``) is not a mismatch: the oldest legacy files carry neither ISIN nor trade
    counts, and the delivery file has no ISIN. ``turnover_abs_tol`` absorbs the resolution
    of a coarser source: ``TURNOVER_LACS`` has two decimals, so pass half of 0.01 lakh.
    """
    mismatches: list[FieldMismatch] = []
    for key in sorted(a.keys() & b.keys()):
        la, rb = a[key], b[key]
        for name in _EXACT_FIELDS:
            lv, rv = getattr(la, name), getattr(rb, name)
            if lv is not None and rv is not None and lv != rv:
                mismatches.append(FieldMismatch(key[0], key[1], name, lv, rv))
        if not _turnover_agrees(
            la.turnover_inr, rb.turnover_inr, turnover_rel_tol, turnover_abs_tol
        ):
            mismatches.append(
                FieldMismatch(key[0], key[1], "turnover_inr", la.turnover_inr, rb.turnover_inr)
            )
    return FormatComparison(
        common=len(a.keys() & b.keys()),
        only_left=tuple(sorted(a.keys() - b.keys())),
        only_right=tuple(sorted(b.keys() - a.keys())),
        mismatches=tuple(mismatches),
    )


@dataclass(frozen=True, slots=True)
class ContinuityReport:
    compared: int
    breaks: tuple[tuple[EqEodRow, EqEodRow], ...]  # (previous session row, next session row)

    @property
    def pass_rate(self) -> float:
        return (self.compared - len(self.breaks)) / self.compared if self.compared else 0.0


def continuity(
    previous: ParseResult, following: ParseResult, *, series: Collection[str] = ("EQ",)
) -> ContinuityReport:
    """Share of ``(symbol, series)`` traded on both sessions whose previous close carries
    over. Breaks are corporate actions or data errors; AT-01 asks for >= 99.9%."""
    if previous.trade_date >= following.trade_date:
        raise ValueError("sessions must be in chronological order")
    before, after = previous.by_key(), following.by_key()
    keys = sorted(k for k in before.keys() & after.keys() if k[1] in series)
    breaks = tuple((before[k], after[k]) for k in keys if after[k].prev_close != before[k].close)
    return ContinuityReport(len(keys), breaks)
