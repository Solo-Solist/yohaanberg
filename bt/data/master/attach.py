"""Attach parsed bhavcopy rows to permanent ``security_id`` values (spec 02 s4; P1-03/04)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from bt.data.master.identifiers import IdentifierIndex, Miss
from bt.data.parsers.cm_bhavcopy import EqEodRow, ParseResult


@dataclass(frozen=True, slots=True)
class AttachedRow:
    row: EqEodRow
    security_id: int


@dataclass(frozen=True, slots=True)
class UnattachedRow:
    row: EqEodRow
    miss: Miss


@dataclass(frozen=True, slots=True)
class AttachReport:
    attached: tuple[AttachedRow, ...]
    unattached: tuple[UnattachedRow, ...]  # quarantine: never guessed, never dropped silently
    # ISIN matched but the file's symbol (BSE: scrip code) is not the master's on that date.
    symbol_disagreements: tuple[AttachedRow, ...]

    @property
    def misses(self) -> dict[str, int]:
        return dict(sorted(Counter(u.miss.value for u in self.unattached).items()))


def attach_security_ids(result: ParseResult, index: IdentifierIndex) -> AttachReport:
    attached: list[AttachedRow] = []
    unattached: list[UnattachedRow] = []
    disagreements: list[AttachedRow] = []
    for row in result.rows:
        if row.exchange == "BSE":
            resolution = index.resolve_bse(
                trade_date=row.trade_date, isin=row.isin, scrip_code=row.scrip_code
            )
        else:
            resolution = index.resolve_nse(
                trade_date=row.trade_date, isin=row.isin, symbol=row.symbol, series=row.series
            )
        if resolution.security_id is None:
            assert resolution.miss is not None
            unattached.append(UnattachedRow(row, resolution.miss))
            continue
        pair = AttachedRow(row, resolution.security_id)
        attached.append(pair)
        if resolution.symbol_agrees is False:
            disagreements.append(pair)
    return AttachReport(tuple(attached), tuple(unattached), tuple(disagreements))


def listing_venues(*reports: AttachReport) -> dict[int, frozenset[str]]:
    """Exchanges each security traded on, from one session's attach reports.

    A security that appears only under ``BSE`` is a BSE-only name that day: it belongs to
    the point-in-time universe although no NSE file mentions it (spec 02 s3.5).
    """
    venues: dict[int, set[str]] = {}
    for report in reports:
        for attached in report.attached:
            venues.setdefault(attached.security_id, set()).add(attached.row.exchange)
    return {security_id: frozenset(found) for security_id, found in sorted(venues.items())}
