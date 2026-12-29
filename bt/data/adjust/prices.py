"""Closing prices by security, as the factor and return calculations need them (P1-10).

One bar per ``(exchange, security, session)``. A security can appear under several series
in one file (block-deal rows next to the normal market); only the series named in
``config/adjustment.yaml`` make up its price history, and two bars for one session after
that filter are an error, never a silent pick.
"""

from __future__ import annotations

import bisect
import datetime as dt
import itertools
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

import pyarrow as pa

from bt.common.errors import BTError


class DuplicateBarError(BTError):
    """Two price rows for one security, exchange and session."""


@dataclass(frozen=True, slots=True)
class Bar:
    trade_date: dt.date
    close: Decimal
    prev_close: Decimal  # as published; on an ex-date the exchange has adjusted it


@dataclass(frozen=True, slots=True)
class Around:
    """The bars either side of an ex-date, from one exchange."""

    exchange: str
    cum: Bar  # last session before the ex-date
    ex: Bar | None  # the ex-date itself, when the security traded


Key = tuple[str, int]  # (exchange, security_id)


class PriceBook:
    def __init__(self, series: Mapping[Key, Sequence[Bar]]) -> None:
        self._bars: dict[Key, tuple[Bar, ...]] = {}
        self._dates: dict[Key, list[dt.date]] = {}
        for key, bars in series.items():
            ordered = tuple(sorted(bars, key=lambda b: b.trade_date))
            dates = [b.trade_date for b in ordered]
            for earlier, later in itertools.pairwise(dates):
                if earlier == later:
                    raise DuplicateBarError(
                        f"security {key[1]} has two {key[0]} price rows on {earlier}"
                    )
            if ordered:
                self._bars[key] = ordered
                self._dates[key] = dates

    @classmethod
    def from_table(
        cls, eq_eod: pa.Table, *, series: Mapping[str, Collection[str]] | None = None
    ) -> PriceBook:
        """Build from canonical ``eq_eod`` rows; ``series`` maps exchange to the kept series."""
        allowed = {exchange: frozenset(names) for exchange, names in (series or {}).items()}
        grouped: dict[Key, list[Bar]] = defaultdict(list)
        columns = (
            eq_eod.column(name).to_pylist()
            for name in ("exchange", "security_id", "series", "trade_date", "close", "prev_close")
        )
        for exchange, security_id, row_series, day, close, prev_close in zip(*columns, strict=True):
            keep = allowed.get(exchange)
            if keep is not None and row_series not in keep:
                continue
            grouped[(exchange, security_id)].append(Bar(day, close, prev_close))
        return cls(grouped)

    def series(self) -> list[Key]:
        """Every ``(exchange, security_id)`` with at least one bar, sorted."""
        return sorted(self._bars)

    def bars(self, exchange: str, security_id: int) -> tuple[Bar, ...]:
        return self._bars.get((exchange, security_id), ())

    def bar(self, exchange: str, security_id: int, day: dt.date) -> Bar | None:
        key = (exchange, security_id)
        dates = self._dates.get(key, [])
        i = bisect.bisect_left(dates, day)
        return self._bars[key][i] if i < len(dates) and dates[i] == day else None

    def last_before(self, exchange: str, security_id: int, day: dt.date) -> Bar | None:
        key = (exchange, security_id)
        i = bisect.bisect_left(self._dates.get(key, []), day)
        return self._bars[key][i - 1] if i > 0 else None

    def first_on_or_after(
        self, security_id: int, day: dt.date, priority: Sequence[str]
    ) -> tuple[str, Bar] | None:
        """The earliest bar on or after ``day``; ``priority`` breaks a tie between exchanges."""
        best: tuple[str, Bar] | None = None
        for exchange in priority:
            key = (exchange, security_id)
            dates = self._dates.get(key, [])
            i = bisect.bisect_left(dates, day)
            if i < len(dates) and (best is None or dates[i] < best[1].trade_date):
                best = (exchange, self._bars[key][i])
        return best

    def last_bar(self, security_id: int, priority: Sequence[str]) -> tuple[str, Bar] | None:
        """The latest bar on any exchange; ``priority`` breaks a tie."""
        best: tuple[str, Bar] | None = None
        for exchange in priority:
            bars = self._bars.get((exchange, security_id))
            if bars and (best is None or bars[-1].trade_date > best[1].trade_date):
                best = (exchange, bars[-1])
        return best

    def security_ids(self) -> list[int]:
        return sorted({security_id for _, security_id in self._bars})

    def around(self, security_id: int, ex_date: dt.date, priority: Sequence[str]) -> Around | None:
        """Cum and ex bars from the first exchange in ``priority`` that has both.

        Failing that, the first exchange with a bar before the ex-date. Bars of two
        exchanges are never mixed: their closes differ by more than the check allows.
        """
        fallback: Around | None = None
        for exchange in priority:
            cum = self.last_before(exchange, security_id, ex_date)
            if cum is None:
                continue
            ex = self.bar(exchange, security_id, ex_date)
            if ex is not None:
                return Around(exchange, cum, ex)
            fallback = fallback or Around(exchange, cum, None)
        return fallback
