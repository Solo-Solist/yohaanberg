"""What a data-quality check returns, and the gate that stops a publish (spec 02 s8)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from bt.common.errors import BTError

SAMPLE_ROWS = 20


class Severity(StrEnum):
    BLOCK = "BLOCK"  # the dataset is not published
    WARN = "WARN"  # published, with an alert
    INFO = "INFO"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One rule applied to one dataset for one business date.

    ``n_checked == 0`` with a ``note`` means the rule could not be judged (no history, no
    input); that is never reported as a pass.
    """

    check_id: str
    dataset: str
    business_date: dt.date | None
    severity: Severity
    n_fail: int
    n_checked: int
    sample: tuple[Mapping[str, Any], ...] = ()
    note: str | None = None

    def __post_init__(self) -> None:
        if self.n_fail < 0 or self.n_checked < 0:
            raise ValueError("counts cannot be negative")

    @property
    def failed(self) -> bool:
        return self.n_fail > 0

    @property
    def blocks(self) -> bool:
        return self.failed and self.severity is Severity.BLOCK

    @property
    def judged(self) -> bool:
        return self.n_checked > 0 or self.failed


def result(
    check_id: str,
    dataset: str,
    business_date: dt.date | None,
    severity: Severity,
    failures: Sequence[Mapping[str, Any]],
    n_checked: int,
    note: str | None = None,
) -> CheckResult:
    """A result from the failing rows: the count, and the first rows as the sample."""
    return CheckResult(
        check_id,
        dataset,
        business_date,
        severity,
        len(failures),
        n_checked,
        tuple(dict(row) for row in failures[:SAMPLE_ROWS]),
        note,
    )


class DqBlocked(BTError):
    """At least one BLOCK check failed; the dataset must not be published."""

    def __init__(self, blocking: Sequence[CheckResult]) -> None:
        self.blocking = tuple(blocking)
        names = ", ".join(f"{r.check_id} {r.dataset} ({r.n_fail})" for r in self.blocking)
        super().__init__(f"blocked by data-quality checks: {names}")


@dataclass(slots=True)
class DqReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, *results: CheckResult) -> None:
        self.results.extend(results)

    def extend(self, results: Iterable[CheckResult]) -> None:
        self.results.extend(results)

    def __iter__(self) -> Iterator[CheckResult]:
        return iter(self.results)

    def get(self, check_id: str) -> CheckResult:
        found = [r for r in self.results if r.check_id == check_id]
        if len(found) != 1:
            raise KeyError(f"{len(found)} results for {check_id}")
        return found[0]

    @property
    def blocking(self) -> list[CheckResult]:
        return [r for r in self.results if r.blocks]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.failed and r.severity is Severity.WARN]

    @property
    def failed_ids(self) -> list[str]:
        return [r.check_id for r in self.results if r.failed]

    @property
    def not_judged(self) -> list[CheckResult]:
        return [r for r in self.results if not r.judged]

    def summary(self) -> list[str]:
        """One line per failed rule, blocking ones first: the text of the alert."""
        order = {Severity.BLOCK: 0, Severity.WARN: 1, Severity.INFO: 2}
        failed = sorted(
            (r for r in self.results if r.failed),
            key=lambda r: (order[r.severity], r.check_id, r.dataset),
        )
        return [
            f"{r.severity.value} {r.check_id} {r.dataset} {r.business_date or '-'}: "
            f"{r.n_fail} of {r.n_checked}"
            for r in failed
        ]

    def gate(self) -> None:
        """Raise when the dataset must not be published."""
        if self.blocking:
            raise DqBlocked(self.blocking)
