"""Trial registry: every backtest is a registered trial (spec 08 D5, s5.4).

The rules live in ``TrialRegistry``; a store (in memory for tests, MLflow for real) only
keeps and returns records. The engines find the registry through ``active_registry``:
there is no way to run a backtest off the record.
"""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from bt.common.errors import BTError, VaultAccessError
from bt.common.metrics import git_sha
from bt.data.portal import VaultWindow
from bt.eval import metrics
from bt.eval.registry.hypothesis import Hypothesis

FloatArray = NDArray[np.float64]
Status = Literal["finished", "failed"]


class RegistryError(BTError):
    """Base class of trial registry errors."""


class RegistryNotConfigured(RegistryError):
    """An engine was called with no active registry: runs cannot be off the record."""


class UnknownHypothesis(RegistryError, LookupError):
    """The hypothesis was never registered."""


class HypothesisFrozen(RegistryError):
    """A registered hypothesis was presented again with a different text."""


class HypothesisClosed(RegistryError):
    """The hypothesis was killed (for example by a failed vault); it takes no more trials."""


class TrialBudgetExceeded(RegistryError):
    """The hypothesis has used the number of configurations it declared at registration."""


class VaultAlreadyOpen(RegistryError):
    """The vault of a hypothesis opens once."""


@dataclass(frozen=True, slots=True)
class Registration:
    hypothesis: Hypothesis
    content_hash: str
    registered_on: dt.date
    vault: VaultWindow
    vault_opened_at: dt.datetime | None = None
    vault_opened_by: str = ""
    vault_reason: str = ""
    closed_reason: str = ""

    @property
    def vault_open(self) -> bool:
        return self.vault_opened_at is not None

    @property
    def closed(self) -> bool:
        return bool(self.closed_reason)


@dataclass(frozen=True, slots=True)
class Provenance:
    researcher: str
    code_sha: str
    dirty: bool | None  # None: not known (no git checkout)


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    done = subprocess.run([git, *args], capture_output=True, text=True, check=False)  # noqa: S603
    return done.stdout.strip() if done.returncode == 0 else None


def detect_provenance(researcher: str) -> Provenance:
    """Code identity of this process: the image's build SHA, else the git checkout."""
    sha = git_sha()
    if sha != "unknown":
        return Provenance(researcher, sha, False)
    head = _git("rev-parse", "HEAD")
    if head is None:
        return Provenance(researcher, "unknown", None)
    status = _git("status", "--porcelain")
    return Provenance(researcher, head, None if status is None else bool(status))


@dataclass(frozen=True, slots=True)
class Ticket:
    """Permission to run one trial, given by ``admit`` before the engine starts."""

    trial_id: str
    hypothesis_id: str
    engine: str
    param_hash: str
    date_range: tuple[dt.date, dt.date]
    diagnostic: bool
    vault_touched: bool
    started_at: dt.datetime


@dataclass(frozen=True, slots=True)
class TrialRecord:
    trial_id: str
    hypothesis_id: str
    parent_trial_id: str
    researcher: str
    ts: dt.datetime
    code_sha: str
    dirty_flag: bool | None
    data_snapshot_id: str
    engine: str
    cfg: dict[str, Any]
    param_hash: str
    date_range: tuple[dt.date, dt.date]
    universe_id: str
    metrics: dict[str, float]
    result_hash: str
    diagnostic: bool
    vault_touched: bool
    status: Status = "finished"
    error: str = ""
    returns_uri: str = ""
    sessions: tuple[dt.date, ...] = field(default=(), compare=False)
    returns_net: FloatArray | None = field(default=None, compare=False)
    returns_gross: FloatArray | None = field(default=None, compare=False)

    @property
    def key(self) -> tuple[str, dt.date, dt.date]:
        """What counts as one trial: a configuration on a date range."""
        return (self.param_hash, *self.date_range)


@dataclass(frozen=True, slots=True)
class Note:
    hypothesis_id: str
    researcher: str
    ts: dt.datetime
    text: str


@dataclass(frozen=True, slots=True)
class TrialMatrix:
    """Net returns of the distinct trials of a family on their common sessions."""

    sessions: tuple[dt.date, ...]
    returns: FloatArray  # sessions x trials
    trial_ids: tuple[str, ...]


def summary_metrics(returns_net: FloatArray, returns_gross: FloatArray) -> dict[str, float]:
    """The numbers stored with every trial. A Sharpe ratio that is not defined (fewer
    than two sessions, or no variation) is left out, not guessed."""
    out: dict[str, float] = {"observations": float(len(returns_net))}
    if len(returns_net) == 0:
        return out
    nav = metrics.nav_from_returns(returns_net)
    out["return_total_net"] = float(nav[-1] - 1.0)
    out["max_drawdown"] = metrics.drawdown(nav).max_drawdown
    for name, series in (("sharpe_net", returns_net), ("sharpe_gross", returns_gross)):
        if len(series) > 1 and float(np.std(series)) > 0:
            out[name] = metrics.sharpe_annualised(series)
    return out


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class TrialRegistry(ABC):
    def __init__(self, researcher: str, provenance: Provenance | None = None) -> None:
        if not researcher.strip():
            raise RegistryError("a registry needs the researcher's id")
        self.provenance = provenance or detect_provenance(researcher)

    # ------------------------------------------------------------------ storage

    @abstractmethod
    def _save_registration(self, registration: Registration) -> None: ...

    @abstractmethod
    def _load_registration(self, hypothesis_id: str) -> Registration | None: ...

    @abstractmethod
    def _family(self, family: str) -> list[Registration]: ...

    @abstractmethod
    def _save_trial(self, record: TrialRecord) -> TrialRecord: ...

    @abstractmethod
    def _load_trials(self, hypothesis_id: str) -> list[TrialRecord]: ...

    @abstractmethod
    def _load_returns(self, record: TrialRecord) -> TrialRecord: ...

    @abstractmethod
    def _save_note(self, note: Note, family: str) -> None: ...

    @abstractmethod
    def _load_notes(self, hypothesis_id: str) -> list[Note]: ...

    # ------------------------------------------------------------------ hypotheses

    def register(self, hypothesis: Hypothesis, registered_on: dt.date) -> Registration:
        """Freeze a hypothesis and assign its holdout vault: the last ``vault_months``
        calendar months of data before the registration date. Registering the same text
        again returns the first registration."""
        known = self._load_registration(hypothesis.hypothesis_id)
        if known is not None:
            if known.content_hash != hypothesis.content_hash():
                raise HypothesisFrozen(
                    f"{hypothesis.hypothesis_id} was registered on {known.registered_on} with "
                    "a different text; a changed idea needs a new hypothesis_id"
                )
            return known
        if hypothesis.derived_from is not None:
            parent = self.registration(hypothesis.derived_from)
            if parent.hypothesis.family != hypothesis.family:
                raise RegistryError(
                    f"{hypothesis.hypothesis_id} is derived from {hypothesis.derived_from} "
                    f"and must stay in its family {parent.hypothesis.family!r}"
                )
        registration = Registration(
            hypothesis,
            hypothesis.content_hash(),
            registered_on,
            VaultWindow.before(registered_on, hypothesis.data_period.vault_months),
        )
        self._save_registration(registration)
        return registration

    def registration(self, hypothesis_id: str) -> Registration:
        found = self._load_registration(hypothesis_id)
        if found is None:
            raise UnknownHypothesis(
                f"{hypothesis_id} is not registered; register the hypothesis file first"
            )
        return found

    def open_vault(self, hypothesis_id: str, *, by: str, reason: str) -> Registration:
        """Open the holdout vault. It opens once and is never closed again."""
        current = self.registration(hypothesis_id)
        if current.closed:
            raise HypothesisClosed(f"{hypothesis_id} is closed: {current.closed_reason}")
        if current.vault_open:
            raise VaultAlreadyOpen(
                f"the vault of {hypothesis_id} was opened at {current.vault_opened_at} "
                f"by {current.vault_opened_by}"
            )
        if not by.strip() or not reason.strip():
            raise RegistryError("opening a vault needs who opens it and why")
        opened = replace(current, vault_opened_at=_now(), vault_opened_by=by, vault_reason=reason)
        self._save_registration(opened)
        return opened

    def close(self, hypothesis_id: str, *, reason: str) -> Registration:
        """Kill a hypothesis (a failed vault, a met kill criterion). It stays on record
        and takes no more trials."""
        current = self.registration(hypothesis_id)
        if not reason.strip():
            raise RegistryError("closing a hypothesis needs a reason")
        if current.closed:
            return current
        closed = replace(current, closed_reason=reason)
        self._save_registration(closed)
        return closed

    # ------------------------------------------------------------------ trials

    def admit(
        self,
        hypothesis_id: str,
        *,
        engine: str,
        param_hash: str,
        date_range: tuple[dt.date, dt.date],
        diagnostic: bool = False,
    ) -> Ticket:
        """Called by an engine before it runs. Refuses an unregistered or closed
        hypothesis, a run that reaches into an unopened vault, and a configuration
        beyond the declared budget."""
        current = self.registration(hypothesis_id)
        if current.closed:
            raise HypothesisClosed(f"{hypothesis_id} is closed: {current.closed_reason}")
        first, last = date_range
        touches = first <= current.vault.end and last >= current.vault.start
        if touches and not current.vault_open:
            raise VaultAccessError(
                f"the run covers {first}..{last}, inside the vault of {hypothesis_id} "
                f"({current.vault.start}..{current.vault.end}), which has not been opened"
            )
        seen = {t.key for t in self._load_trials(hypothesis_id) if t.status == "finished"}
        budget = current.hypothesis.max_trials
        if (param_hash, first, last) not in seen and len(seen) >= budget:
            raise TrialBudgetExceeded(
                f"{hypothesis_id} declared max_trials = {budget} and has used them"
            )
        return Ticket(
            uuid.uuid4().hex,
            hypothesis_id,
            engine,
            param_hash,
            date_range,
            diagnostic,
            touches,
            _now(),
        )

    def log_trial(
        self,
        ticket: Ticket,
        *,
        cfg: dict[str, Any],
        metrics: dict[str, float],
        sessions: tuple[dt.date, ...],
        returns_net: FloatArray,
        returns_gross: FloatArray,
        result_hash: str,
        data_snapshot_id: str = "",
        universe_id: str = "",
        parent_trial_id: str = "",
    ) -> TrialRecord:
        if not (len(sessions) == len(returns_net) == len(returns_gross)):
            raise RegistryError("a trial needs one net and one gross return per session")
        return self._save_trial(
            self._record(
                ticket,
                cfg=cfg,
                metrics=metrics,
                result_hash=result_hash,
                data_snapshot_id=data_snapshot_id,
                universe_id=universe_id,
                parent_trial_id=parent_trial_id,
                sessions=sessions,
                returns_net=np.asarray(returns_net, dtype=np.float64),
                returns_gross=np.asarray(returns_gross, dtype=np.float64),
            )
        )

    def log_failure(self, ticket: Ticket, *, cfg: dict[str, Any], error: BaseException) -> None:
        """An admitted run that raised. It is on record and does not count as a trial:
        it showed no result."""
        self._save_trial(
            self._record(ticket, cfg=cfg, status="failed", error=f"{type(error).__name__}: {error}")
        )

    def _record(self, ticket: Ticket, **more: Any) -> TrialRecord:
        defaults: dict[str, Any] = {
            "parent_trial_id": "",
            "data_snapshot_id": "",
            "universe_id": "",
            "metrics": {},
            "result_hash": "",
        }
        return TrialRecord(
            trial_id=ticket.trial_id,
            hypothesis_id=ticket.hypothesis_id,
            researcher=self.provenance.researcher,
            ts=ticket.started_at,
            code_sha=self.provenance.code_sha,
            dirty_flag=self.provenance.dirty,
            engine=ticket.engine,
            param_hash=ticket.param_hash,
            date_range=ticket.date_range,
            diagnostic=ticket.diagnostic,
            vault_touched=ticket.vault_touched,
            **{**defaults, **more},
        )

    def trials(self, hypothesis_id: str, *, family: bool = False) -> list[TrialRecord]:
        """Every run on record, failed ones included, oldest first."""
        current = self.registration(hypothesis_id)
        members = (
            [r.hypothesis.hypothesis_id for r in self._family(current.hypothesis.family)]
            if family
            else [hypothesis_id]
        )
        found = [trial for member in sorted(members) for trial in self._load_trials(member)]
        return sorted(found, key=lambda trial: (trial.ts, trial.trial_id))

    def _distinct(self, hypothesis_id: str, family: bool) -> list[TrialRecord]:
        first: dict[tuple[str, dt.date, dt.date], TrialRecord] = {}
        for trial in self.trials(hypothesis_id, family=family):
            if trial.status == "finished":
                first.setdefault(trial.key, trial)
        return list(first.values())

    def n_raw(self, hypothesis_id: str, *, family: bool = True) -> int:
        """Trials for the deflated Sharpe ratio: distinct configurations evaluated under
        the family; a repeat of one configuration on the same dates counts once, the
        same configuration on other dates counts again. Diagnostic runs count."""
        return len(self._distinct(hypothesis_id, family))

    def trial_matrix(self, hypothesis_id: str, *, family: bool = True) -> TrialMatrix:
        """Net returns of the distinct trials on the sessions they all cover: the input
        of PBO and of the effective number of trials."""
        loaded = [self._load_returns(trial) for trial in self._distinct(hypothesis_id, family)]
        if not loaded:
            raise RegistryError(f"{hypothesis_id} has no finished trial")
        common = set(loaded[0].sessions)
        for trial in loaded[1:]:
            common &= set(trial.sessions)
        sessions = tuple(sorted(common))
        if not sessions:
            raise RegistryError(f"the trials of {hypothesis_id} share no session")
        columns = []
        for trial in loaded:
            if trial.returns_net is None:
                raise RegistryError(f"trial {trial.trial_id} has no stored returns")
            where = {day: i for i, day in enumerate(trial.sessions)}
            columns.append(trial.returns_net[[where[day] for day in sessions]])
        return TrialMatrix(sessions, np.column_stack(columns), tuple(t.trial_id for t in loaded))

    # ------------------------------------------------------------------ notes

    def note(self, hypothesis_id: str, text: str) -> Note:
        """The "what I looked at" entry: required when a result of the hypothesis is
        viewed outside the engines (spec 08 s5.4 rule 4)."""
        current = self.registration(hypothesis_id)
        if not text.strip():
            raise RegistryError("a note needs text")
        entry = Note(hypothesis_id, self.provenance.researcher, _now(), text.strip())
        self._save_note(entry, current.hypothesis.family)
        return entry

    def notes(self, hypothesis_id: str) -> list[Note]:
        self.registration(hypothesis_id)
        return sorted(self._load_notes(hypothesis_id), key=lambda entry: entry.ts)


class InMemoryRegistry(TrialRegistry):
    """Keeps everything in the process. For tests and throwaway sessions only: nothing
    survives, so results from it must not be used for a promotion decision."""

    def __init__(self, researcher: str = "test", provenance: Provenance | None = None) -> None:
        super().__init__(researcher, provenance or Provenance(researcher, "in-memory", None))
        self._registrations: dict[str, Registration] = {}
        self._trials: dict[str, list[TrialRecord]] = {}
        self._notes: dict[str, list[Note]] = {}

    def _save_registration(self, registration: Registration) -> None:
        self._registrations[registration.hypothesis.hypothesis_id] = registration

    def _load_registration(self, hypothesis_id: str) -> Registration | None:
        return self._registrations.get(hypothesis_id)

    def _family(self, family: str) -> list[Registration]:
        return [r for r in self._registrations.values() if r.hypothesis.family == family]

    def _save_trial(self, record: TrialRecord) -> TrialRecord:
        self._trials.setdefault(record.hypothesis_id, []).append(record)
        return record

    def _load_trials(self, hypothesis_id: str) -> list[TrialRecord]:
        return list(self._trials.get(hypothesis_id, ()))

    def _load_returns(self, record: TrialRecord) -> TrialRecord:
        return record

    def _save_note(self, note: Note, family: str) -> None:
        self._notes.setdefault(note.hypothesis_id, []).append(note)

    def _load_notes(self, hypothesis_id: str) -> list[Note]:
        return list(self._notes.get(hypothesis_id, ()))


_ACTIVE: ContextVar[TrialRegistry | None] = ContextVar("bt_trial_registry", default=None)


def set_registry(registry: TrialRegistry | None) -> None:
    """Make ``registry`` the one the engines log to (None removes it)."""
    _ACTIVE.set(registry)


@contextmanager
def use_registry(registry: TrialRegistry) -> Iterator[TrialRegistry]:
    token = _ACTIVE.set(registry)
    try:
        yield registry
    finally:
        _ACTIVE.reset(token)


def active_registry() -> TrialRegistry:
    registry = _ACTIVE.get()
    if registry is None:
        raise RegistryNotConfigured(
            "no trial registry is active: every backtest is a registered trial. "
            "Call bt.eval.registry.set_registry(...) first"
        )
    return registry
