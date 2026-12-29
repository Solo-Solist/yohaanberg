"""Trial registry (P2-08): the rules, on both stores (in memory and MLflow over a local
database), and the engines that log to it (spec 08 A18, A19, pitfall P25)."""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path

import numpy as np
import pytest
from mlflow.telemetry import get_telemetry_client
from prometheus_client import REGISTRY

from bt.common.errors import ConfigError, VaultAccessError
from bt.common.settings import Settings
from bt.eval import registry as reg
from bt.eval.prices import PriceSet
from bt.eval.registry.core import detect_provenance, summary_metrics
from bt.eval.registry.mlflow_store import MlflowRegistry
from bt.eval.validation import overfit
from bt.eval.vector import BacktestError, Weights, vector_backtest
from tests.conftest import CONFIG_DIR, TEST_REGISTERED_ON, test_hypothesis

DAYS = tuple(dt.date(2026, 4, d) for d in (6, 7, 8, 9, 10, 13, 15, 16))
SPAN = (DAYS[0], DAYS[-1])
_NUMBER = itertools.count(1)


def new_id() -> str:
    return f"H-REG-{next(_NUMBER):04d}"


@pytest.fixture(scope="module")
def mlflow_uri(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{root}/mlflow.db", (root / "artifacts").as_uri()


@pytest.fixture(params=["memory", "mlflow"])
def book(request: pytest.FixtureRequest, mlflow_uri: tuple[str, str]) -> reg.TrialRegistry:
    provenance = reg.Provenance("asha", "abc123", False)
    if request.param == "memory":
        return reg.InMemoryRegistry("asha", provenance)
    return MlflowRegistry(
        mlflow_uri[0], researcher="asha", artifact_root=mlflow_uri[1], provenance=provenance
    )


def log(
    book: reg.TrialRegistry,
    hypothesis_id: str,
    param_hash: str,
    span: tuple[dt.date, dt.date] = SPAN,
    returns: np.ndarray | None = None,
    sessions: tuple[dt.date, ...] = DAYS,
) -> reg.TrialRecord:
    ticket = book.admit(hypothesis_id, engine="vector", param_hash=param_hash, date_range=span)
    net = np.linspace(-0.01, 0.02, len(sessions)) if returns is None else returns
    return book.log_trial(
        ticket,
        cfg={"exec_px": "open", "lookback": 5},
        metrics=summary_metrics(net, net + 0.001),
        sessions=sessions,
        returns_net=net,
        returns_gross=net + 0.001,
        result_hash="r" + param_hash,
        data_snapshot_id="snap-1",
        universe_id="synthetic",
    )


# ------------------------------------------------------------------ hypothesis file


def test_the_template_is_refused_until_it_is_filled_in(tmp_path: Path) -> None:
    template = CONFIG_DIR / "hypotheses" / "TEMPLATE.yaml"
    with pytest.raises(ConfigError, match="placeholder"):
        reg.load_hypothesis(template)
    text = template.read_text()
    for placeholder, value in (
        ("<short name of the idea>", "Post-results drift"),
        ("<user id>", "asha"),
        ("<why should this be paid / who is on the other side>", "Slow reaction to results."),
        ("<precise formula, data fields, lags>", "SUE rank, lag 1 session"),
        ("<what result would falsify the idea>", "Net IR under 0 on the vault"),
    ):
        text = text.replace(placeholder, value)
    filled = tmp_path / "H-2026-0000.yaml"
    filled.write_text(text)
    hypothesis = reg.load_hypothesis(filled)
    assert hypothesis.hypothesis_id == "H-2026-0000"
    assert hypothesis.max_trials == 60
    assert hypothesis.data_period.vault_months == 18
    assert hypothesis.planned_variants == {
        "lookback": [5, 10, 21],
        "neutralisation": ["none", "sector"],
    }
    assert len(hypothesis.content_hash()) == 64
    assert hypothesis.content_hash() != test_hypothesis("H-2026-0000").content_hash()


def test_bad_hypothesis_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        reg.load_hypothesis(tmp_path / "missing.yaml")
    listing = tmp_path / "list.yaml"
    listing.write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="must be a mapping"):
        reg.load_hypothesis(listing)
    for change, message in (
        ({"hypothesis_id": "2026-0001"}, "hypothesis_id"),
        ({"family": "Earnings Drift"}, "family"),
        ({"economic_rationale": "  "}, "must not be empty"),
        ({"max_trials": 0}, "max_trials"),
        ({"horizon_days": 0}, "horizon_days"),
        ({"data_period": {"dev_start": "2010-01-01", "vault_months": 6}}, "vault_months"),
        ({"surprise": 1}, "surprise"),
    ):
        with pytest.raises(ValueError, match=message):
            test_hypothesis(**{"hypothesis_id": "H-BAD-0001", **change})


# ------------------------------------------------------------------ registration


def test_registration_freezes_the_text_and_assigns_the_vault(book: reg.TrialRegistry) -> None:
    hid = new_id()
    first = book.register(test_hypothesis(hid, family="reg_a"), dt.date(2026, 12, 8))
    # The 18 calendar months that end on the registration date.
    assert (first.vault.start, first.vault.end) == (dt.date(2025, 6, 9), dt.date(2026, 12, 8))
    assert first.content_hash == test_hypothesis(hid, family="reg_a").content_hash()
    assert not first.vault_open
    assert not first.closed
    # The same text again: the first registration, whatever date is given.
    again = book.register(test_hypothesis(hid, family="reg_a"), dt.date(2027, 3, 1))
    assert again.registered_on == dt.date(2026, 12, 8)
    assert again.vault == first.vault
    assert book.registration(hid).hypothesis == first.hypothesis
    with pytest.raises(reg.HypothesisFrozen, match="different text"):
        book.register(test_hypothesis(hid, family="reg_a", max_trials=500), dt.date(2026, 12, 9))
    with pytest.raises(reg.UnknownHypothesis, match="not registered"):
        book.registration("H-NOPE-0001")


def test_a_derived_hypothesis_stays_in_the_family(book: reg.TrialRegistry) -> None:
    parent, child = new_id(), new_id()
    book.register(test_hypothesis(parent, family="reg_b"), TEST_REGISTERED_ON)
    with pytest.raises(reg.RegistryError, match="must stay in its family"):
        book.register(
            test_hypothesis(child, family="reg_other", derived_from=parent), TEST_REGISTERED_ON
        )
    with pytest.raises(reg.UnknownHypothesis):
        book.register(
            test_hypothesis(child, family="reg_b", derived_from="H-NOPE-0001"), TEST_REGISTERED_ON
        )
    book.register(test_hypothesis(child, family="reg_b", derived_from=parent), TEST_REGISTERED_ON)
    assert book.registration(child).hypothesis.derived_from == parent


# ------------------------------------------------------------------ trials


def test_a_trial_comes_back_as_it_was_logged(book: reg.TrialRegistry) -> None:
    hid = new_id()
    book.register(test_hypothesis(hid, family="reg_c"), TEST_REGISTERED_ON)
    logged = log(book, hid, "p1")
    (found,) = book.trials(hid)
    assert found == logged  # every field but the return arrays
    assert (found.researcher, found.code_sha, found.dirty_flag) == ("asha", "abc123", False)
    assert (found.engine, found.param_hash, found.date_range) == ("vector", "p1", SPAN)
    assert (found.data_snapshot_id, found.universe_id) == ("snap-1", "synthetic")
    assert found.cfg == {"exec_px": "open", "lookback": 5}
    assert found.result_hash == "rp1"
    assert (found.status, found.diagnostic, found.vault_touched) == ("finished", False, False)
    assert found.metrics["observations"] == 8.0
    assert found.metrics["sharpe_net"] == pytest.approx(logged.metrics["sharpe_net"])
    assert found.ts.tzinfo is not None
    matrix = book.trial_matrix(hid)
    assert matrix.sessions == DAYS
    assert matrix.trial_ids == (logged.trial_id,)
    assert matrix.returns[:, 0] == pytest.approx(np.linspace(-0.01, 0.02, 8))
    ticket = book.admit(hid, engine="vector", param_hash="p2", date_range=SPAN)
    with pytest.raises(reg.RegistryError, match="one net and one gross"):
        book.log_trial(
            ticket,
            cfg={},
            metrics={},
            sessions=DAYS,
            returns_net=np.zeros(3),
            returns_gross=np.zeros(8),
            result_hash="",
        )


def test_counting_trials_for_the_deflated_sharpe_ratio(book: reg.TrialRegistry) -> None:
    """Spec 08 s5.4 rule 3: distinct configurations over the family; a repeat on the
    same dates counts once, other dates count again, failed runs do not count."""
    first, second = new_id(), new_id()
    family = f"reg_d_{first[-4:]}"
    book.register(test_hypothesis(first, family=family), TEST_REGISTERED_ON)
    book.register(test_hypothesis(second, family=family, derived_from=first), TEST_REGISTERED_ON)
    log(book, first, "p1")
    log(book, first, "p1")  # the same configuration on the same dates
    log(book, first, "p2")
    log(book, first, "p1", span=(DAYS[0], DAYS[4]), sessions=DAYS[:5], returns=np.full(5, 0.01))
    log(book, second, "p3")
    failed = book.admit(first, engine="event", param_hash="p9", date_range=SPAN)
    book.log_failure(failed, cfg={"x": 1}, error=BacktestError("NAV is not positive"))

    assert book.n_raw(first, family=False) == 3
    assert book.n_raw(first) == 4
    assert book.n_raw(second) == 4
    assert len(book.trials(first)) == 5
    assert len(book.trials(first, family=True)) == 6
    broken = [t for t in book.trials(first) if t.status == "failed"]
    assert [(t.engine, t.error) for t in broken] == [
        ("event", "BacktestError: NAV is not positive")
    ]
    # The matrix has one column per counted trial, on the sessions they share.
    matrix = book.trial_matrix(first)
    assert matrix.returns.shape == (5, 4)
    assert matrix.sessions == DAYS[:5]
    assert book.trial_matrix(first, family=False).returns.shape == (5, 3)


def test_the_trial_budget_is_enforced(book: reg.TrialRegistry) -> None:
    hid = new_id()
    book.register(test_hypothesis(hid, family="reg_e", max_trials=2), TEST_REGISTERED_ON)
    log(book, hid, "p1")
    log(book, hid, "p2")
    log(book, hid, "p1")  # a repeat is not a new configuration
    with pytest.raises(reg.TrialBudgetExceeded, match="max_trials = 2"):
        book.admit(hid, engine="vector", param_hash="p3", date_range=SPAN)
    with pytest.raises(reg.TrialBudgetExceeded):
        book.admit(hid, engine="vector", param_hash="p1", date_range=(DAYS[0], DAYS[3]))


def test_a19_the_vault_opens_once_and_a_closed_hypothesis_takes_no_trials(
    book: reg.TrialRegistry,
) -> None:
    hid = new_id()
    registered = book.register(test_hypothesis(hid, family="reg_f"), dt.date(2026, 6, 1))
    assert (registered.vault.start, registered.vault.end) == (
        dt.date(2024, 12, 2),
        dt.date(2026, 6, 1),
    )
    with pytest.raises(VaultAccessError, match="has not been opened"):
        book.admit(hid, engine="vector", param_hash="p1", date_range=SPAN)  # April 2026
    before = (dt.date(2024, 1, 1), dt.date(2024, 11, 29))
    assert not book.admit(hid, engine="vector", param_hash="p1", date_range=before).vault_touched
    with pytest.raises(reg.RegistryError, match="who opens it and why"):
        book.open_vault(hid, by="asha", reason=" ")
    opened = book.open_vault(hid, by="asha", reason="S3 review passed; step 8")
    assert opened.vault_open
    assert opened.vault_opened_at is not None
    assert book.registration(hid).vault_opened_by == "asha"
    assert book.registration(hid).vault_reason == "S3 review passed; step 8"
    with pytest.raises(reg.VaultAlreadyOpen, match="by asha"):
        book.open_vault(hid, by="ravi", reason="again")
    assert book.registration(hid).vault_opened_at == opened.vault_opened_at  # not moved
    # Now a run on vault dates is admitted, and marked.
    assert log(book, hid, "p1").vault_touched
    assert book.trials(hid)[0].vault_touched

    with pytest.raises(reg.RegistryError, match="needs a reason"):
        book.close(hid, reason="")
    closed = book.close(hid, reason="vault Sharpe below zero")
    assert closed.closed
    assert book.close(hid, reason="another reason").closed_reason == "vault Sharpe below zero"
    with pytest.raises(reg.HypothesisClosed, match="vault Sharpe below zero"):
        book.admit(hid, engine="vector", param_hash="p2", date_range=SPAN)
    with pytest.raises(reg.HypothesisClosed):
        book.open_vault(hid, by="asha", reason="retry")
    assert len(book.trials(hid)) == 1  # the record stays


def test_notes(book: reg.TrialRegistry) -> None:
    hid = new_id()
    book.register(test_hypothesis(hid, family="reg_g"), TEST_REGISTERED_ON)
    assert book.notes(hid) == []
    book.note(hid, "Plotted the trial returns by year in a notebook.")
    book.note(hid, " Looked at the 2020 drawdown. ")
    assert [(n.researcher, n.text) for n in book.notes(hid)] == [
        ("asha", "Plotted the trial returns by year in a notebook."),
        ("asha", "Looked at the 2020 drawdown."),
    ]
    with pytest.raises(reg.RegistryError, match="needs text"):
        book.note(hid, "  ")
    with pytest.raises(reg.UnknownHypothesis):
        book.note("H-NOPE-0001", "x")
    with pytest.raises(reg.RegistryError, match="no finished trial"):
        book.trial_matrix(hid)


def test_trials_without_a_common_session(book: reg.TrialRegistry) -> None:
    hid = new_id()
    book.register(test_hypothesis(hid, family="reg_h"), TEST_REGISTERED_ON)
    log(book, hid, "p1", span=(DAYS[0], DAYS[3]), sessions=DAYS[:4], returns=np.full(4, 0.01))
    log(book, hid, "p1", span=(DAYS[4], DAYS[7]), sessions=DAYS[4:], returns=np.full(4, 0.01))
    with pytest.raises(reg.RegistryError, match="share no session"):
        book.trial_matrix(hid)


def test_the_mlflow_store_survives_a_new_client(mlflow_uri: tuple[str, str]) -> None:
    """What one process logs, another reads: nothing is kept in the client."""
    writer = MlflowRegistry(mlflow_uri[0], researcher="asha", artifact_root=mlflow_uri[1])
    hid = new_id()
    writer.register(test_hypothesis(hid, family="reg_i"), TEST_REGISTERED_ON)
    logged = log(writer, hid, "p1")
    assert logged.returns_uri.endswith("returns.parquet")
    writer.open_vault(hid, by="asha", reason="step 8")
    reader = MlflowRegistry(mlflow_uri[0], researcher="ravi", artifact_root=mlflow_uri[1])
    assert reader.registration(hid).vault_open
    (found,) = reader.trials(hid)
    assert found.returns_net is None  # loaded only when asked for
    assert found.returns_uri == logged.returns_uri
    assert reader.trial_matrix(hid).returns[:, 0] == pytest.approx(np.linspace(-0.01, 0.02, 8))
    assert reader.n_raw(hid) == 1


def test_mlflow_does_not_report_its_use() -> None:
    assert get_telemetry_client() is None


def test_provenance_and_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(reg.RegistryError, match="researcher"):
        reg.InMemoryRegistry(" ")
    monkeypatch.setenv("BT_GIT_SHA", "f00dfeed")
    assert detect_provenance("asha") == reg.Provenance("asha", "f00dfeed", False)
    monkeypatch.delenv("BT_GIT_SHA")
    here = detect_provenance("asha")  # this checkout
    assert len(here.code_sha) == 40
    assert here.dirty in (True, False)
    monkeypatch.setenv("PATH", "")
    assert detect_provenance("asha") == reg.Provenance("asha", "unknown", None)


def test_summary_metrics_leave_out_what_is_not_defined() -> None:
    assert summary_metrics(np.array([]), np.array([])) == {"observations": 0.0}
    flat = summary_metrics(np.zeros(5), np.zeros(5))
    assert flat == {"observations": 5.0, "return_total_net": 0.0, "max_drawdown": 0.0}
    one = summary_metrics(np.array([0.01]), np.array([0.011]))
    assert "sharpe_net" not in one
    assert one["return_total_net"] == pytest.approx(0.01)


# ------------------------------------------------------------------ the engines


def prices() -> PriceSet:
    close = np.array([[100.0, 50.0], [101.0, 50.5], [102.0, 49.0], [103.0, 51.0]])
    return PriceSet(
        sessions=DAYS[:4],
        ids=(1, 2),
        close=close,
        can_buy=np.ones(close.shape, dtype=bool),
        can_sell=np.ones(close.shape, dtype=bool),
        open=close * 0.999,
    )


def book_weights(first: float) -> Weights:
    return Weights((DAYS[0],), (1, 2), np.array([[first, 1.0 - first]]))


def invocations(engine: str) -> float:
    return REGISTRY.get_sample_value("bt_engine_invocations_total", {"engine": engine}) or 0.0


@pytest.mark.pitfall("P25", catches=True)
def test_a18_no_registry_no_run() -> None:
    reg.set_registry(None)
    with pytest.raises(reg.RegistryNotConfigured, match="every backtest is a registered trial"):
        vector_backtest(book_weights(0.5), prices(), hypothesis_id="H-TEST-0001", exec_px="open")
    with pytest.raises(BacktestError, match="needs a hypothesis_id"):
        vector_backtest(book_weights(0.5), prices(), hypothesis_id="", exec_px="open")


@pytest.mark.pitfall("P25", catches=True)
def test_a18_an_unregistered_hypothesis_is_refused(trial_registry: reg.InMemoryRegistry) -> None:
    with pytest.raises(reg.UnknownHypothesis, match="H-NEW-0001 is not registered"):
        vector_backtest(book_weights(0.5), prices(), hypothesis_id="H-NEW-0001", exec_px="open")
    assert trial_registry.trials("H-TEST-0001") == []


@pytest.mark.pitfall("P25")
def test_p25_every_engine_run_is_on_record(trial_registry: reg.InMemoryRegistry) -> None:
    """Pitfall P25: the number of engine invocations equals the number of registry
    runs, whatever the run was: a repeat, a diagnostic, a run that raised."""
    before = invocations("vector")
    kwargs = {"hypothesis_id": "H-TEST-0001", "exec_px": "open"}
    first = vector_backtest(book_weights(0.5), prices(), **kwargs)  # type: ignore[arg-type]
    vector_backtest(book_weights(0.5), prices(), **kwargs)  # type: ignore[arg-type]
    vector_backtest(book_weights(0.3), prices(), **kwargs)  # type: ignore[arg-type]
    vector_backtest(
        book_weights(0.5),
        prices(),
        hypothesis_id="H-TEST-0001",
        exec_px="close",
        delay_days=0,
        diagnostic=True,
    )
    with pytest.raises(BacktestError, match="above max_gross"):
        vector_backtest(
            Weights((DAYS[0],), (1, 2), np.array([[0.9, 0.9]])),
            prices(),
            **kwargs,  # type: ignore[arg-type]
        )
    runs = trial_registry.trials("H-TEST-0001")
    assert invocations("vector") - before == len(runs) == 5
    assert [run.status for run in runs] == ["finished"] * 4 + ["failed"]
    assert runs[4].error.startswith("BacktestError: weights decided on")
    assert [run.diagnostic for run in runs] == [False, False, False, True, False]
    # Three distinct configurations: the repeat counts once, the diagnostic counts.
    assert trial_registry.n_raw("H-TEST-0001") == 3
    assert runs[0].param_hash == runs[1].param_hash != runs[2].param_hash
    # The record holds what the engine returned.
    assert first.trial_id == runs[0].trial_id
    assert runs[0].result_hash == first.result_hash
    assert runs[0].returns_net == pytest.approx(first.returns_net)
    assert runs[0].date_range == (DAYS[0], DAYS[3])
    assert runs[0].cfg["exec_px"] == "open"
    assert runs[0].metrics["promotable"] == 0.0  # no costs
    # A call refused before admission is not an engine run.
    with pytest.raises(reg.UnknownHypothesis):
        vector_backtest(book_weights(0.5), prices(), hypothesis_id="H-NEW-0001", exec_px="open")
    assert invocations("vector") - before == 5


def test_the_engine_respects_the_budget_and_an_explicit_registry() -> None:
    own = reg.InMemoryRegistry("asha")
    own.register(test_hypothesis("H-OWN-0001", max_trials=1), TEST_REGISTERED_ON)
    run = vector_backtest(
        book_weights(0.5),
        prices(),
        hypothesis_id="H-OWN-0001",
        exec_px="open",
        registry=own,
        universe_id="two_stocks",
        data_snapshot_id="snap-9",
    )
    (record,) = own.trials("H-OWN-0001")
    assert (record.trial_id, record.universe_id, record.data_snapshot_id) == (
        run.trial_id,
        "two_stocks",
        "snap-9",
    )
    with pytest.raises(reg.TrialBudgetExceeded):
        vector_backtest(
            book_weights(0.4), prices(), hypothesis_id="H-OWN-0001", exec_px="open", registry=own
        )
    # The vault: a hypothesis registered in mid-2026 cannot be run on April 2026.
    own.register(test_hypothesis("H-OWN-0002"), dt.date(2026, 6, 1))
    with pytest.raises(VaultAccessError):
        vector_backtest(
            book_weights(0.5), prices(), hypothesis_id="H-OWN-0002", exec_px="open", registry=own
        )


def test_the_trial_matrix_feeds_the_overfitting_statistics(
    trial_registry: reg.InMemoryRegistry,
) -> None:
    """Twelve configurations run through the engine come out of the registry as the
    matrix that PBO and the effective trial count take."""
    rng = np.random.default_rng(1)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.02, size=(64, 4)), axis=0)
    days = tuple(dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(64))
    world = PriceSet(
        sessions=days,
        ids=(1, 2, 3, 4),
        close=close,
        can_buy=np.ones(close.shape, dtype=bool),
        can_sell=np.ones(close.shape, dtype=bool),
        open=close,
    )
    for _ in range(12):
        held = rng.dirichlet(np.ones(4))
        vector_backtest(
            Weights((days[0],), world.ids, held[None, :]),
            world,
            hypothesis_id="H-TEST-0002",
            exec_px="open",
        )
    matrix = trial_registry.trial_matrix("H-TEST-0002")
    assert matrix.returns.shape == (64, 12)
    assert trial_registry.n_raw("H-TEST-0002") == 12
    assert 0.0 <= overfit.pbo_cscv(matrix.returns[1:], blocks=4).pbo <= 1.0
    assert overfit.effective_trials(matrix.returns[1:]).n_raw == 12


def test_use_registry_restores_the_previous_one(trial_registry: reg.InMemoryRegistry) -> None:
    other = reg.InMemoryRegistry("ravi")
    with reg.use_registry(other) as inside:
        assert reg.active_registry() is other is inside
    assert reg.active_registry() is trial_registry


# ------------------------------------------------------------------ from settings


def test_the_registry_from_settings(mlflow_uri: tuple[str, str]) -> None:
    def settings(**values: str) -> Settings:
        return Settings(_env_file=None, **values)  # type: ignore[call-arg, arg-type]

    with pytest.raises(ConfigError, match="BT_MLFLOW_TRACKING_URI is not set"):
        reg.registry_from_settings(settings(researcher="asha"))
    with pytest.raises(ConfigError, match="BT_RESEARCHER is not set"):
        reg.registry_from_settings(settings(mlflow_tracking_uri=mlflow_uri[0], researcher=" "))
    ready = settings(mlflow_tracking_uri=mlflow_uri[0], researcher="asha")
    built = reg.registry_from_settings(ready)
    assert isinstance(built, MlflowRegistry)
    assert built.provenance.researcher == "asha"
    reg.set_registry(None)
    active = reg.activate_registry(ready)
    assert reg.active_registry() is active
