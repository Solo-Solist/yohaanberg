"""The trial registry on MLflow tracking (spec 08 s5.4 rule 5).

Experiments are hypothesis families (``bt/<family>``); runs are trials. A hypothesis is
itself a run of kind ``hypothesis`` that holds the frozen text; notes are runs of kind
``note``. Works against a tracking server and against a local database URI.

MLflow lets tags be overwritten. "Frozen" and "opens once" are enforced by
``TrialRegistry``, not by the store: the database must not be writable by anything else.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# MLflow reports its use to its makers unless this is set before the first import.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
from mlflow.entities import Metric, Run, RunTag, ViewType
from mlflow.tracking import MlflowClient

from bt.common.hashing import canonical_json
from bt.data.portal import VaultWindow
from bt.eval.registry.core import (
    Note,
    Provenance,
    Registration,
    RegistryError,
    TrialRecord,
    TrialRegistry,
)
from bt.eval.registry.hypothesis import Hypothesis

_PAGE = 1000
_TAG_LIMIT = 4000  # MLflow truncates or refuses longer tag values


def _text(value: Any) -> str:
    return "" if value is None else str(value)


class MlflowRegistry(TrialRegistry):
    def __init__(
        self,
        tracking_uri: str,
        *,
        researcher: str,
        artifact_root: str | None = None,
        provenance: Provenance | None = None,
    ) -> None:
        """``artifact_root`` is only for a local database URI; a tracking server assigns
        the artifact location itself."""
        super().__init__(researcher, provenance)
        self._client = MlflowClient(tracking_uri=tracking_uri)
        self._artifact_root = artifact_root

    # ------------------------------------------------------------------ helpers

    def _experiment(self, family: str, create: bool = False) -> str | None:
        name = f"bt/{family}"
        found = self._client.get_experiment_by_name(name)
        if found is not None:
            return str(found.experiment_id)
        if not create:
            return None
        location = None if self._artifact_root is None else f"{self._artifact_root}/{family}"
        return str(self._client.create_experiment(name, artifact_location=location))

    def _experiments(self) -> list[str]:
        found = self._client.search_experiments(filter_string="name LIKE 'bt/%'")
        return [str(experiment.experiment_id) for experiment in found]

    def _runs(self, experiments: list[str], **tags: str) -> list[Run]:
        if not experiments:
            return []
        clause = " and ".join(f"tags.{key} = '{value}'" for key, value in tags.items())
        runs: list[Run] = []
        token = None
        while True:
            page = self._client.search_runs(
                experiments,
                filter_string=clause,
                run_view_type=ViewType.ACTIVE_ONLY,
                max_results=_PAGE,
                page_token=token,
            )
            runs.extend(page)
            token = page.token
            if not token:
                return runs

    def _start(self, experiment: str, name: str, tags: dict[str, str]) -> str:
        run = self._client.create_run(experiment, tags=tags, run_name=name)
        return str(run.info.run_id)

    def _read(self, run_id: str, path: str) -> bytes:
        with tempfile.TemporaryDirectory() as folder:
            local = self._client.download_artifacts(run_id, path, folder)
            return Path(local).read_bytes()

    def _write(self, run_id: str, path: str, data: bytes) -> None:
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / Path(path).name
            local.write_bytes(data)
            self._client.log_artifact(run_id, str(local))

    # ------------------------------------------------------------------ registrations

    def _registration_run(self, hypothesis_id: str) -> Run | None:
        runs = self._runs(self._experiments(), bt_kind="hypothesis", bt_hypothesis_id=hypothesis_id)
        if len(runs) > 1:
            raise RegistryError(f"{hypothesis_id} is registered {len(runs)} times in the store")
        return runs[0] if runs else None

    def _registration(self, run: Run) -> Registration:
        tags = run.data.tags
        hypothesis = Hypothesis.model_validate_json(self._read(run.info.run_id, "hypothesis.json"))
        opened = tags.get("bt_vault_opened_at", "")
        return Registration(
            hypothesis,
            tags["bt_content_hash"],
            dt.date.fromisoformat(tags["bt_registered_on"]),
            VaultWindow(
                dt.date.fromisoformat(tags["bt_vault_start"]),
                dt.date.fromisoformat(tags["bt_vault_end"]),
            ),
            dt.datetime.fromisoformat(opened) if opened else None,
            tags.get("bt_vault_opened_by", ""),
            tags.get("bt_vault_reason", ""),
            tags.get("bt_closed_reason", ""),
        )

    def _save_registration(self, registration: Registration) -> None:
        hypothesis = registration.hypothesis
        run = self._registration_run(hypothesis.hypothesis_id)
        if run is None:
            experiment = self._experiment(hypothesis.family, create=True)
            if experiment is None:  # pragma: no cover - create=True always returns one
                raise RegistryError("the family experiment could not be created")
            run_id = self._start(
                experiment,
                hypothesis.hypothesis_id,
                {
                    "bt_kind": "hypothesis",
                    "bt_hypothesis_id": hypothesis.hypothesis_id,
                    "bt_content_hash": registration.content_hash,
                    "bt_registered_on": registration.registered_on.isoformat(),
                    "bt_vault_start": registration.vault.start.isoformat(),
                    "bt_vault_end": registration.vault.end.isoformat(),
                    "bt_researcher": self.provenance.researcher,
                    "stage": "S1",
                },
            )
            self._write(run_id, "hypothesis.json", hypothesis.model_dump_json().encode())
            self._client.set_terminated(run_id, status="FINISHED")
            return
        run_id = run.info.run_id
        if registration.vault_opened_at is not None:
            self._client.set_tag(
                run_id, "bt_vault_opened_at", registration.vault_opened_at.isoformat()
            )
            self._client.set_tag(run_id, "bt_vault_opened_by", registration.vault_opened_by)
            self._client.set_tag(run_id, "bt_vault_reason", registration.vault_reason[:_TAG_LIMIT])
        if registration.closed_reason:
            self._client.set_tag(
                run_id, "bt_closed_reason", registration.closed_reason[:_TAG_LIMIT]
            )

    def _load_registration(self, hypothesis_id: str) -> Registration | None:
        run = self._registration_run(hypothesis_id)
        return None if run is None else self._registration(run)

    def _family(self, family: str) -> list[Registration]:
        experiment = self._experiment(family)
        if experiment is None:
            return []
        return [self._registration(run) for run in self._runs([experiment], bt_kind="hypothesis")]

    # ------------------------------------------------------------------ trials

    def _save_trial(self, record: TrialRecord) -> TrialRecord:
        family = self.registration(record.hypothesis_id).hypothesis.family
        experiment = self._experiment(family, create=True)
        if experiment is None:  # pragma: no cover - create=True always returns one
            raise RegistryError("the family experiment could not be created")
        tags = {
            "bt_kind": "trial",
            "bt_trial_id": record.trial_id,
            "bt_hypothesis_id": record.hypothesis_id,
            "bt_parent_trial_id": record.parent_trial_id,
            "bt_researcher": record.researcher,
            "bt_ts": record.ts.isoformat(),
            "bt_code_sha": record.code_sha,
            "bt_dirty": _text(record.dirty_flag),
            "bt_data_snapshot_id": record.data_snapshot_id,
            "bt_engine": record.engine,
            "bt_param_hash": record.param_hash,
            "bt_date_start": record.date_range[0].isoformat(),
            "bt_date_end": record.date_range[1].isoformat(),
            "bt_universe_id": record.universe_id,
            "bt_result_hash": record.result_hash,
            "bt_status": record.status,
            "bt_error": record.error[:_TAG_LIMIT],
            "diagnostic": str(record.diagnostic).lower(),
            "vault_touched": str(record.vault_touched).lower(),
            "stage": "S2",
        }
        run_id = self._start(experiment, record.trial_id, tags)
        self._write(run_id, "cfg.json", canonical_json(record.cfg))
        self._write(run_id, "metrics.json", canonical_json(record.metrics))
        stamp = int(record.ts.timestamp() * 1000)
        numbers = [
            Metric(name, float(value), stamp, 0)
            for name, value in record.metrics.items()
            if np.isfinite(value)
        ]
        if numbers:
            self._client.log_batch(run_id, metrics=numbers)
        uri = ""
        if record.returns_net is not None and record.returns_gross is not None:
            table = pa.table(
                {
                    "trade_date": pa.array(record.sessions, type=pa.date32()),
                    "return_net": record.returns_net,
                    "return_gross": record.returns_gross,
                }
            )
            buffer = io.BytesIO()
            pq.write_table(table, buffer)
            self._write(run_id, "returns.parquet", buffer.getvalue())
            uri = f"{self._client.get_run(run_id).info.artifact_uri}/returns.parquet"
            self._client.log_batch(run_id, tags=[RunTag("bt_returns_uri", uri)])
        self._client.set_terminated(
            run_id, status="FINISHED" if record.status == "finished" else "FAILED"
        )
        return replace(record, returns_uri=uri)

    def _trial(self, run: Run) -> TrialRecord:
        tags = run.data.tags
        dirty = tags.get("bt_dirty", "")
        run_id = run.info.run_id
        return TrialRecord(
            trial_id=tags["bt_trial_id"],
            hypothesis_id=tags["bt_hypothesis_id"],
            parent_trial_id=tags.get("bt_parent_trial_id", ""),
            researcher=tags.get("bt_researcher", ""),
            ts=dt.datetime.fromisoformat(tags["bt_ts"]),
            code_sha=tags.get("bt_code_sha", ""),
            dirty_flag=None if dirty == "" else dirty == "True",
            data_snapshot_id=tags.get("bt_data_snapshot_id", ""),
            engine=tags.get("bt_engine", ""),
            cfg=json.loads(self._read(run_id, "cfg.json")),
            param_hash=tags["bt_param_hash"],
            date_range=(
                dt.date.fromisoformat(tags["bt_date_start"]),
                dt.date.fromisoformat(tags["bt_date_end"]),
            ),
            universe_id=tags.get("bt_universe_id", ""),
            metrics=json.loads(self._read(run_id, "metrics.json")),
            result_hash=tags.get("bt_result_hash", ""),
            diagnostic=tags.get("diagnostic") == "true",
            vault_touched=tags.get("vault_touched") == "true",
            status="finished" if tags.get("bt_status") == "finished" else "failed",
            error=tags.get("bt_error", ""),
            returns_uri=tags.get("bt_returns_uri", ""),
        )

    def _trial_runs(self, hypothesis_id: str) -> list[Run]:
        return self._runs(self._experiments(), bt_kind="trial", bt_hypothesis_id=hypothesis_id)

    def _load_trials(self, hypothesis_id: str) -> list[TrialRecord]:
        return [self._trial(run) for run in self._trial_runs(hypothesis_id)]

    def _load_returns(self, record: TrialRecord) -> TrialRecord:
        if record.returns_net is not None:
            return record
        runs = self._runs(self._experiments(), bt_kind="trial", bt_trial_id=record.trial_id)
        if len(runs) != 1:
            raise RegistryError(f"trial {record.trial_id} is stored {len(runs)} times")
        table = pq.read_table(io.BytesIO(self._read(runs[0].info.run_id, "returns.parquet")))
        return replace(
            record,
            sessions=tuple(table.column("trade_date").to_pylist()),
            returns_net=table.column("return_net").to_numpy(),
            returns_gross=table.column("return_gross").to_numpy(),
        )

    # ------------------------------------------------------------------ notes

    def _save_note(self, note: Note, family: str) -> None:
        experiment = self._experiment(family, create=True)
        if experiment is None:  # pragma: no cover - create=True always returns one
            raise RegistryError("the family experiment could not be created")
        run_id = self._start(
            experiment,
            f"note {note.hypothesis_id}",
            {
                "bt_kind": "note",
                "bt_hypothesis_id": note.hypothesis_id,
                "bt_researcher": note.researcher,
                "bt_ts": note.ts.isoformat(),
            },
        )
        self._write(run_id, "note.txt", note.text.encode())
        self._client.set_terminated(run_id, status="FINISHED")

    def _load_notes(self, hypothesis_id: str) -> list[Note]:
        runs = self._runs(self._experiments(), bt_kind="note", bt_hypothesis_id=hypothesis_id)
        return [
            Note(
                hypothesis_id,
                run.data.tags.get("bt_researcher", ""),
                dt.datetime.fromisoformat(run.data.tags["bt_ts"]),
                self._read(run.info.run_id, "note.txt").decode(),
            )
            for run in runs
        ]
