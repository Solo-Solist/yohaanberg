# ADR 0038: P2 research core implementation choices (trial registry)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-08: the library (`bt/eval/registry/`: `hypothesis.py`, `core.py`, `mlflow_store.py`, `factory.py`; the engine entry points in `bt/eval/vector.py` and `bt/eval/event/engine.py`) and the server in the stack (`docker/mlflow/Dockerfile`, service `mlflow` in `docker-compose.yml`). Continues ADR 0037. Spec: 08 D5, s5.2 (vault), s5.4, s8.2, pitfall P25, tests A18, A19.

## Decisions

1. **The rules are in one class, the store is replaceable.** `TrialRegistry` holds every rule (frozen text, budget, vault, counting); a store only saves and loads records. Two stores: `MlflowRegistry` (the spec's backend) and `InMemoryRegistry` (tests). Both pass the same rule tests.
2. **The engines find the registry themselves.** `vector_backtest` and `EventEngine.run` take the active registry (`set_registry`, `use_registry`) or an explicit one. With none they raise `RegistryNotConfigured`. There is no flag to run off the record.
3. **Admission before the run, logging after it.** `admit` refuses an unregistered or closed hypothesis, a run whose sessions reach into an unopened vault, and a new configuration beyond `max_trials`. A run that raises after admission is logged as a failed run with its error; it is on record and does not count as a trial.
4. **What counts as one trial**: a configuration (`param_hash`) on a date range. A repeat on the same dates counts once, the same configuration on other dates counts again, diagnostic runs count (spec 08 s5.4 rules 1 and 3). The count is over the family: every hypothesis with the same `family` field.
5. **`param_hash` of the vectorised engine** covers the weights themselves (dates, ids, values), execution price, delay, `max_gross`, the cost settings and whether a cash return was given. Two different weight matrices are two trials.
6. **`param_hash` of the event engine** covers the settings, the strategy class and the strategy's `params` (a mapping of plain values the strategy exposes). A strategy without `params` gets a fresh value on every run, so each run is a new trial: an unknown configuration is over-counted, never under-counted.
7. **The hypothesis file is validated and frozen.** Unknown keys, empty text and the template's `<...>` placeholders are refused. Registration stores the content hash; the same id with another text raises `HypothesisFrozen`; the same text again returns the first registration.
8. **The vault is assigned at registration**: the `vault_months` calendar months that end on the registration date (`VaultWindow.before`, P2-03), at least 12, default 18. The file says 24 for weekly strategies; nothing checks the rebalance frequency yet.
9. **The vault opens once.** `open_vault` needs who and why, stamps the time and refuses a second call. Runs on vault dates after that are marked `vault_touched`. `close` kills a hypothesis: it stays on record and takes no more trials.
10. **Provenance**: the image's build SHA (`BT_GIT_SHA`), else `git rev-parse HEAD` and whether the checkout is dirty, else `unknown`.
11. **Stored per trial**: every field of spec 08 s5.4 rule 2. Daily net and gross returns go to a Parquet artifact; configuration and metrics to JSON artifacts; identity fields to tags; finite metrics also as MLflow metrics.
12. **MLflow mapping**: experiment `bt/<family>`; a trial is a run of kind `trial`; a hypothesis is a run of kind `hypothesis` with the frozen text as an artifact; a note is a run of kind `note`. Tags `stage`, `diagnostic`, `vault_touched` as the spec names them.
13. **Client package `mlflow-skinny`** (3.18 at the time), not the full `mlflow`: the application only needs the tracking client and the database store.
14. **The engine invocation counter** `bt_engine_invocations_total{engine}` is incremented on admission. P25 compares it with the runs on record.
15. **The server is its own image** (`docker/mlflow/Dockerfile`: the application's pinned Python base, `mlflow` at the client's version, `psycopg2-binary`), service `mlflow` in the compose profile `research`, used together with `core`. It runs as an unprivileged user and publishes on the bind address only.
16. **Metadata in Postgres, database `mlflow`** (created by the init script on a new data volume; on an older volume `CREATE DATABASE mlflow` once by hand). The URL is the secret file `mlflow_db_url`, read into the environment at start, so the password is neither in the compose file nor in the process arguments. The URL names the driver (`postgresql+psycopg2://`): with SQLAlchemy 2.1 a bare `postgresql://` selects psycopg 3, which the server image does not have.
17. **Artifacts on the server's volume, served by the server** (`--artifacts-destination /mlartifacts`). A client sees `mlflow-artifacts:/...` and holds no storage credential.
18. **Host-header check on**: `--allowed-hosts "mlflow:5000,localhost:*,127.0.0.1:*"`. Other containers reach the server by its service name; a foreign Host header is refused.
19. **A research process builds its registry from settings**: `activate_registry()` reads `BT_MLFLOW_TRACKING_URI` and `BT_RESEARCHER`; either missing is a `ConfigError`.
20. **MLflow's usage reporting is off** (added 2026-12-29), in the client (`mlflow_store.py`) and in the server image. It is on by default since MLflow 3.2 and calls the makers' servers from every research process.

## Deviation from the spec

- **No MinIO.** Spec 08 s5.4 rule 5 names MinIO as the artifact store. MinIO's community edition stopped publishing images and binaries in October 2025 and its repository was archived in 2026 (https://dev.to/rosgluk/minio-ce-in-2026-retired-upstream-source-only-and-what-to-use-1k02, read 2026-12-08; one secondary source). Instead the MLflow server keeps artifacts on its own volume and serves them, so clients need no object-store credentials. An S3 bucket can replace the volume later without a change to this code.

## Limits

- **MLflow does not make anything immutable.** Tags can be overwritten and runs deleted by anyone with write access to the tracking database. "Frozen" and "opens once" hold only for writes that go through `TrialRegistry`.
- **The budget check and the vault opening are not atomic.** Two processes can both pass a check before either writes. One researcher on one machine is the present use.
- **Reading a family means one search per call and one artifact download per trial.** Fine for hundreds of trials; thousands need a cache.
- **The portal is not wired to the registry yet.** A portal still gets `vault=` and `vault_open=` from its caller; pass `registration.vault` and `registration.vault_open`. The engines refuse vault dates on their own.

## Evidence

| Item | Finding | Where |
|---|---|---|
| Template | Refused until every placeholder is filled; seven kinds of bad file refused | `tests/unit/eval/registry/test_registry.py` |
| Rules on both stores | Freeze, family of a derived hypothesis, a trial read back field by field, counting (repeat, other dates, failed run, family), budget, notes, matrix on common sessions: each test runs in memory and on MLflow over a local database | same |
| A19 | A run on vault dates is refused; the vault opens once (second call refused, time not moved); runs after that are marked; a closed hypothesis takes no trial and cannot reopen | same |
| A18 | No registry: `RegistryNotConfigured`; empty id: refused; unregistered id: `UnknownHypothesis` | same |
| P25 | Five vectorised runs (a repeat, another configuration, a diagnostic, one that raises): counter = runs on record = 5, three distinct trials | same |
| Event engine | Six runs: with `params` two configurations count as two, without `params` every run counts; the failed run is on record with its error | `tests/unit/eval/event/test_engine.py` |
| Across processes | A second MLflow client reads what the first wrote, returns included | `test_registry.py` |
| Live server | Stack service healthy on Postgres; three engine runs and a failed one logged through the server and read back by a second client, artifact address `mlflow-artifacts:/`, vault opened once, note stored; Host `mlflow:5000` accepted and `evil.example` refused; process runs as uid 10002 with no password in its arguments. Run here on 2026-12-08; in CI only after the branch is pushed | `tests/integration/test_trial_registry.py` |
| To the statistics | Twelve engine runs come out as the 64 x 12 matrix that PBO and the effective trial count take | same |

## Not done

- Backup of the `mlflow` database and the artifact volume (P4-15 covers backups).
- Login on the MLflow server: it has none; the bind address and the VPN are the protection, as for Prefect.
- A scan of the server image in CI (`scripts/scan-image.sh` expects the application's layout).
- A command to register a hypothesis file and to open a vault.
- Stage changes (S1 to S6) on the registry, the review record, the model registry for promoted models.
- A check that a weekly strategy asked for a 24-month vault.
