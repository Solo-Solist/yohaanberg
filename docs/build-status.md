# Build status

Plan: `docs/spec/14-build-plan.md`. Decisions: `docs/spec/00-README.md` and `docs/adr/`.

## P0 Foundations

| Ticket | Status | Acceptance evidence |
|---|---|---|
| P0-01 Repo skeleton | Done | `uv run pytest` and `uv run mypy` pass |
| P0-02 CI pipeline | Done | `.github/workflows/ci.yml`; every grep-gate rule has a failing fixture in `tests/unit/test_grep_gate.py` |
| P0-03 Settings and config | Done | `tests/unit/test_config.py`: 10 invalid-config cases each fail with file and field path |
| P0-04 Time and calendars | Done | `tests/unit/test_calendars.py`: 53 known days 2010-2026, Thursday to Tuesday switch on 2025-09-01, holiday shifts |
| P0-05 Run manifest | Done | `test_two_identical_runs_give_identical_manifests_and_outputs` |
| P0-06 Compose skeleton | Done | `docker compose --profile core up --wait` healthy; `tests/integration/test_core_stack.py` |
| P0-07 Secrets | Done except the real key | Round trip tested with a throwaway age key; `scripts/scan-image.sh` passes. The real age key and `secrets.enc.yaml` need the user (see `docs/secrets.md`) |
| P0-08 Observability base | Done in dry run | Stopping Redis produced a P1 alert through Prometheus, Alertmanager and the notifier. "Test alert reaches Telegram" needs a bot token from the user |
| P0-09 ADRs | Done | `docs/adr/0001` to `0021`, one per register row, plus `0022` |

## Needs the user

- Telegram bot token and chat id (finishes P0-08).
- Running `scripts/secrets-init.sh` on the machine that will hold the age key (finishes P0-07).
- Open decisions from the spec: long-short or long-only, target capital, legal entity, licensed NSE feed timing, PIT fundamentals vendor, options in year one.

## Next: P1 Data spine

Starts with P1-01 raw landing zone, P1-02 HTTP client and P1-03 security master. The full backfill (P1-20) must run from an Indian IP.
