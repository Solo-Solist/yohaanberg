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

## P1 Data spine

| Ticket | Status | Acceptance evidence |
|---|---|---|
| P1-01 Raw landing zone | Done; S3 backend not run against a real bucket | `tests/unit/data/test_raw_store.py`: re-fetch dedupes, manifest lists hashes; `tests/integration/test_raw_catalog.py` |
| P1-02 HTTP client | Done | `tests/unit/data/test_http_client.py`: AT-15 burst and breaker, 403/429/5xx, redirect to `.in`; `test_fetch.py` |
| P1-03 Security master | Done | `tests/integration/test_security_master.py`: Kotak ISIN change 2026-01-14 and Zomato to Eternal rename each keep one `security_id`; exclusion constraints enforced |
| P1-04 CM bhavcopy parser, legacy | Code done; real-file check pending | Synthetic: 20 random days reconcile to source row counts. Real files: run `python -m bt.jobs.check_cm_bhavcopy --from 2010-01-04 --to 2024-07-05 --days 20` from the Indian IP |
| P1-05 CM bhavcopy parser, UDiFF | Code done; real-file check pending | Synthetic: overlap week identical in both formats, AT-01 continuity across the switch. Real files: `python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-05 --overlap` |
| P1-06 to P1-21 | Not started | |

Choices, verified facts and what is still UNVERIFIED: `docs/adr/0023-p1-data-spine-choices.md`.

## Needs the user

- Telegram bot token and chat id (finishes P0-08).
- Running `scripts/secrets-init.sh` on the machine that will hold the age key (finishes P0-07).
- An Indian egress IP to run the two `check_cm_bhavcopy` commands above and, later, the backfill (P1-20).
- A bucket and AWS credentials if RAW should live on S3 (optional; local disk is the default).
- Open decisions from the spec: long-short or long-only, target capital, legal entity, licensed NSE feed timing, PIT fundamentals vendor, options in year one.

## Next

P1-06 delivery data, P1-07 F&O bhavcopy, P1-08 BSE bhavcopy, then P1-09 corporate actions, which also unlocks populating the security master from history.
