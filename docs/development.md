# Development

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose v2.

```bash
make setup          # install locked dependencies and git hooks
make check          # format, lint, mypy --strict, grep gate, unit tests, coverage gate
make up             # generate local dev secrets, build, start the core profile, wait for health
make integration    # integration tests against the running core profile
make down
```

| URL (loopback) | What |
|---|---|
| http://127.0.0.1:8080/api/v1/health | API liveness |
| http://127.0.0.1:8080/api/v1/health/deps | API readiness (Postgres with extensions, Redis) |
| http://127.0.0.1:8080/grafana/ | Grafana (user `admin`, password in `.secrets/grafana_admin_password`) |
| http://127.0.0.1:4200 | Prefect UI (`--profile batch`) |

Other profiles: `docker compose --profile core --profile batch --profile live up -d --wait`.

## Rules that CI enforces

- `ruff format --check`, `ruff check`, `mypy --strict` on `bt/` and `tools/`.
- Grep gate (`tools/grep_gate.py`): no order-entry code (R21), no market orders (R17), no credentials. No inline opt-out exists.
- gitleaks over the full history, and an image scan (`scripts/scan-image.sh`).
- Coverage of at least 85% on `bt/common`, `bt/eval`, `bt/costs`.
- Naive datetimes are lint errors (ruff `DTZ`) and runtime errors (`bt.common.timeutil`).

## Conventions

- One ticket from `docs/spec/14-build-plan.md` per commit, one phase per pull request.
- Config lives in `config/*.yaml` with a strict schema in `bt/common/config.py`. No constants in code.
- Anything unverified is marked `UNVERIFIED` in code or config and listed in the PR body.
- Every run writes `run_manifest.json` (`bt/common/manifest.py`).
- Building behind a TLS-inspecting proxy: pass the CA with `docker build --secret id=extra_ca,src=<ca.pem>`.

## Maintaining the trading calendar

- Yearly: when NSE publishes next year's holiday list, add the dates to `config/calendars/nse_holidays.csv`, add Muhurat and weekend sessions to `nse_special_sessions.csv`, and move `coverage_end` in `calendar.yaml`.
- `tools/build_holiday_seed.py` rebuilds the 2010-2026 seed from two open-source calendars and fails on any disagreement that is not explicitly resolved.
- After the P1 backfill, bhavcopy presence is the truth and the seed is only a forward-looking list.
