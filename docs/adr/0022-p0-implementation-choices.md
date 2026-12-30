# ADR 0022: P0 implementation choices

- Status: Accepted (2026-12-08)
- Scope: choices made while building phase P0 that the spec left open or that deviate from its wording.

## Decisions

1. **mypy --strict covers all of `bt/` and `tools/`.** The build plan says "strict on `bt/core`", but the layout in Master Build Spec 1.2 has no `core` package. Strict everywhere is a superset.
2. **Coverage gate.** 85% on `bt/common`, `bt/eval`, `bt/costs` (the spec's "core, eval, costs"), checked as a separate `coverage report --include` step so that thin entry points do not dilute it.
3. **Config hash is semantic.** `config_hash` is the SHA-256 of the canonical JSON of validated values. Comments and formatting do not change it; any value does. Raw file hashes are kept alongside.
4. **Config is validated in strict mode with JSON semantics.** A quoted number, an unknown key or a duplicate key fails at load with `<file>: <field.path>: <reason>`.
5. **Run manifests carry no wall-clock time or random id.** Otherwise two identical runs could not produce identical manifests (P0-05 acceptance). Timing belongs in logs.
6. **Trading calendar seed.** Weekday closures 2010-2026 come from two independent open-source calendars (exchange_calendars XBOM, pandas_market_calendars NSE). They agree on every date except Muharram 2013, resolved from news reports. Muhurat and weekend sessions are a hand-maintained list with a source per row. Evidence class is HOLIDAY_MASTER / CIRCULAR; bhavcopy presence overrides it in P1-20 (spec 02 AT-14). BSE is assumed to share NSE's calendar until P1-08 checks it.
7. **Session semantics.** A session is any day with a bhavcopy (REGULAR, SPECIAL, MUHURAT); horizons count all of them. Expiry shifting and the daily runbook use REGULAR days only.
8. **No extrapolation.** Calendar queries outside coverage raise. Expiry weekday rules are dated and never applied outside their validity; where no rule exists (for example Bank Nifty before September 2025) the caller must load observed expiries from the contract master.
9. **Expiry rules are projections only.** Spec 10 s1.1 requires history from actual expiry dates in the bhavcopy. `ExpiryCalendar` takes observed expiries (P1-07) and lets them override rules.
10. **`httpx2` instead of `httpx`.** Starlette's test client now requires `httpx2` (same API, maintained under the pydantic organisation). Using one client everywhere avoids shipping two.
11. **Notifier is its own small HTTP service** fed by Alertmanager's webhook, because the spec wants dedupe, rate limiting and action text in one place. It defaults to dry run.
12. **Readiness is strict.** `/api/v1/health/deps` returns 503 when a dependency is down *or not configured*. The compose health check calls it, which also keeps `bt_dependency_up` fresh for Prometheus.
13. **Prefect worker runs the stock Prefect image** until the first flow exists (none so far: the jobs of P4 run without Prefect, ADR 0068).
14. **One Postgres superuser role in development.** The separate roles in spec 11 s8.3 (`app`, `llm`, `readonly`, `backup`) arrive with the ops host (P4-01). The `oms` role is dropped (R21).
15. **`sources.yaml`, `config/costs/`, `config/strategies/`** are created by the tickets that own their content (P1-02, P2-02, P2-08) rather than as empty placeholders with invented values.

## Open points carried forward

- `horizons.yaml: blend_manual_mode` spreads the weight freed by R21's "5d sleeve weight 0.1" pro-rata over 21d and 63d. This is an assumption; confirm before P3-05.
- Spec 07 D4 says a 15% tracking-error cap for the long-only variant while the limits table in 07 s6.1 says 6% target / 8% hard. `risk.yaml` follows the table (README R7 points to it).
- `risk.yaml: book_mode` is `neutral` (the spec default). Long-short versus long-only is an open user decision.
- Calendar coverage ends 2027-12-31. 2027 comes from NSE circular NSE/CMTR/78111 of 2026-12-22 (evidence CIRCULAR); extend when the 2028 list is out.
- Expiry rules marked UNVERIFIED in `config/calendars/expiry_rules.yaml` (pre-September-2025 Thursday rules, Nifty weekly start date) are replaced by observed data in P1-07.
- Session open and close times, including Muhurat timings, belong to MarketRules (P2-01).
