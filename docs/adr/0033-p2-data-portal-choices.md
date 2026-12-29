# ADR 0033: P2 research core implementation choices (point-in-time data portal)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P2-03 (`bt/data/portal.py`). Continues ADR 0032. Spec: 08 D3, s3.3, s5.2, pitfalls P1 and P2.

## Decisions

1. **A strategy gets a view bound to one decision time.** `DataPortal.at(decision_ts)` returns a `PortalView`; the view's `bars`, `universe`, `option_chain` and `snapshot_id` are the methods of the spec's `DataPortal` protocol. The spec passes a clock; a bound view cannot be asked at a second time by mistake, and the engine makes one view per decision.
2. **Rows known later are left out, not an error.** A backtest loads the whole history once, so rows from after the decision time are always present. The view filters by `knowledge_ts <= decision_ts`. `LookaheadError` is raised in three cases: a request for a date after the decision date (`bars(end=...)`), a row that has no knowledge time, and a row with a later knowledge time found in a result after the filter (checked on every read). The third is how the spec's P2 test ("inject a row with future knowledge_ts and expect the error") is met.
3. **Knowledge time of a daily row** is its `published_at`; where the source gave none, the trade date at the time in `config/portal.yaml` (`eod_known_at`, 19:00 IST for NSE and BSE). An exchange without a rule must carry `published_at` on every row, or the portal refuses the table. The backfill (P1-20) must leave `published_at` empty for files fetched from archives: the fetch time of an archive copy is not when the market learned the prices.
4. **19:00 IST is an ASSUMPTION** and is marked so in the config. The spec's decision time is 20:00 IST. It becomes a measured value once real files with their publication times are ingested.
5. **A decision before 19:00 does not see the day's bar.** `lookback` counts sessions ending at the decision date, so a morning decision gets one row fewer per security.
6. **Adjusted prices are adjusted as of the decision date with the corporate actions published by the decision time** (the P1 engine, ADR 0026 and 0029). The same past bar can therefore differ between two decision dates; `cpf` and `csf` can be requested as fields.
7. **One row per security and date**: the price series and the exchange order of `config/adjustment.yaml` (NSE before BSE; equity series only).
8. **Universe as announced.** A member counts from its effective date if the entry was announced by the decision time. An exit announced after the decision time has not happened yet for that decision, even if its effective date has passed. Dummy constituents are left out. An interval with no announcement time on record is taken as known from its effective date.
9. **Option chain**: the option rows of the latest session known at the decision time, looked for in the last six sessions.
10. **Vault**: `VaultWindow.before(registered_on, months)` is the last N calendar months at registration (spec 08 s5.2: 12, or 6 for options). A decision whose session is inside an unopened vault raises `VaultAccessError`, and so does a request for bars of which any session is inside it, or an option chain whose latest known session is. Who may open a vault, and the log of openings, belong to the trial registry (P2-08); until then `vault_open` is a constructor argument.
11. **Tables are Arrow tables**, not pandas frames as in the spec's sketch. pandas is not a dependency; the engines convert where they need to.
12. **`fundamentals` raises `DataNotAvailable`** until P1-13 exists. Nothing is returned empty.
13. **Snapshot id** of a portal built from a release: `release-<id>:<first 16 hex of the manifest hash>`.

## Evidence

| Item | Finding | Where |
|---|---|---|
| Pitfall P1 | On 50 random decision times (four times of day) over 8 securities and 369 sessions, the signal and every bar it read are byte-identical when all rows, corporate actions and index changes not known at the decision time are replaced by noise, and when they are removed. The sample is checked to contain late-published rows, a corporate action published after its ex-date and pending index changes | `tests/unit/portal/test_portal.py` |
| The test catches bugs | Three planted bugs each fail it: knowledge time taken from the trade date, universe by effective date only, adjustment with corporate actions published later | same file |
| Pitfall P2 | A future row forced past the filter raises `LookaheadError`; so do a request beyond the decision date and a row without a knowledge time | same file |
| Vault | Decisions inside the window and bars overlapping it raise `VaultAccessError`; an opened vault reads normally | same file |

## Not done

- No real release has been read through the portal: every table in the tests is synthetic (the build environment cannot reach the exchanges).
- Intraday bars, fundamentals, the F&O-eligible and liquidity-screen universes of spec 08 s3.3 are not built; only index membership is.
- Vault opening is not logged or restricted yet (P2-08).
- The views use Python loops for the one-row-per-security choice and for adjustment. Fast enough for tests; to be measured on a full history after the backfill.
