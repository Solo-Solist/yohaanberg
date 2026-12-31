# ADR 0058: P4 live choices (paper ledger)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P4-04: migration `0011`, `bt/live/paper.py`, the steps `trade`, `decide`, `context` and `replay` of `bt/eval/event/engine.py`, `Ledger.from_state`.

## Decisions

1. **The paper book runs the code of the backtester, not a copy of it.** The loop of the event engine is cut into `trade` (steps 2 to 12) and `decide` (step 13). A backtest calls them for every session, a paper book once an evening.
2. **The book trades to its target from its own holdings**, whatever was approved or executed live. **Reading of the spec**: 11 s2.4 makes intents from the live positions. One skipped ticket would then leave the paper holdings wrong for good, and no backtest could match them.
3. **One evening step is one row** of an append-only, chained log: `live.paper_nav_daily` (close) and `live.paper_decisions` (target and orders). Nothing can be half written, and the book is read back from its last row. The other tables of spec 11 s4.3 (`paper_orders`, `paper_fills`, `paper_positions`) are views on the two.
4. **A decision counts only when it is on record before 09:00 IST of the first day its orders can fill.** The database checks this against its own clock, because a forward test with decisions made afterwards proves nothing. There is one decision per evening. Without one, the open orders stay.
5. **The settings of a book never change.** Other fill rules, costs or participation are another book with a new name, and its 63 sessions start again. The participation cap is that of the strategy's own backtest: spec 11 says 10% of volume, spec 08 and the engine's default say 5%.
6. **The daily shadow is no trial.** It replays the targets on record, so nothing is chosen. `signal_parity` runs the strategy itself and is on record as a trial. Each new end date is another trial, so it belongs to the gate review (P7-02).
7. **The rule of spec 08 s8.4** (at most 0.5% of NAV on 95% of the days, never more than 2%) is applied to the holdings and to the targets. A day on which only one of the two decided counts with the whole target.

## Limits

- Cash equities only, like the event engine.
- **Nothing is repaired afterwards.** A split that is known a day late, or a close that is corrected later, stays wrong in the paper book: the holdings until the next decision, the NAV for good. The shadow shows both. So the data checks of the day must pass before `close` (P4-03).
- No job runs it yet. P4-03 has to build the market data of the evening, run the strategy and call the steps.
- The other criteria of 08 s8.4 (no serious incident, return within the band of the backtest, costs within 0.7 to 1.5 of the forecast) belong to the gate review.
- The shortfall of live against paper (08 s8.5) needs the execution log (P4-07).

## Evidence

- `tests/integration/test_paper.py` (9 tests, in a database of its own): a book kept for 50 evenings, each time by a new process that knows the market up to that day, equals one backtest over the same sessions in NAV, cash, holdings, orders and fills, to the last digit (acceptance: distance 0, on synthetic data with a split, a dividend, a delisting, days without a bar and orders over several days). A close corrected later and a missed decision fail the rule.
- Splitting the engine's loop changed no result: 32 backtests give the same NAV, cash, fills, costs and counts as before. Order ids are now numbered within each day, so result hashes differ from older ones; no real run is on record yet.
- 58 deliberate errors in the code were each caught by a test.
- In a market of 2,500 names with 100 held: 12 ms to close a day, 31 kB a day, half a second for a shadow of 65 sessions.
