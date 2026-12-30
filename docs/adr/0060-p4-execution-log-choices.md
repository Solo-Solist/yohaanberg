# ADR 0060: P4 live choices (execution log)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-07: `bt/live/executions.py`, `bt/jobs/trades.py`, migration `0013`, one rule in `issue` (`bt/live/tickets.py`).

## Decisions

1. **The status of a ticket is worked out, not entered.** It is done when at least its quantity was traded. Otherwise the trader gives a reason for the rest: the ticket is then partial, or skipped when nothing was traded. Without a reason it stays open. A new sheet of the same session closes what is left of the one before it ("new sheet").
2. **Two chained logs**, `live.fills` and `live.overrides`. Nothing is changed later: a wrong row is taken back by another one with a note, and the last reason counts. The reasons are the override log of R21; scoring them needs returns (P7-02).
3. **The broker's trades correct what was typed.** They are the trades of the day from Zerodha's program (ADR 0061) or the tradebook of its Console. A trade belongs to the last ticket for its name and side that was given out before it that day, and replaces what was typed for that ticket. When there are fewer shares than were typed, nothing is recorded for that ticket: either more trades are coming or the entry was wrong, and only the trader knows. Without the program, typed entries close the day: Zerodha does not say when a trade appears in the tradebook.
4. **Trades without a ticket** are named and stay out of the book until the trader takes them in with a reason (spec 11 s4.6: adopt or investigate).
5. **The first balance and corporate actions are entered by hand** (`adjust`), new shares at a price of 0.
6. **No new sheet while a ticket of an earlier session is open.** Its book would be a guess.
7. **One book is one broker account.** The file does not say for which strategy a trade was made.
8. **A P2 message at the end of the day** names the tickets without a result, otherwise a P3 message says how many were done and names the rest, also those traded outside their price limits.

## Not met

- **UNVERIFIED: the tradebook.** The columns are those a third party lists. Dates must be ISO, every row must be understood, or nothing is read. How a share outside series EQ is written is not known; such a trade would be named as one without a ticket.
- A command line only, until there is a form (P4-12). Nothing starts `day` at 16:20 (P4-13).
- `live.positions` has quantities, no cost price, profit or charges. Charges are checked against contract notes later (07 s9, T23).

## Checked

- SECONDARY ([Vestai](https://www.vestai.io/learn/zerodha-trading-journal), 2026-12-29): the columns of the file: symbol, isin, trade_date, exchange, segment, series, trade_type, auction, quantity, price, trade_id, order_id, order_execution_time. At most 365 days and one segment in a file.
- Zerodha's [support page](https://support.zerodha.com/category/console/reports/articles/where-can-i-see-all-the-trades-i-ve-taken-for-a-particular-period) says where the file is (Console, Reports, Tradebook), not what is in it.

## Evidence

- `tests/unit/live/test_executions.py` (12 tests), `tests/integration/test_executions.py` (12, in a database whose clock the tests set). Acceptance ("every ticket closed by EOD with a status"): the tickets of a synthetic day are traded in full, in part or not at all, in one or two trades per order. The evening check names every open ticket until the tradebook is read and the rest has a reason. Then all have the right status, quantity and average price, and the positions are the sum of the trades.
- 78 deliberate errors in the code, each caught by a test.
