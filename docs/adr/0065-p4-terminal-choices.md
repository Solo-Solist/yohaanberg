# ADR 0065: P4 live choices (the screens of the terminal)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-12: `bt/terminal/`, `bt/common/numbers.py`, the mount in `bt/api/app.py`, Caddy's route `/`, settings of the API in `docker-compose.yml`.

## Decisions

1. **Pages made on the server, not Streamlit or React.** The build plan leaves the choice between the two. FastAPI and Caddy run already, a page is a template filled from the logs, and a form is an HTML form. There is no second service, no build step and nothing to keep in step between a screen and an API. Each page has an address, so the command line and links between pages work; Streamlit has neither that nor control of the keys. Every page and form is tested in Python against a real database. The script in the browser (260 lines, no library) adds the keys, new prices and charts; without it every page and form still works. React stays the plan for the full terminal (P8-03).
2. **Eleven pages and one line to reach them:** `[BOOK] FUNCTION [DAY or SYMBOL]`, for example `TKT`, `E2 EXEC 1JUN`, `SIG INFY`. `/`, a letter or Ctrl+K opens the line, the arrows choose a ticket, Enter starts typing its fill. TODAY is new: what there is to do now and what comes next. TKT holds the blotter; the other codes are those of the build plan.
3. **A form does what the job does.** It calls the same function as the command line, in one transaction, and the browser is sent on to a page afterwards, so that a reload repeats nothing. A page is read in a transaction in which the database refuses to write.
4. **Nothing is judged twice.** Levels, alarms and prices are those of the last minute of the watch (ADR 0064), reasons to wait come from `obstacles`, differences from the last comparison. A page says from when its numbers are, and when the watch is late.
5. **A second click adds nothing.** A form that adds a row carries what was on record when its page was made. When something was added since, it is refused and says so. Money and shares cannot be told from a wanted repetition in any other way.
6. **A fill that is rarely right is asked again:** outside the limits, more than is left, or not in whole lots. The button names the numbers it confirms, so changed numbers are asked again. What cannot be right (in the future, before the ticket was given out) is refused.
7. **The broker's word stands.** A trade that came from the broker cannot be taken back on a screen; the job can, for the file of a wrong account. Typed fills that the broker's trades replaced are counted, not listed.
8. **Numbers as Kite writes them** (12,34,567), also in messages and on the printed sheet. Gains and losses always have a sign; blue and orange mean only buy and sell, as in Kite. A ticket shows the start price of the minute, and the basket for Kite holds what is left of the open tickets at those prices.
9. **There is no login yet (P4-11).** Until then the port must be open on this machine or in the VPN only. The terminal answers to a number, to localhost and to `BT_TERMINAL_HOST`, so that no web site can point its own name at it, and takes a form only from its own pages. Pages load nothing from elsewhere.

10. **Since the daily run (P4-03)** TGT shows what each evening decided: weight now and wanted, that of the index, expected return, limits after the trades, and why a share waits. SIG shows what a score is made of. HLTH says whether the data, the checks and the targets of the evening are there. A paper book has the pages that make sense without a trader: POS, PNL, SIG, TGT and HLTH.

## Not met

- No login, so no roles and no record of who typed something.
- Used so far with made-up books only. The trader has not tried it.
- In Docker the API has neither the Kite CLI nor the directory with the heads of the logs. Buttons that ask Kite say so there, and HLTH shows both as missing, until the jobs that need the same things have a place to run (P4-13). Started on the machine that has the Kite CLI (`python -m bt.api`), everything works.
- New prices once a minute, a look for them every 30 seconds. No charts of prices (P8-03).
- TGT compares names. The first strategy with futures has to write a target for the index hedge under the name of its index (`NIFTY`).

## Evidence

- Acceptance ("ticket, manual fill, comparison, end to end"): `test_from_the_ticket_to_the_comparison_with_the_broker` goes through a session with nothing but the pages and forms: comparison, tickets, a fill, a part of one with a reason, the broker's trades in their place, the close.
- Acceptance of P4-10 (a price older than 30 seconds marks its ticket): `test_a_price_older_than_thirty_seconds_marks_its_ticket`.
- 78 tests with a real database in `tests/integration/test_terminal.py` and `test_terminal_pages.py`, 74 without one in `tests/unit/terminal/` and `tests/unit/test_numbers.py`.
- 214 deliberate errors in copies of the code: a test catches each one. 40 of them went unnoticed at first. They led to the second test file, took out three pieces of code that did nothing, and showed that TKT kept to today's finished tickets in the evening when those for tomorrow were out.
- In Chromium, on made-up days: every page and form, the keys from the first ticket to its fill, new prices, a small window, the first steps of a new book, and the same behind Caddy in the Docker image.
