# ADR 0064: P4 live choices (prices during the day)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-10: `bt/live/minutes.py`, `observe` in `bt/jobs/alarms.py`, migration `0016`.

## Decisions

1. **One price a minute, no stream.** The build plan has a gateway that turns ticks into bars. The link to the broker is Zerodha's free program (ADR 0061), which answers questions and does not stream. The watch of P4-09 already asks for every name it needs each minute, so it now writes down what it saw in `live.minutes`: value of the book, today, drawdown, each position with its value, each price with the time of its last change, each measure with its level, and the alarms of that moment. The screens show these and judge nothing themselves.
2. **No bars.** One price a minute has no high, low or volume. Nothing built so far needs them: tickets are made from daily closes and placed at the price of the moment. Charts of a day (P8-03) and the average price of the trading window (P7-02) will, from another source.
3. **Not part of the record.** The rows are not chained and are deleted after 31 days. What has to last is in `live.nav_daily` and `live.alarms`. A month is long enough to judge a fill by the price of its minute.
4. **An old price** is one that last changed more than 30 seconds before it was asked for (`stale_quote_seconds`, spec 11 s4.5). The time is that of the order book, not of the last trade: a share that is quoted but not traded has a good price. The screens mark such a ticket (P4-12); more than 10% of the names is an alarm (K1, ADR 0063).

## Not met

- Prices are up to a minute old when the trader looks at them. The price to place an order at is the one in the Kite app.
- No prices before 09:16 and for a book without positions and open tickets.

## Evidence

- Acceptance ("stale > 30 s flags tickets as stale"): `test_a_price_older_than_thirty_seconds_marks_its_ticket` in `tests/integration/test_terminal.py` (P4-12).
- `tests/integration/test_alarms.py`: a day with a new name and one that is gone, the prices of the close, a month of rows. 25 deliberate errors, each caught.
