# ADR 0059: P4 live choices (trade tickets)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-06: `bt/portfolio/route.py`, `bt/live/tickets.py`, `bt/live/ticket_export.py`, migration `0012`, section `tickets` of `config/risk.yaml`.

## Decisions

**Which trades**

1. **The plan is made again for a few names.** R21 allows about 20 tickets a day, a full plan has 25 to 95 trades. `plan_few` freezes every name except those whose trades come first, and solves again until 20 trades are enough. Simply taking the first 20 leaves the book over about four soft levels on an ordinary day:

| Way to 20 trades, one ordinary day | Share of the full plan's gain | Measures over their soft level at the end |
|---|---|---|
| First 20 of the full plan | 0.75 | 3.8 to 4.1 |
| First 20, with a price on breaches | 0.50 to 0.61 | 0.5 to 1.5 |
| Raise the price of trading until 20 are left | 0.31 | 0 |
| **Plan again for the names of the first 20** | 0.63 to 0.65 | 0 to 0.4 |

  Over 15 sessions the way chosen kept about 88% of the net gain of trading everything, the first 20 about 86% and 3 to 4 repair tickets a day.
2. **No ticket takes the book over a hard limit, or further over one.** That is judged with the full risk report after every single ticket, so the trader can stop anywhere. A trade that needs room waits for the one that makes it, or is left out. After a skipped ticket the later ones are no longer checked: the sheet says to get a new one.
3. **Order**: first what brings a measure back that is over its soft level, the biggest help first ("risk"). Then always the trade after which the book is closest to the plan ("normal"), measured in volatility. Trades at the end that only make sense together with one that has to wait are left out.
4. **A plan that may not be traded as a whole** (`may_trade`, ADR 0056) still gives those of its tickets that keep the limits.

**The ticket**

5. **Price**: lowest and highest are 3% (shares) or 2% (futures) around the last price, inside the exchange's band (spec 07 s7.2). It starts at the last price, or 0.5% past it for a risk ticket. There is no bid and ask until P4-10.
6. **Size of an order**: at most 5 crore rupees and 2% of NAV at the highest price, 1 lakh shares, and the freeze quantity. A larger ticket is split into equal parts of whole lots.
7. **One function, `check`,** says why a ticket must not be traded: when the sheet is made, and again with later prices. The spec's 15 minutes are read as the age of the price, from the open on. Before the open the last close is all there is.
8. **In the F&O ban, ASM or GSM a position can only get smaller**, whatever the stage. The spec has a stage as threshold; there is no data to choose one.

**Record and export**

9. **One row per sheet** in the chained log `live.ticket_sheets`, tickets in the view `live.tickets`. The next sheet of a session replaces the one before, an empty one takes all tickets back. The database refuses a sheet after 15:30 IST.
10. **No sheet while a log is broken** (spec 11 s4.2). `issue` checks every log in full, 92 microseconds a row, until there is a log of stops (P4-09).
11. **The Kite basket is JSON. Deviation from R21**, which says CSV: Kite web imports nothing else. Lowest and highest price have no field there, they are on paper only.
12. **Times on the sheet**: risk tickets from 09:20 (spec 11 s4.1), the others from 14:30 to 15:20 and then at the market's price (spec 07 s7.3 ends at 15:28; a person needs a few minutes). Limit orders always.

## Finding

- **20 tickets once a week carry only about half of a plan.** R21 has a weekly rebalance for E1 and E2 and about 20 tickets a day. With signals that lose half of their strength in 10 sessions, 20 tickets a week kept 63% (49% to 74%) of what 20 a day keep, and 55% of the full plan. Either rebalance every day or trade the rest of the plan on the following days. Sheets of the kind `risk` are for the days without a rebalance (P4-03), and a book that is being built gets a full one every day.

## Not met

- **UNVERIFIED: the Kite file.** Zerodha documents no format, so it follows the one example there is. One basket exported from Kite web would settle it.
- `bt.jobs.signals` makes the sheet and fills `Instrument` for shares (P4-03). Freeze quantities, lots and the F&O ban come with the first strategy that holds futures.
- Nothing repeats `check` while the market is open (P4-10). Until then the trader compares the market with lowest and highest.
- The expected cost has no fixed charges per order or per sale (depository charge, capped brokerage).
- Kill levels, the daily loss limit and duplicates (spec 11 s4.4) come with P4-07 and P4-09.
- `plan_few` takes 0.2 to 3 seconds, up to 27 for a book of 400 names far over its limits.

## Checked

- VERIFIED (Zerodha's Python package, `kiteconnect` 5.2.2): the last byte of an instrument number is the exchange, 1 for NSE, 2 for NFO, 4 for BSE. Both numbers of the example below fit token x 256 + exchange.
- SECONDARY (Zerodha's support pages and forum, 2026-12-29): the [only example of a basket file](https://forum.kite.trade/t/create-json-payload-for-basket/13680); 20 orders in a basket; [10 crore rupees per equity order](https://support.zerodha.com/category/trading-and-markets/charts-and-orders/order/articles/max-value-per-order-10-cr); 1 lakh shares per equity order unless the depth is there; futures orders more than 3% from the reference price are refused; no purchases from GSM stage 2.

## Evidence

- `tests/unit/portfolio/test_route.py` (23 tests), `tests/unit/live/test_tickets.py` (52), `tests/unit/live/test_ticket_export.py` (5), `tests/integration/test_tickets.py` (5, in a database of its own). Acceptance ("ticket never violates a risk limit; quantities are lot multiples"): the book is worked out again from symbols and quantities alone and measured after every ticket, on days with an empty book, an ordinary one, one over a limit and one over many. The same held on 25 more random days with 60 to 400 names.
- 108 deliberate errors in the code: 107 were each caught by a test, the last one (names frozen today are frozen twice) changes nothing.
