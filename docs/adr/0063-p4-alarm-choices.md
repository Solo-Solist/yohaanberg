# ADR 0063: P4 live choices (alarms)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-09: `bt/live/alarms.py`, `bt/live/nav.py`, `bt/jobs/alarms.py`, `way_out` in `bt/live/tickets.py`, quotes in `bt/live/broker.py`, migration `0015`, `kill_ladder` in `config/risk.yaml`.

## Decisions

1. **What each level measures and asks for** (spec 07 s8, README R6 and R21). Every message is P1 and says what to do by hand, step by step. Only the warning of a bad day is a P2 (ADR 0069).

| Level | Measure | Threshold | What the message asks for | New tickets |
|---|---|---|---|---|
| K0 | An open ticket at the price of the moment | Moved more than 3% (futures 2%), outside the price band, no trade for 15 minutes | Do not place it, cancel the order | go on |
| K0 | Loss today | 1% of NAV | Nothing, it is a warning | go on |
| K1 | Loss today | 2.5 times a day of 8% a year: 1.26% of NAV | No position may get larger | stop |
| K1 | Urgent tickets | Less than 30% filled at 15:15, by value | Trade them until 15:28 or give a reason | go on |
| K1 | Prices | More than 10% of the names without a new one for 30 seconds, or no answer, or the clock of this machine more than 30 seconds slow | Watch the book yourself | go on |
| K2 | Loss today | 1.5% of NAV, or 2.5 times the volatility expected for the day if that is less | No position may get larger | stop |
| K2 | India VIX; Nifty 50 and Sensex | Up 40%; 10% either way, since yesterday's close | No position may get larger | stop |
| K3 | Below the highest close | 10% | Cut every position by half, with the trades | stop |
| K4 | Below the highest close; or loss today while the VaR model is red | 15%; or 3% | Close every position, with the trades | stop |
| K5 | The trader (`alarms stop`) | - | Cancel everything; how to do it when Kite is down | stop, all of them |

2. **A stop is a row in a log and holds until the trader writes why it goes on** (`alarms resume`). It is one more reason in `obstacles`. K1 to K4 let tickets through that all make positions smaller, K5 lets nothing through. After the drawdown of K4 the book does not go on, only a new one with a new highest close: the sizing would keep the old one at its smallest, and no further drawdown would be an alarm.
3. **The value of the book is worked out anew each time**: money paid in, less what all trades and their charges have cost, plus what is held at its price. A correction of an old trade needs nothing else. Today is measured from the exchange's closes of yesterday, so a missing evening does not turn into a loss.
4. **Trades of today come from the account, not from the book**, so the trader can write everything down in the evening. The list of trades to make starts from the same positions; `alarms list` asks the account again and shows what is left.
5. **New shares are recognised by the price.** The exchange lowers yesterday's close for a bonus or a split. While that close is more than 5% from our own value of the evening before, the shares held count for as many as the two prices say, until the trader enters them. A dividend lowers the price and so looks like a loss of that day; entering it (`alarms money --income`) puts the value and the drawdown right.
6. **K1 and K2 look at the same loss.** The spec gives K1 a sleeve and K2 the whole book, but one book here is one account (ADR 0060). K1 comes first and K2 follows. A long-only book is held against the Nifty 50 for K1.
7. **30 seconds instead of 5 for an old price.** 5 seconds (spec 07) are for a stream; the prices here are asked for once a minute. 30 seconds is the number of spec 11 s4.5.
8. **K4 closes everything.** The spec's "hedged minimum" would need new index shorts, by hand, on the worst day.
9. **The next trade of a list is the largest on the side with more left**, 0.5% past the last price, so that a book of longs and shorts stays balanced on the way. Nothing is held back but what has no price. The lot of a future is that of its last ticket; without one the whole position is one lot.
10. **One message for everything that stops the book**, with what the gravest asks for. The same thing is told once: a drawdown until there is a new highest close, missing prices every half hour, anything else once a day. A higher level is always told. A message that does not go out is sent again a minute later; the stop holds from the first moment.
11. **The tickets that a stop ends get the level as their reason** (`K2: ...`). They are not decisions of the trader, so the score of the overrides (P7-02) must leave them out.

## Not met

- There is no VaR during the day. The volatility and VaR expected of a day are those of the plan for it (`live.plans`, ADR 0066 part 4); without a plan K2 has only its first limit, and K4 only the drawdown.
- K2 to K4 are measured in rupees also for a long-only book, so a fall of the market sets them off (ADR 0066, findings of part 4). To be decided before such a book starts at the broker.
- Position mismatch for more than 60 seconds (K1) is compared three times a day (ADR 0062). The reject rate (K0) does not apply to orders by hand.
- A watch or a database that breaks off is told by the schedule (ADR 0068), a schedule that hangs by the monitoring, and a machine that is off only by a service outside (ADR 0069).
- The hour of Muhurat trading is not watched, and neither is the paper book.
- Charges are those of the cost model, not of the contract notes.
- Not run against a real account. UNVERIFIED: the names `NSE:INDIA VIX`, `NSE:NIFTY 50` and `BSE:SENSEX` in Kite's quotes; that the close in a quote is the lowered one from the morning of an ex-date; that a day without trades is an empty list (anything else is an error, and K1 says so).

## Sources (looked up 2026-12-30)

- [Commands of the Kite CLI](https://github.com/zerodha/kite-cli/blob/main/docs/CLI_REFERENCE.md): `market quote`, 500 instruments. [Errors](https://github.com/zerodha/kite-cli/blob/main/docs/guide/scripting.md) are JSON on standard output, so `ask_kite` now passes on both outputs.
- [Fields of a quote](https://kite.trade/docs/connect/v3/market-quotes); [when its time changes](https://www.kite.trade/forum/discussion/comment/53289/).
- [Prices before and after a corporate action](https://forum.kite.trade/t/getting-the-right-closing-prices-adjusted-for-corporate-actions/15121/5).
- When Kite is down: [Kite Backup](https://support.zerodha.com/category/trading-and-markets/general-kite/others-kite/articles/kite-backup), [Kill switch](https://support.zerodha.com/category/console/profile/killswitch/articles/what-is-the-kill-switch) (needs an account without open orders and positions), [dealers](https://support.zerodha.com/category/trading-and-markets/trading-faqs/general/articles/can-i-buy-and-sell-shares-by-calling-up-zerodha) (Monday to Friday, with the support code). The numbers are in the message of K5: check them twice a year.

## Evidence

- `tests/integration/test_alarms.py` (45 tests with those of P4-10, with a made-up account and prices). Acceptance ("each threshold fires a Telegram P1 with the action list"): eleven cases compare the whole message, word for word. One story goes from K3 to K4 and to an empty book, with trades made from the lists.
- The value, today's profit and the drawdown were compared with plain bookkeeping over a quarter of random trades, deposits, bonus issues and missing evenings, for 63 random quarters.
- `tests/unit/live/test_alarms.py` (58 tests): every level just below and at its threshold, the lists of trades, the messages.
- 146 deliberate errors in the code, each caught by a test.
