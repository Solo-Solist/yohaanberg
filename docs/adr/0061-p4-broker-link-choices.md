# ADR 0061: P4 live choices (read-only link to the broker)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-05: `bt/live/broker.py`, `import` and `adopt` in `bt/jobs/trades.py`, a rule in `tools/grep_gate.py`.

## Decisions

1. **The link is Zerodha's own Kite CLI. Deviation from the build plan**, which names Kite Connect or Kite MCP. The program came out in November 2026, is free and open source (MIT), and prints the `data` part of the Kite Connect API as JSON. It needs no API subscription and no API key.
2. **No credential reaches this code.** The trader logs in with `kite auth login` on the machine where the jobs run. The login ends every morning at about 06:00.
3. **Three commands, all reading**: `portfolio holdings`, `portfolio positions`, `orders trades`. The program can also place orders, so the commands are constants, nothing outside `broker.py` starts it, and the gate refuses every word that would make it change something (`--confirm`, `orders place`, `gtt place` and the like). R21 stays as it is.
4. **What is held** is the sum of the parts of a holding (free, sold today, not yet delivered, pledged, bought on margin) and the net positions. Shares sold today are counted in the holdings and taken off again by the positions, so it does not matter how the program nets a sale against a purchase of the same day.
5. **Trades of today come from the program, those of earlier days from the tradebook** of Zerodha's Console. Both give a trade the same name (exchange, date, number), so one that is read twice is recorded once.
6. **An answer that is not as documented is an error**, never an empty account.

## Not met

- Not run against a real account. The fields are those of the documentation, the answers in the tests are made up.
- A share that Kite lists under its BSE symbol is not recognised when the two symbols differ. The answer has the ISIN, so this can be settled once the security master is filled.
- Quotes (P4-10). The program has them (`market quote`, 500 instruments per call); limits are 10 requests a second, 400 a minute and 5,000 a day.

## Checked

- VERIFIED (Zerodha, 2026-12-30): [announcement](https://zerodha.com/z-connect/business-updates/introducing-kite-cli), [commands](https://github.com/zerodha/kite-cli/blob/main/docs/CLI_REFERENCE.md), [output for scripts](https://github.com/zerodha/kite-cli/blob/main/docs/guide/scripting.md), fields of [holdings and positions](https://kite.trade/docs/connect/v3/portfolio) and [trades](https://kite.trade/docs/connect/v3/orders).
- VERIFIED: the parts of a holding add up. Zerodha's [guide for scripts and agents](https://github.com/zerodha/kite-cli/blob/main/docs/guide/agents.md) adds `quantity`, `t1_quantity`, `collateral_quantity` and `mtf.quantity`. In an [example from the forum](https://forum.kite.trade/t/why-quantity-t1-quantity-realised-quantity-for-this-holding/14512) `opening_quantity` 30 is `quantity` 15 plus `t1_quantity` 15.
- SECONDARY ([forum](https://forum.kite.trade/t/holdings-quantity-vs-used-quantity-after-an-intraday-partial-sale-of-a-settled-cnc-holding/15351)): 40 of 100 shares sold gives `quantity` 60, `used_quantity` 40 and a net position of -40.
- UNVERIFIED: in the tradebook of the Console a future has the exchange `NSE` and the segment `FO`; the program calls that `NFO`. If this is wrong, a trade read from both is recorded twice, and the comparison (ADR 0062) finds it.

## Evidence

- `tests/unit/live/test_broker.py` (14 tests), `tests/unit/test_grep_gate.py`, `tests/integration/test_executions.py`. Acceptance ("no place, modify or cancel order calls in the code") is the gate in CI.
- 27 deliberate errors in the code, each caught by a test.
