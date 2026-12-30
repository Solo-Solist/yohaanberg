# ADR 0066: P4 live choices (the daily run)

- Status: Accepted (2026-12-30), grows with each part of the ticket
- Scope: choices made while building P4-03. Part 1: the exchange files that were not read yet, `bt/data/parsers/nse_daily.py`, `read_member` in `bt/data/parsers/common.py`, seven sources in `config/sources.yaml`, `names` in `config/indices.yaml`.

## Part 1: seven more files

The signals, the risk model and the tickets need facts the bhavcopy does not have. The exchange hosts cannot be reached from the build environment, so no layout below was checked against a real file. What each one rests on:

| File | Read from it | Path from | Layout from |
|---|---|---|---|
| Bundle `PR{ddmmyy}.zip`, member `mcap*.csv` | Shares issued, face value, market cap | public packages | NSE's own description of the bundle, November 2025 (all columns) |
| Same bundle, member `bh*.csv` | Shares that touched their upper or lower limit | same | same; the codes of its last column are not explained there and not read |
| `ind_close_all_{ddmmyyyy}.csv` | Level, P/E, P/B and dividend yield of every index | public packages | public packages |
| `ind_nifty500list.csv`, `ind_niftytotalmarket_list.csv` | Members today and their industry | public packages | public packages |
| `sec_list_{ddmmyyyy}.csv` | Price band of each share | public packages | public packages |
| `REG1_IND{ddmmyy}.csv` | Stages of ASM (long and short term), GSM, ESM | public packages | NSE's own description of the older layout (codes: 100 = not under the measure); the names of the columns of the real file from a public package |
| `fo_secban_{ddmmyyyy}.csv` | Symbols in the F&O ban period | three public packages | public packages |

Sources: [description of the bundle](https://nsearchives.nseindia.com//web/mediaattachment/2025-11/EOD_CM_20251120105001.pdf), [description of REG1_IND](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/REG_INDDDMMYY_File%20Structure%201.pdf), names of the indices [2013](https://niftyindices.com/Press_Release/ind_prs11022013.pdf) and [2015](https://niftyindices.com/Press_Release/ind_prs22092015.pdf). Packages read on 2026-12-30: nselib, NseKit, nse, nse_archives, jugaad-data.

1. **A layout that is known is read by its exact header, one that is not by a pattern.** The market cap file, index closes, member lists and bands must have exactly the expected columns. For band hits and surveillance the parser looks for the one column that fits each pattern and refuses the file when none or two do. A wrong guess stops the file; it cannot fill a column with the numbers of another.
2. **The date of a file is its own where it has one.** Market cap and index closes carry it in every row, band hits in the name inside the bundle, the ban list in its title. The other three get the date they were asked for.
3. **Stage 0 is a stage.** In REG1_IND 100 means "not under the measure"; 0 is stage 0 of GSM and means that the share is on the list.
4. **A "No Band" is a fact, not a gap.** Shares with futures have no fixed band; the row says so with an empty value. A share that is missing in the file has no row.
5. **All shares, not the free float.** NSE publishes no free-float market cap in its daily files. Whatever uses size gets the total, which overstates companies with a large promoter holding.
6. **The security file (`NSE_CM_security_*.csv.gz`) is not read.** Its full list of columns is published nowhere. Ticks follow from the rule (`MarketRules.tick_size`) and exchange tokens stand in the bhavcopy.

## Evidence

- 42 tests on made-up files (`tests/unit/data/test_nse_daily.py`, `tests/unit/indices/test_membership.py`); 39 deliberate errors in copies of the parsers, a test catches each one.
