# ADR 0066: P4 live choices (the daily run)

- Status: Accepted (2026-12-30), grows with each part of the ticket
- Scope: choices made while building P4-03. Part 1: the exchange files that were not read yet, `bt/data/parsers/nse_daily.py`, `read_member` in `bt/data/parsers/common.py`, seven sources in `config/sources.yaml`, `names` in `config/indices.yaml`. Part 2: the list of securities, `bt/data/master/listings.py`, migration `0017`. Part 3: the evening itself, `bt/data/evening.py`, `bt/jobs/evening.py`, `bt/jobs/corporate_actions.py`, `bt/data/quality/evening_checks.py`.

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

## Evidence of part 1

- 42 tests on made-up files (`tests/unit/data/test_nse_daily.py`, `tests/unit/indices/test_membership.py`); 39 deliberate errors in copies of the parsers, a test catches each one.

## Part 2: the list of securities fills itself

Until now a test or a person had to put securities into the master. `register` reads the bhavcopy of a session before its rows are attached and records what changed.

1. **The ISIN is the identity, as the spec says.** A symbol or series that differs from the one on record for this ISIN is a change from this session on. Names can pass on within one day (A takes the name of B, B a new one).
2. **A new ISIN continues a share only when four things hold:** its first nine characters are those of the old one (same company, same kind, only the serial number is new), the old one is gone from the file, it was traded within the last 10 days, and it is a share. That is a split or a consolidation. Everything else is a new security, also shares that come back under a new ISIN after a longer break: they may have been issued under a scheme, and their old prices would then be those of something else. Nothing joins two securities by hand yet.
3. **Kind of security.** Shares are ISINs that start with `INE` and have `01` at places 8 and 9, funds start with `INF`. The rest goes by [NSE's list of series](https://www.nseindia.in/static/market-data/legend-of-series). Rights entitlements trade in BE like shares, so the series alone is not enough. Warrants, rights, partly paid shares and shares with other voting rights are the new class `OTHER` and stay out of the universe (spec 02 s7, case 16).
4. **A symbol belongs to the share.** The bonds of a company trade under its symbol in series of their own. They are known by ISIN alone, else a bond would take the name on a day without trades in the share.
5. **Sessions are taken in order.** A fact of today ends the one before it. An older file read later would end facts that are newer than itself, so it is refused.
6. **What is not known is not claimed.** The first session of a database says that a share traded that day, not that it was listed then (`first_trade_date` stays empty). `last_trade_date` is the last session with a trade so far.
7. **Sectors.** The column "Industry" of the member lists holds the second of four levels of [NSE's classification](https://niftyindices.com/resources/industry-classification), "Sector" with 22 groups (compared with a public copy of the list of June 2024). It is stored as `SECTOR`.

## Evidence of part 2

- 30 tests with a real database (`tests/integration/test_listings.py`); 42 deliberate errors, a test catches each one. A first session with 3,000 securities takes 5 seconds, each later one a twentieth of a second.

## Part 3: from the files of an evening to a data release

`python -m bt.jobs.evening` takes every session after the last one of the release (`bt/data/evening.py`): `fetch` gets its files into the RAW store, `take` brings the reference data up to the session, makes its rows, checks them and publishes.

1. **One session is one transaction.** Reference data, rows and the results of the checks become visible together. When a check blocks, only its results are kept. The database is committed first and the manifest of the release appears last, so a break in between leaves a number in `ops.release` that no reader ever sees.
2. **Each session gets a release, also without a new row.** The date of a release is the moment up to which its readers see the reference data. A corrected ban list would reach nobody without a new one.
3. **Two files are indispensable: the bhavcopy and the index levels.** Any other one may be missing after its deadline (`config/dq.yaml`), unreadable or refused by a check. What it is about stays as it was, and a P2 message names it. The lists for the next session have no deadline here: when tomorrow's price bands or stages are not there, today's stay, and the morning has a second look.
4. **A bad file of derivatives or a list of members with a wrong count keeps only itself out.** Prices of shares are good without them.
5. **A person can let one session through although a check fails**, with `--accept Q16 --because "..."`. No limit changes: it holds for the first session of that run, and the reason stays with the result of the check.
6. **Four checks more than the spec's 21**, each for a file that no rule covered: Q22 most previous closes are not the last closes (the file of another day, or a session is missing), Q23 an index without a level, Q24 market value that is not price times shares, Q25 lines nobody could read. Q22 and Q23 block.
7. **A row that is no longer in a corrected file leaves the release.** It is in the log of revisions as "no longer in the file".
8. **Lists without a date are read for the latest session only.** After a break of some days the members of the days between are unknown, not guessed. The first list of a database says who is in, not since when.
9. **Corporate actions.** Announcements about shares that nobody knows are named in the message when they concern the session or the next one, and not stored. A split may be announced with the ISIN that it brings: it is attached by its symbol when the first nine characters agree. What NSE withdraws stays on record and is named.
10. **A person decides where NSE's text gives no factor**: demergers, schemes, rights without a price. `python -m bt.jobs.corporate_actions` lists them, with NSE's own ratio once the share has traded after the ex-date; `factor NUMBER FACTOR REASON` or `ignore NUMBER REASON` settles one and makes a release.
11. **Only one run at a time**, also of the two jobs together (a lock in the database).
12. **Sixty files at most.** Each session adds one small file to its year. The 61st session writes the year again as one file (0.3 s), so neither the lake nor the list of files in every release grows without end.
13. **Not part of the evening**: BSE prices, and tables of adjusted prices (the portal adjusts on reading).

What it does not do well: a share that is renamed tomorrow has its old symbol on tomorrow's tickets. A Muhurat session trades in the evening, so its bhavcopy may come after the deadline; the P1 message then says to run it again.

## Evidence of part 3

- 46 tests of whole evenings: a made-up exchange, session after session, into a database and a lake of their own (`tests/integration/test_evening.py`), 29 of single parts. 158 deliberate errors, a test catches each one.
- A made-up market of full size (2,900 shares and bonds, 41,000 contracts): 34 s for the first session, about 6 s for each later one, without the pauses between downloads. Five years of history are one night.
- No real file was read. Before the first real evening: `check_cm_bhavcopy` and `check_fo_bhavcopy` from an Indian address, then `python -m bt.jobs.evening --from DATE`.
