# ADR 0066: P4 live choices (the daily run)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-03. Part 1: the exchange files that were not read yet, `bt/data/parsers/nse_daily.py`, `read_member` in `bt/data/parsers/common.py`, seven sources in `config/sources.yaml`, `names` in `config/indices.yaml`. Part 2: the list of securities, `bt/data/master/listings.py`, migration `0017`. Part 3: the evening itself, `bt/data/evening.py`, `bt/jobs/evening.py`, `bt/jobs/corporate_actions.py`, `bt/data/quality/evening_checks.py`. Part 4: from the data to targets and tickets, `bt/signals/{panels,core}.py`, `bt/data/released.py`, `bt/strategies/e2.py`, `config/strategies/E2.yaml`, `config/{sectors,risk_free}.yaml`, `bt/live/plans.py`, `bt/jobs/signals.py`, migration `0018`.
- Changed by ADR 0094, after the first real files: how far back each file goes and when it comes, the layouts of part 1, point 1 of part 2 for files without ISINs, points 3 and 9 of part 3, points 10 and 12 of part 4.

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
6. **Four checks more than the spec's 21**, each for a file that no rule covered: Q22 most previous closes are not the last closes (the file of another day, or a session is missing), Q23 an index without a level, Q24 market value that is not price times shares, Q25 lines nobody could read. Q22 blocks, and Q23 where the Nifty 50 or the Nifty 500 is missing (`needed` in `config/indices.yaml`). Any other index is only named.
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

## Findings of part 4 for the user

1. **The first targets need 1,150 sessions of files, a little over four and a half years** (measured on made-up markets): 240 sessions until a share is in the universe, 24 month ends with finished labels until there are weights, 12 more of the score itself until it has an expected return, and a label takes up to a quarter to finish. With ten years the weights rest on more than one kind of market, so that many are read. The evening job can fetch them in a night or two.
2. **The signal is momentum and low risk, nothing else.** Quality, value and earnings need accounts, and there is no source for them yet (P1-13). With two families the cap of 35% a family cannot hold: each gets about half.
3. **K2 to K4 count losses in rupees, so they ring when the market falls.** For a book of shares only, a day on which the index loses 1.5% stops all purchases, and an index 10% below its high asks for half of the book to be sold. K1 is measured against the index, these three are not (spec 07 s8 was written for a neutral book). Nothing is changed. It has to be decided before the book at the broker starts: keep them as a brake on the market, or measure them against the index too.
4. **Five numbers of `config/strategies/E2.yaml` are assumptions.** They are good enough for paper and need a registered trial on real data before any money follows them:

| Number | Value | Why |
|---|---|---|
| `gamma_trade` | 0.15 | With the spec's 6 no trade is ever worth its cost (ADR 0053); 0.05 to 0.25 is what the arithmetic there suggests |
| `market_premium` | 5% a year | Without it cash looks as good as shares, and the book rests on the edge of its limit for beta. [Damodaran's estimate for India](https://pages.stern.nyu.edu/%7eadamodar/New_Home_Page/datafile/ctryprem.html) is 7.1% (January 2026) |
| `information_ratio` | 0.4 | The low end of spec 04 D11 |
| `history_sessions` | 2,520 | Twice what is needed at least |
| `paper_capital_inr` | 1 crore | The spec names no amount |

## Part 4: from the data to targets and tickets

`python -m bt.jobs.signals` runs after the evening job. It reads the last release together with the reference data of its moment, works out scores and expected returns, takes the paper book through the session that ended, and plans the next one. The plan of each book, or the reason why there is none, goes into the chained log `live.plans`. A paper book follows its plan by itself; the book at the broker gets a sheet of tickets.

**The strategy**

1. **E2 first: shares only, against the Nifty 500.** E1 also needs futures, lots, margins and a hedge twice a day, and nothing feeds those yet.
2. **On paper only.** The build plan puts the validation on real data (P3-13) before this ticket. It cannot be done yet, so `broker_book` in `E2.yaml` is empty. With a name there, `book_mode` in `config/risk.yaml` has to be `long_only`, else the run refuses: the alarms would use the levels of the other strategy.
3. **`prepare` and `decide` read nothing but their arguments**, so a backtest and the evening decide the same on the same data. What the books of an evening have in common is worked out once.
4. **Three kinds of day.** The first session of a week gets the tickets of a full plan (at most 20), the others only what brings a measure back that is over its soft level. A book that is further from the index in beta than the hard limit, as one in cash is, gets a full plan every day until it is not, without a limit on turnover.
5. **While a book is built, its plan has to keep the hard limits, not each step.** In cash it is over most of them, because they compare it with the index. Only what is not paid for yet has to wait.
6. **"Taking risk off" goes towards the benchmark.** Deviation from ADR 0053 point 8 and spec 07 s3.2 step 4, where no position may grow. A long-only book in cash is as far from its index as it can be, and by the old rule it would have stayed there.
7. **What is no longer in the universe is only sold.** Four things make a share wait: no trade today, too few trades to know its costs, a corporate action in the next session, a change of its price that nobody has explained.
8. **The smallest trade also holds where a limit asks for less.** One share is not worth a ticket.

**What the exchange does not say, and what is taken instead**

| Missing | Taken | Effect |
|---|---|---|
| Members of the index before the first list | Shares with futures, from each day's file | Older scores come from the large shares only |
| Free float | All shares | Companies with a large promoter weigh too much in the benchmark |
| Sectors and share counts before the first file | Those of the first file, corrected for splits | Small |
| Dividends of the index | None: it is the price index | The book looks better against it by the dividends of the index |
| Who belongs to one business group; macro series | Nothing | Those limits are not measured; the report names the scenarios that could not be run |
| Crowding of a factor | Nothing | The guard of spec 04 is off |

A hand-kept table holds the yields of 91-day Treasury bills back to 2016 (`config/risk_free.yaml`, from the RBI's handbook).

**When something is wrong**

9. **Without the checked data of the session there are no targets.** The old ones stay on record as those of their day, no ticket goes out, and a P1 says what to do. A history that is still too short is a P3, not an alarm.
10. **A changed price that nobody has explained takes a share out for a year.** The exchange changes the previous close when something happened to a share. Where no corporate action explains more than 5%, its returns are wrong. If the paper book holds such a share it stops until a person says what it was: `python -m bt.jobs.corporate_actions add`.
11. **Each book is a transaction of its own.** A problem of one is none of the other. A book that an alarm has stopped gets tickets that make positions smaller, or none.
12. **The same command runs again in the morning**, after `bt.jobs.evening --again` has read the lists of the day. The paper book keeps its first decision. The book at the broker is planned anew; it gets another sheet only if the tickets differ, with a P2. If the second run fails, the first tickets stay in force.
13. **The forecast for the alarms** (K2, K4) is that of the book as it is or as it will be, whichever is larger: with the target book alone, a book in shares that is to be sold would have no level at all.

**The paper book**

14. **It trades at the average price of the day**: that of the delivery file, or what was paid over the shares traded where that file is missing. What the volume does not allow goes on until the next decision.
15. **Its name carries the version** (`E2-paper-1`). A new version starts a new record.
16. **It does not go back.** A corporate action that is listed only after its day was closed is not made up for, and a share that stops trading stays at its last price. The alarms do not watch it.

## Not met in part 4

- No real file was read, so nothing says yet whether the signal is worth anything.
- The value of the paper book is not shown against the index: no index level is in the database.
- A Muhurat session would get targets like any other.
- A held share that is renamed overnight has its old symbol on the sheet; the comparison with the broker finds it.
- All shares pay the trading costs of the bucket `OTHER`, the most cautious one.

## Evidence of part 4

- Acceptance ("DQ fail blocks run; stale targets flagged"): `test_without_the_data_of_the_day`, and `test_when_there_are_no_targets` for the page TGT.
- `test_a_week_of_evenings` goes from the releases of a week to the pages of both books, with the trades of the trader in between: the books are built, one evening nobody starts the job, a new week begins.
- 114 more tests: the data and scores (`test_panels.py` 26, `test_core.py` 9), the strategy (`test_e2.py` 24), the job without a database (`test_signal_run.py` 19) and with one (`test_signals.py` 24), the plans (`test_plans.py` 6), the pages of a paper book (`test_terminal_paper.py` 6).
- 306 deliberate errors, each in a copy of the program, and a test catches every one. More than 60 slipped through at first; the tests for them came after.
- One evening with 750 shares and ten years of sessions, on a made-up market: 3.5 minutes and 2.5 GB for `prepare`, 1 to 2 seconds for the decision of a book. With 500 shares and five years: 45 seconds and 1.4 GB.
