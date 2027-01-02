# ADR 0094: P4 choices (what the real files of NSE changed)

- Status: Accepted (2026-12-31)
- Scope: the first reading of real files, on a computer in India: every kind of file on 20 sessions between 2011-04-01 and 2026-12-30 (`python -m bt.jobs.check_files`). What it changed: `bt/data/parsers/{common,nse_daily,fo_bhavcopy}.py`, `bt/data/corpactions/{subject,ingest,store}.py`, `bt/data/adjust/`, `bt/data/evening.py`, `bt/data/store/publish.py`, `bt/data/quality/eq_checks.py`, `bt/signals/panels.py`, `bt/jobs/{evening,check_files,corporate_actions}.py`, `config/{sources,dq,adjustment,indices}.yaml`. It replaces parts of ADR 0025, 0026, 0066 and 0089, which point here.

No line of a real file is in this repository. The tests have made-up numbers in the real layouts.

## The files

| File | There since | Last changed (IST), files of 2020 to 2026 |
|---|---|---|
| Prices of shares (bhavcopy) | all 20 days | 16:38 to 17:14 since 2024, about 17:32 before |
| Daily bundle `PR{ddmmyy}.zip` with the levels of the indices, the corporate actions and the shares at their price band | all 20 days | 16:41 to 17:40 since 2024, 17:00 to 17:45 before |
| Market values in the same bundle | between 2023-09-08 and 2024-07-08 | the same |
| Price bands `sec_list` | between 2019-07-20 and 2020-05-22 | 17:30 to 19:45, once 22:00 |
| Surveillance `REG1_IND` | between 2024-07-09 and 2025-05-07 | 18:40 to 19:30 |
| Futures and options | all 20 days | 18:35 to 00:41 |
| Ban list for the next session | all 20 days | 19:00 to 23:50 |
| Indices with P/E, `ind_close_all` | between 2012-02-01 and 2012-11-27 | 23:20 |
| Deliveries `sec_bhavdata_full` | between 2019-07-20 and 2020-01-02 | 23:55 |

The time is what the server gives as the last change of the file. It is at the latest when the file came out, and no use for older ones: all bundles up to July 2019 carry one day of April 2023.

## What was assumed and is not so

1. **NSE does not adjust its previous close on an ex-date,** neither for a split nor for bonus shares, rights or a dividend. The highest and lowest prices of 52 weeks are not adjusted either. The check of factors (ADR 0026, points 6 to 10) and the search for unexplained changes (ADR 0066, part 4, point 10) both rested on it.
2. **NSE's website refuses programs** (`www.nseindia.com`, 403, from India too). That is a no, and nothing here goes around it. The corporate actions were to come from there. The archive of files answers.
3. **The levels of the indices and the deliveries come near midnight.** The evening waited for the first and used the second for the next morning, so it would have failed every day.
4. **Price bands and surveillance lists carry the date of the evening they come out,** not that of the session they are for. Only the ban list does.
5. **Layouts:** the market values end with three lines of totals; the band hits have changed twice, and for years their lines had one field less than the header; the ban list wrote its months in full; the corporate actions have two forms of dates.
6. **The volume of futures and options counts contracts** in the format since July 2024, not shares as its description says. A file is refused when its futures did not trade for about what that volume is worth, so a change of a unit is noticed (`bt/data/parsers/fo_bhavcopy.py`).

## Decisions

1. **Corporate actions come from the daily bundle.** It has them since 2011, some weeks ahead of the ex-date, but with nothing but the symbol, and with 25 characters for all of the text: `FVSPLT FRM RS 10 TO RE 1`, `AGM/DIV-FIN RS 3+SPL RS 1`.
   - Such a text is read word by word, and only when every word is known.
   - When it is 25 characters long and ends with a number that could go on, a person decides. Only a dividend is taken as it stands: the real one is never smaller.
   - A later text that says less changes nothing.
   - The share is the one with this symbol on the day of the file.
2. **A dividend without an amount moves nothing and waits for nobody.** In some years that is every tenth. Only when the share opened more than 10% too low does a person get it. The rest of them make earlier returns too low by the dividend.
3. **A factor is checked with the first price of the ex-date** (`exchange_check` in `config/adjustment.yaml`), now also for rights. The share has to open within 21% of its last close times the factor, which is the widest price band and a little more, and clearly nearer to that than to the close alone: then it is `verified`. Far from it: a person decides. In between the prices do not tell, and the factor is used as it is. An exchange that does adjust its previous close is still checked by that (BSE: unverified).
4. **An unexplained change of price is a first price outside of the widest band.** Q06 names it, and the share gets no new tickets until a person has said what it was. What stays inside the band is not found: a demerger that takes less than a fifth off the price is only known when it is in the file.
5. **A person can take the first price as the factor,** for several actions at once: `corporate_actions factor 17 21 48 open "demergers"`. The shares of a demerger open with an auction of their own, so it is the market's own answer.
6. **A rights issue at a premium gets its terms later.** The text names the premium on the face value, and that is in the files only since the market values are. The splits since then lead back to the face value of the time.
7. **The evening goes with what is there by 19:30,** and does not wait for the night: derivatives, ban list, P/E of the indices, deliveries. `evening --again` gets them in the next morning, or the next evening does before it takes its own session (ADR 0095). A value where there was none is no correction: it is in no log of revisions, and nobody is told.
8. **Nobody has the deliveries of a day on its evening,** so the factor made from them (F17) uses those of the day before, in the history as well. Else the test of the strategy would know more than the evening.
9. **The history can begin on 2011-04-01.** The bundle has the levels of the Nifty 50 and the Nifty 500 on every day; the file with the P/E begins a year later.
10. **Nothing is asked for before it existed** (`available_from` in `config/sources.yaml`): 7,600 requests less for a history from 2011, of 31,000.
11. **Prices without ISINs go by the symbols.** NSE added that column to the file of prices at some time. Nobody has looked yet whether the files of spring 2011 have it. Without it the history stopped on its first day, because not one share was known.
    - Shares and fund units are known by their symbol until the first file with ISINs. They get theirs by it, if they traded within the ten days before. Later on the symbol is no longer asked.
    - Which of them is a unit of a fund is only known from then on. For the prices before, it holds too.
    - Bonds and block deals are left out of such files. They have the symbol of a share, and nothing tells them apart.
    - A company that changed its name in those weeks begins again under the new one.
    - `check_files` says until when the ISIN was missing.
12. **An industry that begins late does not upset the risk of a book.** A day without a share is no return of 0. In the rehearsal of the history the first evening ended without targets. The risk model puts the shares of which no industry is known into one of their own (ADR 0051, decision 3), and in that made-up market this one began in September 2019. All its days before counted as returns of 0, which says that nothing can ever happen to it:
    - The possible loss of a day also goes through the fall of 2013. What was expected of this industry then was 0, so the loss of every book was "not a number".
    - When such an industry begins, its second day is far beyond what was expected of it, which was next to nothing. The risk model took that for a market gone wild: from that evening on it expected every book to move by 29,000% a year instead of 21%, still 10,000% seven months later, and it would have taken four years to wear off. The test of the strategy goes through such days too, and nobody would have seen it.
    - Now an industry counts by the days that it has. With fewer than 20 of them it moves like the middle one of the others (ADR 0051, decision 3; ADR 0056, decision 4).

    The tests of this showed three more faults, all around an industry that begins, or that begins or ceases to stand for itself. That happens without a new share: a sector joins its macro-sector while it has fewer than eight (ADR 0051, decision 3), and it then had the returns of the whole macro-sector.
    - On the day on which it stood for itself again, it had the past of its neighbour, and the two had never moved apart: a variance of 0. The model puts small variances right by factors out of simulations, which for 0 was 880, and keeps them for 21 sessions. When the two did move apart, every book was expected to move up to 33 times as much as it does, one of this industry up to 78 times. Now no variance counts for less than a ten-thousandth of the largest (ADR 0051, decision 5).
    - After these sessions a bet on the industry against its neighbour looked half as risky as it is, and after a year it was still 13% to 21% too low. Now an industry counts only by the days on which it stood for itself.
    - The shares of an industry in which nobody has a history looked nearly twice as risky by themselves, in a market of six industries. Now they are taken for what the others are on the whole.
    - Five such situations are held against the same market in which every industry always stood for itself (`test_an_industry_that_begins_upsets_nothing`). What is expected of a book without the industry is within 5% of that, of a book of it within 20%, and the most while it has some 20 returns of its own.
    - Where every industry always stood for itself, what is expected of a book is what it was, to a thousandth of a percent. How often the real history has such days nobody knows yet.

## What is left

- An evening with the real exchange has to confirm that the bundle is complete at 17:45.
- Since when NSE's prices have ISINs. `check_files` says it.
- Files of BSE have not been read. Nothing in the evening needs them.
- `check_cm_bhavcopy` and `check_fo_bhavcopy` compare more than `check_files` does. They have not run on real files.
- The portal shows a day as one row from 19:00 on, with what came at night. Whoever decides in the evening takes those columns from the day before (`bt/data/portal.py`).
- The backtest by events takes a session with one single price for a locked one, up or down by the previous close. On an ex-date that is the close from before the split, so it can be wrong about who could trade. There are very few such days.
- NSE has changed old files later, some after a month or two. What a file says today is not always what it said that evening.

## Evidence

The readers of this change were run over the stored files of the 20 days:

- Nothing is left unread: every line is a row, a total, or a bond.
- 12 splits, bonus shares and rights had their ex-date on one of the days. The shares opened between 6% below and 8% above the last close times the factor.
- 125 dividends did as well: the shares opened between 4% below and 5% above the last close less the dividend.
- Of 5,225 lines about actions of shares, 34 are left to a person: demergers, reductions of capital, schemes, and rights issues without a price.
- The levels of the indices in the bundle are those of the file with the P/E, on all 18 days that have both.
- Close, previous close and volume of the bhavcopy are those of the file with the deliveries, in every line of the 9 days that have both.
- The value of the futures over volume times price is one lot, on all 4 days in the new format.

Without real files, on made-up ones in the same layouts:

- `tests/unit/data/test_nse_daily.py`, `tests/unit/corpactions/`, `tests/unit/adjust/`, `tests/integration/test_evening.py`: the rules one by one.
- 130 deliberate errors in the code of this ADR and of ADR 0095, each caught by a test. 28 of them went unnoticed at first and led to more tests. Decisions 11 and 12 came later and were not part of it.
- Decisions 11 and 12 come from a rehearsal of the whole history, 3,900 sessions since 2011-04-01, with Docker and a made-up exchange, up to the first targets.
