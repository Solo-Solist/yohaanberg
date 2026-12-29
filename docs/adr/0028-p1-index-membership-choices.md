# ADR 0028: P1 data spine implementation choices (index membership history)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-12 (index membership history). Continues ADR 0027. Spec: 02 s6.6, rules Q16 and Q17, AT-07.

## Decisions

1. **Membership is rebuilt by walking back from a known list** (`rebuild` in `bt/data/master/index_membership.py`): for each change, latest first, the included securities are removed and the excluded ones put back. Changes after the seed date are applied forward, so one function serves the backfill and the daily update.
2. **A change that does not fit is an error, never skipped** (including a security that is already in, excluding one that is not). A silent skip would shift every earlier list.
3. **An interval is `[first session as a member, first session no longer a member)`**, as the press releases word it: "effective from September 30, 2025 (close of September 29, 2025)" starts the interval on 2025-09-30.
4. **Members already present at the horizon have `entry_observed = false`** and no `announced_at`. The spec's DDL has `announced_at NOT NULL`; inventing an announcement time for them would be a fabricated fact, so the column is nullable.
5. **`exit_announced_at` is stored next to `announced_at`** (addition to the spec DDL). Announcement-effect research needs both ends.
6. **`source` is stored per interval** (`SEED`, `PRESS_RELEASE`, `MANUAL`, `PROXY`), so a rank-based proxy history is never mixed silently with official membership (spec 02 s6.6, gaps).
7. **A demerger's dummy constituent is an ordinary interval with `is_dummy = true`.** The count check counts real members against the target and dummies apart, so 51 members in a dummy window is not a break.
8. **Change events come in as a curated CSV change file** (one row per security added or removed: index, announcement date and optional time, effective date, action, symbol, company, dummy flag, `resolve_on`, source URL). Any bad row fails the whole file with its line number.
9. **A symbol is resolved to a security on the announcement date**, never today's: symbols get renamed. A dummy that has no symbol yet when it enters carries `resolve_on`. A change with an unresolved symbol is held back whole and reported.
10. **The announcement time defaults to 17:00 IST** when the file gives only a date (spec 02 s6.6 step 4; `config/indices.yaml`).
11. **Storage is diff-based** (`IndexMembershipStore.replace`, migration 0007): a rebuild closes only the intervals that changed and writes the new ones, so earlier runs stay readable as the database stood then.
12. **Replication check** (`replication_residuals`): weighted member returns against the official index return, weights passed in by the caller. A day on which any member lacks a return or a weight is reported as unknown, never computed from a partial sum. Tolerance 25 bps (Q17) is config.

## Verified against primary sources

| Item | Finding | Source |
|---|---|---|
| Nifty 50 changes of 2025-09-30 | Press release dated 2025-08-22: Hero MotoCorp (HEROMOTOCO) and IndusInd Bank (INDUSINDBK) excluded; InterGlobe Aviation (INDIGO) and Max Healthcare Institute (MAXHEALTH) included; "effective from September 30, 2025 (close of September 29, 2025)" | https://niftyindices.com/Press_Release/ind_prs22082025.pdf |
| Press release layout | Per index, "The following companies are being excluded:" and "... included:" tables with Sr. No., Company Name, Symbol; no ISIN; tables can break across pages | same |
| Jio Financial leaves the indices | Press release dated 2023-09-05: JIOFIN excluded from 19 indices including Nifty 50, "effective from September 7, 2023 (close of September 6, 2023)", after two consecutive sessions without hitting the price band | https://www.niftyindices.com/Press_Release/ind_prs05092023.pdf |

## Still UNVERIFIED or not done

- **The acceptance "rebuilt Nifty 50 tracks the official index within tolerance for 2010 to 2026" is not met.** It needs the full list of changes since 2010, the official index closes and free-float weights; none can be fetched from the build environment (every data host is blocked by its network policy), and free-float factors come with the shareholding data (P1-14). What is tested: the rebuild itself, the count check and the replication check, on a Nifty 50 shaped fixture built around the two verified press releases with 47 placeholder members.
- **No press-release PDF parser.** The layout is known from two releases read through a web fetch, but a parser written without real PDF bytes to test against would be guesswork. Until then changes are transcribed into the change file. Fetching the releases (`ind_prs{DDMMYYYY}.pdf` and the newer `nsearchives` path) is not wired either.
- Constituent list columns (`Company Name, Industry, Symbol, Series, ISIN Code`) are from memory; the list is read by column name, and a different name is a file-level error.
- The date the Jio Financial dummy's entry was announced: placeholder in the fixture.
- Pre-2008 press releases may not be online (spec 02 open question 7).

## Open points carried forward

- A job that loads change files and constituent lists through the RAW store and runs rebuild, count check and store: with the backfill (P1-20), when the files exist.
- Free-float weights for the replication check: P1-14 (shareholding pattern).
- The proxy history for periods without press releases.
