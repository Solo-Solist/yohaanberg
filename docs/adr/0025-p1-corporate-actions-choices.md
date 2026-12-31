# ADR 0025: P1 data spine implementation choices (corporate actions)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-09 (corporate actions ingest). Continues ADR 0024. Spec: 02 s3.3, s4.2, s6.2, s6.3.
- Changed by ADR 0094: the actions come from NSE's daily bundle, not from its website; a dividend without an amount no longer waits for a person (point 2).

## Decisions

### Reading an announcement

1. **The subject line is parsed into typed terms** (`bt/data/corpactions/subject.py`): type, ratio, face values, cash per share, rights price. One subject can hold several actions ("Dividend Rs 2 And Bonus 1:1"); each part becomes its own record.
2. **Anything not fully understood is stored as `pending_review`, never guessed.** That covers demergers, mergers, capital reductions, schemes, percent dividends or rights premiums without a face value, and unrecognised wording. A subject with a recognised action and an unrecognised part keeps the action and adds an `OTHER` review record for the rest.
3. **A split and a consolidation are told apart by the face values**, not by the wording.
4. **Informational records are not stored:** meetings (AGM, EGM, postal ballot) next to nothing else are counted as `ignored`. Buyback, interest and redemption records are stored without a factor.

### Factors

5. **P1-09 fills only the factors the terms alone determine:** split and consolidation (face-value ratio), bonus (ratio). `factor_status=auto`.
6. **Dividend and rights factors need the last cum close** and are left empty for the adjustment engine (P1-10). The formulas are already in `factors.py` (spec 02 s6.3) with their tests, including the plausibility range (0, 50] of Q15, which the database also enforces.
7. **A demerger factor is never automatic.** The RIL/JFS fixture enters it by override: 2580.00 / 2841.85 from the special pre-open session.

### Storage (migration 0005)

8. **Versioned records:** `ca_id` is fixed for the life of an action; every change is a new `version` and closes the previous one's `sys_period`. Nothing is updated in place or deleted.
9. **Reading as of two times:** `as_of(system_ts, knowledge_ts)` returns, per `ca_id`, the highest version recorded by `system_ts` and published by `knowledge_ts`. A later revision does not hide the original from an earlier knowledge time (AT-03).
10. **Two columns were added to the spec DDL:** `published_basis` (how `published_at` was obtained) and `note` (why a record needs review, or who overrode it).
11. **`published_at`** is the exchange broadcast time when the feed has one (`BROADCAST`). Otherwise it is the first fetch time (`FIRST_SEEN`), capped at 09:00 IST on the ex-date (`EX_DATE_OPEN`): an action is public by the open of its ex-date, and a backfill must not stamp old actions with today's time. `MANUAL` when an analyst gives it.
12. **One live action per `(security, type, ex-date)`,** enforced by a partial unique index that leaves rejected records out.

### Two exchanges

13. **Same action, same terms from NSE and BSE becomes `exchange=BOTH`, `verified`.** Different terms becomes `pending_review` and no factor from either side is used.
14. **Attach rules are those of the bhavcopies** (ISIN, else symbol and series, else scrip code; an unknown ISIN is never rescued), tried on the ex-date and then on the day before, because an ISIN that changes on the ex-date is announced under the old one. Announcements for unknown securities are reported with the reason and not stored.

### Changes over time

15. **A moved ex-date is one action with a new version,** recognised only inside a refreshed window: old ex-date in the window, missing from the new document, a record with the same terms within 31 days.
16. **A record that disappears from the feed is reported as `withdrawn` and left untouched.** Dropping a factor because one response was incomplete is worse than keeping it until someone looks.
17. **Analyst decisions hold.** `manual_override` and `rejected` records are never changed by a feed; the run lists them as `held`.

### Manual overrides

18. **`ref.corporate_action_override`** holds analyst entries: any term or factor, a corrected ex-date, a publication time, or a rejection, each with a reason and the person. An empty field keeps the feed value. One active override per `(security, type, ex-date)`; a new one deactivates the old one. Applying an override writes a new version, or a new action when no feed reported it.

### Fetching

19. **Feeds are a new kind of source** (`feeds:` in `sources.yaml`, `fetch_feed_to_raw`): a JSON endpoint asked for a date window. Unlike a dated file it is fetched every time, because the answer for a window changes; identical bytes are still stored once. A 200 answer that is not JSON is logged as rejected.
20. **The ingest job commits after each window,** so a failure late in a long range keeps the windows already stored.

## Verified against primary or secondary sources

| Item | Finding | Source |
|---|---|---|
| NSE record layout | Keys `symbol, series, ind, faceVal, subject, exDate, recDate, bcStartDate, bcEndDate, ndStartDate, ndEndDate, comp, isin, caBroadcastDate`; dates as `17-Oct-2023`; the Gensol record (Bonus 2:1, ex-date 2023-10-17) | Sample record in spec 02 s3.3; not fetched live |
| BSE record layout | Keys `scrip_code, short_name, long_name, Purpose, Ex_date, exdate, RD_Date, BCRD_FROM, BCRD_TO, ND_START_DATE, ND_END_DATE, payment_date`; `Ex_date` as `25 Oct 2023`, `exdate` as `20231025` | https://github.com/BennyThadikaran/BseIndiaApi/blob/main/src/samples/actions.json and https://bennythadikaran.github.io/BseIndiaApi/usage.html |
| Kotak Mahindra Bank split | Sub-division Rs 5 to Re 1, new ISIN INE237A01036 from the ex-date 2026-01-14 (NSE circular 0036/2026) | https://nsearchives.nseindia.com/content/circulars/CML72216.pdf |
| RIL / JFS demerger | Record date 2023-07-20; special pre-open that morning set RIL at 2580.00 against a previous close of 2841.85; JFS derived at 261.85 | https://www.businesstoday.in/markets/company-stock/story/ril-share-price-settles-at-rs-2580-in-special-pre-open-session-jio-financial-at-rs-26185-390530-2023-07-20 |

## Still UNVERIFIED (handled as config or reported, not assumed)

- **No real corporate-action response has been parsed.** `python -m bt.jobs.ingest_corporate_actions --from ... --to ...` from the Indian IP is the real check; it also needs a populated security master.
- **BSE corporate-actions endpoint** (URL and parameters). The parser exists and is tested on the published sample layout; the fetch is not wired and no BSE feed is listed in `sources.yaml`.
- Format of NSE `caBroadcastDate`. Several formats are tried; one that is not understood is counted (`broadcast_unparsed`) and the record falls back to rule 11.
- Longest window the NSE endpoint accepts (`max_window_days: 90` in `sources.yaml`).
- Exact NSE subject wording for the Kotak split and the RIL demerger, and the Kotak record date. The fixtures follow the NSE pattern with the published dates.
- Unknown keys in a record are counted (`unknown_keys`), not rejected: a JSON API adds fields without notice.

## Open points carried forward

- **Dividend and rights factors, and the check of every auto factor against the exchange's adjusted previous close** (within 0.1%): P1-10.
- **Populating the security master from history,** then re-keying F&O contracts by `underlying_security_id` (ADR 0024 decision 12), and the shared-ticker rule (ADR 0023): with the backfill work, once real files can be read.
- **Withdrawn records** need a review queue; for now they are in the run report and the log.
- **F&O contract adjustments on a corporate action** (ADR 0024): P6.
