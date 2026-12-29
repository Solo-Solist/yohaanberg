# ADR 0029: P1 data spine implementation choices (releases and the lake reader)

- Status: Accepted (2026-12-08)
- Scope: choices made while building P1-19 (release manifests, snapshots, reading by release). Continues ADR 0028. Spec: 02 D6, s5.1 (`ops.release`), s5.2 (lake layout), s6.1 (state machine), s10, AT-10, AT-11.

## Decisions

1. **A release is a manifest file in the lake** (`releases/{id:08d}.json`, canonical JSON): id, cutoff time, kind, code version, parent, and every file with path, sha256, row count and date span. Readers use the manifest only, so a copy of the lake is readable without the database. `ops.release` and `ops.release_file` (migration 0008, DDL as spec 02 s5.1) hold the same facts for queries.
2. **`ops.release.manifest_sha256`** is an addition to the spec DDL: the hash of the manifest file, one value that identifies the whole snapshot.
3. **Lake files are write-once.** A new release lists its parent's files again by reference and adds its own (`part-{release_id}-{n}.parquet`); a correction leaves the old file in place for the releases that list it. Nothing in `bt/data/store/release.py` rewrites or deletes a committed file.
4. **The reader checks each file against its recorded hash** before the first read (`LakeReader`, on by default) and refuses a missing or changed file. `verify(release_id)` checks a whole release.
5. **`load(dataset, release_id, start, end)`** follows spec 02 s10. Files whose date span misses the range are not opened. The spec's `as_of` argument is not on this reader: point-in-time filtering by knowledge time belongs to the DataPortal (P2-03), which sits on top of it.
6. **Rows are published by key** (`publish` in `bt/data/store/publish.py`). Key of `eq_eod`: `(trade_date, exchange, symbol, series)`; of `fo_eod`: `(trade_date, exchange, contract_id)`. A key the release does not hold is appended as a new file; a key it holds with the same values adds nothing (AT-11); a key with different values is a revision by the source and the partition is written again as one file. The changed keys and columns are returned to the caller.
7. **Provenance columns do not make a row different** (`source_doc_id`, `published_at`, `ingested_at`). A re-read of the same values keeps the provenance of the first ingest, which is the earliest knowledge time.
8. **Partitions**: `eq_eod` by exchange and year, `fo_eod` by exchange, year and month (spec 02 s5.2). Files are sorted by `(security_id, trade_date, series)` and `(contract_id, trade_date)`, then the rest of the key, so the same rows always give the same bytes. Written with pyarrow, not DuckDB `COPY` (as ADR 0023).
9. **`compact`** rewrites a partition's many daily files as one. The rows read back are identical. It is a function, not yet a scheduled step.
10. **A release's cutoff is the moment its build started**, and that is its `created_at`. Corporate actions for the derived files are read as the database held them at the cutoff (`events_for_release`), so a correction that arrives during the build belongs to the next release and a later reader asking for `sys_period @> created_at` gets the same rows.
11. **Each release holds one set of derived files**, computed from its own canonical rows (`materialise_release`); the parent's derived files are not carried forward. Old derived files stay in the lake for the releases that list them.
12. **Adjusted prices are two datasets**, `eq_adjusted_split_only` and `eq_adjusted_split_div`, so reading a dataset never mixes the two series. The paths are as the spec gives them.
13. **Ids come from the database sequence** (`PgReleaseCatalog`), or from the manifests when there is no database (`LocalReleaseCatalog`, one writer at a time). An abandoned build removes its files and its id is not reused.
14. **AT-10's "reference backtest" is the adjustment engine for now.** No backtest exists before phase P2, so the reproducibility tests run adjusted prices and total returns from a release and compare output hashes in a run manifest that records the `release_id`.

## Verified

Nothing in this ticket depends on an outside source. Byte-for-byte repeatability of the Parquet writer was already tested in P1-04 (ADR 0023).

## Still UNVERIFIED or not done

| Item | State |
|---|---|
| A job that builds the daily release end to end (fetch, parse, attach, publish, derive, commit) | Not written. The steps exist as functions; the job comes with the backfill (P1-20), once real files have been parsed |
| `ops.revision_log` (spec 02 s6.1) | Not created. `publish` returns the revisions; nothing stores them yet. Belongs with the DQ framework (P1-18) |
| Garbage collection of daily releases after 90 days, weekly golden releases (spec 02 s10) | Not written. `kind` is recorded; no release is ever deleted |
| S3 as the lake | The builder and reader work on a local path. The RAW zone has an S3 store (P1-02); the canonical lake does not |
| Schema change of a canonical dataset | `publish` refuses to merge into files with an older schema and says so. A migration step that rewrites old partitions is not written |
| Two writers at once | Not supported. The manifest is never overwritten (the second commit fails), but there is no lock |
| Size | Tested on small tables. `publish` reads a whole partition to compare keys; a year of NSE equities is about 0.5 million rows. Not measured on real volumes |
