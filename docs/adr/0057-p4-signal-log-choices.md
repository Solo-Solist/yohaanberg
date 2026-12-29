# ADR 0057: P4 live choices (signal log)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P4-02: migration `0010`, `bt/live/chain.py`, `bt/live/signal_log.py`, `bt/jobs/anchor_logs.py`, `retention` in `bt/data/store/s3.py`.

## Decisions

1. **The chain is made by a trigger, not by the writer function.** Every inserted row is chained, whoever inserts it. `live.protect(table)` gives a log its two triggers, so the logs of later tickets (tickets, executions, kill events) need no code of their own. `append_signals` stays the only way in for a role that does not own the table.
2. **Nobody chooses the number, the time or a hash of a row.** The number is the last one plus one, taken under the lock. **Deviation**: the spec's `bigserial` leaves gaps after a rollback, so a gap would prove nothing. Here it means that rows were taken away.
3. **RFC 8785 for the content**, with two limits: keys must be ASCII, and a number keeps the digits that a double cannot hold, so that a change in any of them shows.
4. **The check is code of its own** in Python, not a function in the database that made the hashes.
5. **Heads go to three places**: a directory (always), a bucket with Object Lock in compliance mode for 6 years (when `BT_ANCHOR_S3_BUCKET` is set) and the daily message. The nightly job compares the log with every head in the directory. It cannot read the bucket, because spec 11 s8.3 gives it write access only; compare with the bucket by hand after an alarm.
6. The triggers also fire for a session that claims to be a replica (`ENABLE ALWAYS`).
7. Added to the table: `security_id` (a symbol can change), a unique key per run (a repeated run cannot log twice), `as_of` not after the time of writing. A downgrade is refused while the log holds rows.

## Limits

- **A superuser can switch the triggers off.** The check then finds a changed, removed or moved row. If they write everything anew from some row on, only the stored heads show it, so rows written since the last nightly run are not protected against them.
- "Freezes trading" (spec 11 s4.2) is an alert and exit code 1 today. The ticket generator (P4-06) has to refuse on a broken chain.
- Services still connect as the owner of the database. Separate roles need passwords and belong to the host set-up (P4-01): grant them `USAGE` on schema `live`, `SELECT` on the table and `EXECUTE` on `live.append_signals`.
- No schedule yet (P4-13). Not run against a real bucket.

## Checked

- RFC 8785: rules for text, order and numbers read through a page reader. The number format agrees with JavaScript's own on 400,000 random numbers, and with the samples of appendix B.
- S3 refuses an upload with a retention time but no checksum: boto3 documentation of `put_object`, read through a page reader.
- A row-level BEFORE trigger sees the rows its own statement inserted before: PostgreSQL 17 documentation, s37.2.

## Evidence

- `tests/integration/test_signal_log.py` (22 tests, in a database of its own): updates, deletes and truncation fail for the superuser too; seven kinds of tampering are found (acceptance); a log written anew fails against the stored head; four writers at once make one chain; the nightly job alerts with P1. `tests/unit/live/test_chain.py` (27).
- 46 deliberate errors in the code were each caught by a test.
- Speed: 164 microseconds to append a row, 92 to check it.
