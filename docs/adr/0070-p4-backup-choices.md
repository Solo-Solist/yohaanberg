# ADR 0070: P4 live choices (backups)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-15: `docker/backup/backup.sh`, the services `wal`, `backup` and `restore`, migration `0020`, `bt/jobs/backup.py`, the rule `BtBackupSilent`, a line on HLTH, lost files in `bt/data/store/raw.py`, `docs/recovery.md`.

## Decisions

1. **PostgreSQL's own tools instead of WAL-G (deviation from the build plan).** `pg_receivewal` copies every change, `pg_basebackup` makes the full copy, `pg_verifybackup` checks it. They come with the image of the database: nothing more to trust, to update or to learn. WAL-G is made for a store like S3, which this machine does not have yet. For one small database with a tested way back the simple tools are good enough ([a consultant's view of April 2026](https://thebuild.com/blog/after-pgbackrest/)).
2. **Copied as it is written, not every few minutes.** A change of the database is in the folder a moment after its commit; the trader's click never waits for it. New files of the lake, raw files and heads of the logs follow within a minute. The spec allows a loss of five minutes.
3. **A copy counts only when it was read back, every night and not every two weeks.** At 02:00, after the last job of the day, or as soon as the computer is on:
   - the full copy is made and its checksums are compared;
   - only then the rows of all tables are counted, so the way back has to go through the changes as well;
   - copy and changes go into a second server, which stops exactly at the count, because rows may be written at any time;
   - all other files are compared byte by byte;
   - only then the copy gets its name and the oldest of the seven goes. Copies that fail never push out a good one.

   The check before the day (`python -m bt.jobs.backup`) then compares the rows of every table, and checks the chains and the stored heads of the logs in the second server, with the code that also checks the originals.
4. **When the changes have a gap, all copies begin anew.** This happens when the database is new or was brought back, when the folder is another one, and when nobody has copied for so long that the database had to throw changes away. It keeps at most 10 GB of them, because its own disk must not fill up. The older copies go into a folder `before-DATE` and are never deleted by the program.
5. **Back to a moment is for a table that was deleted, not for a wrong entry.** The logs are append-only, and a wrong fill is taken back on its page. Files that are newer than the moment stay out, so the jobs make them again.
6. **The way back never writes over anything.** It refuses a database or files that are there, leaves nothing behind when it fails, and gives the database the password of the new machine.
7. **After a loss the database can be ahead of the files by a minute.** The raw store therefore fetches a file again when its bytes are gone, so the evening run heals by itself.
8. **Who tells what.** Nobody has copied the changes for ten minutes: P1 from Prometheus. The copy failed, does not fit or was on another disk until a few nights ago: P1 from the check. No copy was made: a line in the message of 05:30 and a P2 at 09:00, because the older copies and every change are there.
9. **A copy on the disk of the database is shown as that, without a colour and without a message.** It helps against a mistake, not against a broken disk. Another disk is the trader's to name (`BT_BACKUP_DIR`).

## Not met

- **No copy away from this machine and no standby.** The spec wants both in the cloud; they come with the server (P4-01). Until then a fire or a thief takes everything, unless `BT_BACKUP_DIR` is on another machine.
- The folder is not encrypted. Its disk should be.
- Not copied: the history of Prometheus and Grafana, and the files of MLflow (its database is copied).
- The time for the way back was measured with 70 MB. With ten years of real files it takes longer, by about the time that copying the folder takes.

## Sources (looked up 2026-12-30)

- PostgreSQL 17: [pg_receivewal](https://www.postgresql.org/docs/17/app-pgreceivewal.html), [replication slots and their limit](https://www.postgresql.org/docs/17/runtime-config-replication.html).
- The state of the other tools: [pgBackRest, April 2026](https://www.percona.com/blog/ensuring-postgresql-backup-continuity-a-pgbackrest-update/).

## Evidence

- Acceptance ("restore test green"): `tests/integration/test_core_stack.py` runs in CI with the real containers. The copy of the stack was read back, also while rows are written; a new file is copied and a changed one is found; and an empty machine that has only the folder comes back as it was before somebody deleted something, although a later full copy exists.
- Acceptance ("failover drill within 30 min"): tried on 30 December 2026 with the data of a day that ran in real time (27,299 rows, 48 files). All containers were killed at once while a row was written every tenth of a second. The last row that had been committed was there again. Building the image from nothing took 69 seconds, bringing the folder 3, the way back 1, the start 32. Ten pages of the terminal were the same as before, and the check of the logs was good. The hours that a new machine and its secrets take come on top.
- Only the database lost: the same rows in every table, 33 seconds. Every command of `docs/recovery.md` was run as it stands there.
- Tried by hand, and told or healed each time: nobody copies the changes, two copies at the same time, a damaged file, a damaged change, a copy that was cut off, more than seven copies, a full disk under the copies, changes thrown away by the database, another folder and back, a moment before the first copy, one in the future, and a computer that was off all night.
- `tests/integration/test_backup.py`: what the check says for each kind of trouble.
- 103 deliberate errors, 33 of them in the script and run with real containers, 7 in the rule of Prometheus: a test fails for each of them.
