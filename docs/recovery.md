# When something is lost

What is copied, all of it by the services `wal` and `backup` (`docker/backup/backup.sh`, ADR 0070), into the folder `BT_BACKUP_DIR`:

| What | How often | Where |
|---|---|---|
| Every change of the database | at once | `wal` |
| The whole database | 02:00, kept for seven nights | `base` |
| The lake, the raw files, the heads of the logs | every minute | `files` |

Not copied: the program (it is on GitHub), `.env`, the secrets, the history of Prometheus and Grafana, and the files of MLflow.

When `BT_DATA_DIR` is set, the lake, the raw files and the heads of the logs are in its folders `lake`, `raw` and `anchors`, and `docker volume rm` does not delete them. Wherever it names these three below, move the folders away as well and make them new and empty.

**Get this ready before you need it:**

- `BT_BACKUP_DIR` in `.env`: a folder on another disk, better on another machine. Without it the copies are on the disk of the database and are lost with it; HLTH says so. The folder is not encrypted, so the disk should be.
- A copy of `.env` and of the age key (`~/.config/sops/age/keys.txt`, see `docs/secrets.md`) in a place that is not this machine.

## The machine or its disk is gone

1. The old machine has to stay off. Two that run at the same time would send every message twice, and each would know only its own tickets.
2. On the new machine: install Docker, clone the repository, bring `.env`, the secrets (`docs/secrets.md`) and the folder with the copies, and name the folder in `BT_BACKUP_DIR`. When `BT_DATA_DIR` is set, make its three folders.
3. **Before anything else is started:**

   ```bash
   make build
   docker compose run --rm restore
   ```

   It says from when the last change is that came back. That has to be about the minute in which the old machine stopped.
4. Start it: `docker compose --profile core --profile live up -d --wait`. It makes a new full copy at once, and moves the old copies into a folder `before-DATE` next to it, which can be deleted after a week.
5. Log in at the broker (`kite auth login`) and compare: `python -m bt.jobs.reconcile BOOK`. Trades that were placed in the meantime are recorded by this. HLTH shows what is still missing; the schedule makes up for a missed evening by itself.

If step 4 came before step 3, nothing is lost: `docker compose --profile core --profile live down`, then `docker volume rm bharatterminal_pgdata bharatterminal_lake bharatterminal_raw bharatterminal_anchors`. In the folder with the copies delete `wal` and `base`, which are those of the empty database, and move the two from `before-DATE` into their place. Go on with step 3.

## Only the database is gone or damaged

`docker compose --profile core --profile live down`, then `docker volume rm bharatterminal_pgdata`, then as above from step 3 on. The lake and the raw files stay as they are.

## Back to a moment before a mistake

A wrong fill, amount or note is never a reason for this: take it back on its page. This is for a table that was deleted, or a migration that went wrong. Everything that was written after that moment has to be entered again.

1. `docker compose exec backup bash /backup.sh now` has to end with "read back": then all files are in the folder.
2. `docker compose --profile core --profile live down`
3. `docker volume rm bharatterminal_pgdata bharatterminal_lake bharatterminal_raw bharatterminal_anchors`
4. `docker compose run --rm restore "2026-12-30 14:05"` (IST, seconds are possible)
5. Look at it before anything else is started: `docker compose --profile core up -d --wait postgres`. When it is the wrong moment, repeat steps 2 to 4 with another one; without a time it is the end.
6. Steps 4 and 5 of the first section.

## A message about the copies

| Message | What to do |
|---|---|
| "The database is not copied" (P1) | `docker compose logs wal` says why. Mostly the disk of the folder is full or not there. When that is repaired it goes on by itself within seconds. After more than 10 GB of changes it begins anew by itself. |
| "Check of the copy: not done" (P2) | `docker compose logs backup` says why. Then `docker compose exec backup bash /backup.sh now`, which has to end with "read back", and `python -m bt.jobs.backup`. |
| "The copy of the night is not good" (P1): `FILE ... differ` | One of the two is damaged. The name of a raw file is the SHA-256 of its content; for a file of the lake it is in the newest file of `lake/releases`. Compare with `docker compose exec backup sha256sum /data/FILE /backup/files/FILE`. Is it the copy, delete it: a minute later there is a new one. Is it the original: `docker compose run --rm --entrypoint cp restore /backup/files/FILE /data/FILE`. |
| the same: "on the disk of the database" | The disk of `BT_BACKUP_DIR` is not mounted, and the copies go into the empty folder in its place. Mount it, then `docker compose stop wal backup && docker compose start wal backup` (after `restart` they would still write into that folder). |
| the same: rows are missing, or a log is not what was written | Compare with the check of the logs in the database itself: the button on HLTH, or `python -m bt.jobs.anchor_logs`. If that is good, only the copy is not: make one with `now`. |

## Drill

Twice a year, and after every change of `docker/backup` or of the version of PostgreSQL. It does not touch the terminal that runs: a second clone, a copy of the folder, and names, ports and passwords of its own. Only the key of the login is the same.

```bash
git clone . /tmp/drill && cd /tmp/drill && mkdir .secrets
cat > .env <<'END'
COMPOSE_PROJECT_NAME=drill
BT_BACKUP_DIR=/tmp/drill/copies
BT_HTTP_PORT=8090
BT_POSTGRES_PORT=5442
BT_RESTORED_PORT=5443
END
docker compose -p bharatterminal cp backup:/backup copies
docker compose -p bharatterminal exec -T api cat /run/secrets/bt_login_key > .secrets/bt_login_key
./scripts/dev-secrets.sh
docker compose run --rm restore
docker compose --profile core up -d --wait
```

Compare the pages at port 8090 with those of the terminal that runs. Then take it away: `docker compose --profile core --profile restore down -v` and `sudo rm -r /tmp/drill`.
