# ADR 0089: P4 choices (the first evening)

- Status: Accepted (2026-12-31)
- Scope: what stands between this repository and P4-16 (start of paper trading) on a machine in India: `docs/first-run.md`, `python -m bt.jobs.check_files`, `--from` of `python -m bt.jobs.evening`, `BT_DATA_DIR`, `BT_MEMORY_LIMIT`, `scripts/job`. ADR 0066 has the evening job itself, ADR 0068 the schedule.
- Real files have been read since: ADR 0094.

The way there was rehearsed: a fresh clone in Docker with an empty database, and a made-up NSE and BSE that answer at their real addresses over HTTPS. What came out of it is below.

## Choices

1. **The files are looked at before the history is fetched.** `check_files` fetches and reads what the evening job reads, with the same code, on 20 sessions from the first year to the last. A layout nobody knew of shows after two minutes and not after hours. The files stay in the RAW store, so nothing is fetched twice.
2. **A file or an index that begins later is no fault,** when it is missing (or cannot be read) only before the first day on which it is good. The deliveries of NSE, for example, seem to begin around 2020 (`config/sources.yaml`). Only the prices and the levels of the indices have to be there: without them there is no session.
3. **`--from DATE` means "the history, from this day on".** The same command goes on where it stopped, whatever stopped it. It cannot begin earlier than the release does, because a release only grows at its end.
4. **The fill is patient.** Every evening the schedule starts the job again, but nobody does during hours of history. So with `--from` it waits ten minutes when an exchange does not answer, up to twelve times in a row. Without this a file that is not needed would also be missing for good, because of one bad minute.
5. **After more than five sessions the message sums up:** the last one in full, and of the others which file or check it was, on how many days, and when last. The first fill of the rehearsal ended with a message of 644 lines, 30 of them shown.
6. **One folder for the data, in and outside of Docker** (`BT_DATA_DIR`, owned by `BT_USER`). In volumes of Docker no program outside can read the lake. But the research jobs run there, because they need MLflow and write to `runs/`, and so does the schedule as soon as there is a book at the broker, because the Kite CLI is not in the image. Without the two settings all stays as it was.
7. **`./scripts/job NAME` is `python -m bt.jobs.NAME` in Docker.** Every message and page names the second form, which is right on the machine of a developer. One rule in the guide translates it.
8. **No address of a request is logged, by any program.** The library for HTTP writes every address into the log, and two of them are secrets: that of Telegram has the token of the bot in it, that of the sign of life (`BT_ALIVE_URL`) is the secret itself. This was switched off only in the notifier.
9. **`.env` may have names that do not begin with `BT_`,** like `COMPOSE_PROJECT_NAME`, which Docker reads from there. An unknown one with `BT_` is still an error.
10. **No alarm about the time before the start.** Prometheus runs with the terminal, the notifier only with the schedule. So the first message to the phone was a P1, "The schedule does not run", a minute before all was well. An alarm about a program that starts together with the notifier now waits until the notifier is there.
11. **TGT says that its limits are against the index.** The text above them has the VaR of the whole book, the table that of its difference to the index (07 s6.1), and both were called VaR.

The rest is about a computer that is used for other work as well, which is where paper trading begins:

12. **A folder that is not there stops the start.** Docker makes a missing folder that a service names as a path, empty and owned by root. After a start without its disk the program would find no history and begin a new one, and the disk could not even be mounted at its place. So the folders of `BT_DATA_DIR` and `BT_BACKUP_DIR` are volumes that point to them: Docker makes nothing, the container does not start and says why. The folders have to be made by hand once. As long as such a folder is empty, Docker gives it the owner that the image has at its place, so the image is built for `BT_USER`.
13. **Of a large disk 30 GB are enough.** The spec wants a quarter of the disk free. That is right for a small server; on a disk of 600 GB it is an alarm for good. So the disk is low when less than a quarter **and** less than 30 GB are free, and nearly full below a tenth **and** 10 GB (`bt/common/disk.py`, `docker/prometheus/rules.yml`). The advice is no longer `docker system prune`: it would delete the stopped containers of other projects.
14. **A history leaves that room.** It is the only thing here that can fill a disk in a night. Before each session it looks, stops with a message when the disk is low, and goes on with the same command. The evening always goes on: it takes little, and without it there are no targets.
15. **When memory runs out, the jobs go first.** They can be started again; the database and what else runs on the computer cannot, or not so easily (`oom_score_adj`). `BT_MEMORY_LIMIT` is the most that they may take. Docker keeps 50 MB of what each container says and no longer all of it.
16. **A job by hand keeps the computer awake** (`systemd-inhibit` in `scripts/job`), where the system allows it without a password. Hours of history would otherwise end when nobody touches the keyboard for a quarter of an hour. Closing the lid still means sleep: in a bag the computer would get hot.
17. **Every service can be named by itself.** `docker compose restart schedule` turns on the profile of the schedule alone, and Docker then refused with "no such service: migrate". It stands in the text of an alarm. So the database and its migrations are in the profile of every service that waits for them.

## What is left

- The lists of files of all releases grow with the square of their number, because every release names all of its files: 288 MB in the database after 1,163 releases, so about 1.3 GB after ten years. Old releases are never removed (open since P1).
- Our calendar begins with 2010, and the job looks some 20 sessions back, so no history can begin before February 2010.
- Room and time in the guide are estimates, made from 20 real days and from this rehearsal, whose market has 520 shares and 7,500 contracts a day.

## Evidence

- Rehearsal, 30 and 31 December 2026, on a machine with 4 processors: started from nothing in 32 s; 20 sessions looked at in 11 s; 1,163 sessions from 25 April 2022 to 30 December 2026 taken in one go, 2 s each without pauses; one demerger decided; first targets in 40 s, with 20 orders on paper. Then the schedule ran by itself. P5 and P6 were in place, so their checks of real files ran as well. After it the lake had 0.4 GB, the raw files 0.9 GB, the database 0.4 GB and the copies 3.3 GB.
- A second clone with `BT_DATA_DIR` and another owner: files of Docker and of programs outside of it are in one folder and belong to the same user, and the jobs work from both sides.
- Rehearsal of an update, 31 December 2026: a machine with the program from before these changes, a running database, 20 sessions of files and an owner of its own, then `git pull && make dev-secrets build` and the start. It takes about a minute and nothing is lost. At first the program could no longer write into the folders that were still empty (choice 12), and the logs of the schedule could not be read (choice 17).
- The evening job takes the first three sessions of each year from 2011 to 2022, each in a new database.
- Schedule, notifier and announcements stopped for nine minutes and started again: no alarm about the time without them. Before the change the first message was "The schedule does not run", also on the very first start.
- Tests: `tests/integration/test_evening.py` (the look at the files, the patience, the way on after a stop, the message in sum), `tests/unit/test_settings.py`, `tests/unit/test_notifier.py`, `tests/unit/strategies/test_e2.py`, `docker/prometheus/rules_test.yml`, `tests/unit/test_disk.py`, `tests/unit/test_scripts.py`, and the way back with a folder and an owner of its own, at first without its disk, in `tests/integration/test_core_stack.py`. Of 51 deliberate errors 50 are caught. The other one, no commit after each day in `check_files`, only keeps others waiting while it runs.
