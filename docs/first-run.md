# From an empty machine to the first orders on paper

Nothing here costs money, and nothing here reaches a broker: an order on paper is a line in the database. Every step was rehearsed with a made-up exchange (ADR 0089), and the readers of the files were corrected with real ones of 20 days (ADR 0094).

**What it needs**

- A computer in India, because NSE turns away most addresses abroad. Linux with Docker Compose, git and make, and 8 GB of memory.
- On trading days it has to be on from 17:45 to 19:30, and when NSE is late until the message with the trades has come. When it was off, the next morning from 08:10 to 08:55 does as well. All times are IST.
- It may have other work to do. The settings below keep this program from taking its memory or its disk.

## 1. The program

```bash
git clone https://github.com/Solo-Solist/yohaanberg.git && cd yohaanberg
cp .env.example .env && make dev-secrets
mkdir -p /path/to/data/{lake,raw,anchors} /another/disk/copies
```

In `.env`:

| Setting | What it is |
|---|---|
| `BT_DATA_DIR=/path/to/data` | Where prices and the files of the exchanges go: the folder with the three from above |
| `BT_USER=1000:1000` | Who owns them: what `echo $(id -u):$(id -g)` says. After a change of it `make build` has to run again |
| `BT_BACKUP_DIR=/another/disk/copies` | Where the copies of everything go. Without another disk leave it out: they are beside the originals then and take as much room again, and HLTH says so |
| `BT_MEMORY_LIMIT=4g` | The most memory that the jobs may take, if the computer has other work. An evening needs 1.5 to 2.5 GB |

The disks of these folders have to be there whenever the computer starts, so not one that has to be opened by hand first. When a folder is not there, nothing starts that needs it.

```bash
make build
docker compose --profile core up -d --wait
docker compose exec api python -m bt.jobs.login
```

With `--scale grafana=0` in the second line it takes 270 MB less. Nothing here needs Grafana; it draws what the monitoring measures.

The last line shows a picture for an authenticator app. The terminal at http://127.0.0.1:8080 asks for its six digits. "A new book" there is for an account at the broker, so there is nothing to fill in now.

Jobs are started with `./scripts/job NAME`. That is what to type wherever a message or another page says `python -m bt.jobs.NAME`.

For messages on the phone: `docs/secrets.md`, "Turning on Telegram alerts", steps 1 to 3. Until then a job only prints them, and those of the schedule are in `docker compose logs schedule`.

## 2. Are the files as expected?

```bash
./scripts/job check_files --from 2011-04-01
```

It reads every kind of file on 20 days since then, which takes about two minutes, and has to end with "is as it was expected".

- A file or an index that NSE only has from a later year on is named. The history goes without it, but for the prices and the levels of the Nifty 50 and the Nifty 500. Where the prices have no ISIN yet, it goes by the symbols.
- Anything else is named with its day and its fault: then an address (`config/sources.yaml`), a parser (`bt/data/parsers`) or the name of an index (`config/indices.yaml`) has to be corrected first.

The history can only grow at its end, so the day on which it begins stays for good:

| `--from` | Good for | Sessions | Takes about | Room, about | With the copies |
|---|---|---|---|---|---|
| `2011-04-01` | Everything: 9 years to judge the strategy by, and the studies of announcements | 3,900 | 11 hours | 20 GB | 60 GB |
| `2017-01-02` | The targets. Only 3.4 years to judge the strategy by, too few for its gates | 2,480 | 7 hours | 12 GB | 40 GB |
| `2022-04-25` | The least that gives targets. The strategy cannot be judged before the end of 2029 | 1,170 | 3 hours | 6 GB | 20 GB |

Times and room are estimates. The files of NSE are 1.5 MB a day, and it gets no more than three requests a second.

## 3. The history

```bash
nohup ./scripts/job evening --from 2011-04-01 >> history.log 2>&1 &
tail -f history.log
```

One line for each session. As long as a job runs that was started like this, the computer does not go to sleep by itself. Closing its lid still sends it to sleep; the job goes on afterwards.

- NSE does not answer: it waits, for up to two hours, and goes on by itself.
- It stops with a message: the message says what to do, and with which command it goes on. One reason is a disk of which less than a quarter and less than 30 GB are free.
- Anything else has stopped it: the same line again. It goes on where it was.

At the end a message says "the data is in", with what was missing or odd on how many of the days. Then:

```bash
./scripts/job corporate_actions
```

lists demergers and other cases that NSE names without terms, each with the factor that the first price of the ex-date gives. Until somebody decides on one, that share is not bought. For the demergers that factor is right, and several can be settled at once:

```bash
./scripts/job corporate_actions factor 17 21 48 open "demergers, by the first price"
```

## 4. The first targets

```bash
./scripts/job signals
```

From 19:00 on for the next session, before 09:00 for the same day. The terminal then opens with the book `E2-paper-1`: TGT says what it wants to hold and why, SIG what it thinks of every share. The orders count as filled at the average price of the next session, so POS and PNL have something to show after the next evening.

## 5. From now on by itself

```bash
docker compose --profile core --profile live up -d --wait
```

`config/schedule.yaml` says what happens when, HLTH what became of it. After a restart of the computer everything starts again by itself. The jobs of the morning are for a book at the broker: a computer that is only on in the evening misses nothing, and nobody is told of them.

A normal evening sends three messages: the data is in, the trades on paper, the logs.

- A new version: `git pull && make dev-secrets build`, then the line above.
- To stop it: `docker compose --profile core --profile live stop`. Nothing is lost.
- The data to another disk: `docker compose --profile core --profile live down`, move the three folders, change `BT_DATA_DIR`, start it again. Docker asks whether to make the volumes new and says that data will be lost. Yes: only the old place is forgotten, the files are in the folders. (No, if there was no `BT_DATA_DIR` before. Then they are in the volumes.)
