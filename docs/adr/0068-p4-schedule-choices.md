# ADR 0068: P4 live choices (the schedule)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-13: `config/schedule.yaml`, `bt/live/schedule.py`, `bt/live/messages.py`, `bt/jobs/{schedule,preflight,__main__}.py`, migrations `0019` and `0021`, the table of jobs on HLTH, the service `schedule` in `docker-compose.yml`. Decision 9 changes jobs of P4-03, P4-07, P4-08 and P4-09.
- Changed by ADR 0095, for a computer that is on in the evening only: which jobs may be missed (decision 5), when "stood still" is said (decision 6), and the heads of the logs, which are stored after the targets and not at 23:30.

## Decisions

1. **No Prefect (deviation from README R2).** A trading day here is fourteen lines, and each of them is a command that the trader can type as well. Prefect would put a server, a database and a worker between the clock and these commands, all of which have to run before a ticket appears, and a whole day could not be tried out in a minute. The jobs also have to run where the Kite CLI is, which at first is the trader's own computer. So one small program starts them (`python -m bt.jobs.schedule`) and writes down what became of them (`ops.job_run`). The way back is short: a flow that starts the same commands and reads the same exit codes. The services of the profile `batch` stay, unused.
2. **A job says how it went by its exit code.** 0: done. 1: something is wrong, and the job has sent the message itself. 3: something is not there yet, start me again. Anything else: it broke off, or a message of it did not go out (ADR 0069). No decision hangs on a text; what a job said last is only shown.
3. **One job after another, in the order of the file,** each in a process of its own with a time limit. The comparison is always there before the value of the day, the files before the targets. Nothing long starts while the market is open, because it would hold up the watch.
4. **What waits or broke off is tried again** every few minutes until it is of no more use: a decision has to be on record before 09:00, a comparison before the open is worth nothing after it.
5. **Who is told what.** P1 when it cannot wait: a job that is not done by its `late`, a watch that breaks off. It comes again every half hour, for the login at the broker every five minutes (as the spec asks), and one message says that all is right again. P2, once, for the rest. All that is wrong in one minute is one message. A job that has told its trouble itself is not told twice, and one that was missed does not matter when a later one has done the same.
6. **It goes on where it was.** After a restart it starts what is due and not done. When it stood still for more than 15 minutes, a message says from when to when, but only if something was to be done in that time. On its very first day nobody hears of the jobs whose time was over. A second one with the same database is refused. While the database is down or a setting cannot be read there is a P1 after three minutes and then every half hour, and it goes on by itself afterwards.
7. **Only on days with trading,** by the calendar of the exchange. `{book}` in a line is each book at the broker with shares or open tickets, and the newest one. Without a book at the broker the evening, the targets and the logs run alone.
8. **Before the day (05:30)** one P2 with everything that HLTH calls wrong: data, targets or heads of the logs of last night that are not there, a book that was not watched, compared or valued, less than a quarter and less than 30 GB of the disk free (ADR 0089), a calendar that ends within 30 days, no Telegram, and no Kite CLI for a book at the broker.
9. **What the simulated days changed in the jobs:**
   - No answer from the broker is exit code 3 for the comparison and for the value of the day, not a P1 each time. The schedule tries again and tells it when it is late.
   - What a person has accepted (`--accept`) stays accepted when the same session is taken again in the morning and the check finds exactly the same. Before, a false P1 came at 08:10.
   - A second look at a session sends a message only when it changed something. When it fails, what was there stays, and that is a P2.
   - A second download that fails falls back to the file that was there before.
   - The evening waits for the bhavcopy and the index levels until 20:30, for other files as before.
10. **What a job says only once is kept until it is out** (`ops.unsent`). The evening and the targets put their result on record and then say it, so their next start finds nothing to do and would be silent: new tickets would lie there and nobody would hear of them. Now the message goes out with the next start, with the time it is from. Until then the job counts as broken off, so the schedule starts it again and tells the title itself as soon as it can. Other jobs find the same trouble again and say it again.

The timetable of the spec (11 s4.1) and where each line is:

| Spec | Here |
|---|---|
| 05:30 preflight | `preflight`, with the containers as the monitoring sees them (ADR 0069). Before it `backup` at 05:20 checks the copy of the night (ADR 0070). A clock that is slow is found by the watch |
| 06:00 instruments | new names come with the bhavcopy of the evening (ADR 0066, part 2) |
| 07:00 documents, 07:30 overnight text, 20:30 report, 21:00 LLM batch | the text layer (P5) |
| 08:00 login, P1 every five minutes from 08:40 | the comparison from 08:20 on finds out; P1 at 08:40, 08:45 and so on until 09:10 |
| 08:10 risk lists | `evening --again` at 08:10 |
| 08:20 comparison before the open | `reconcile` |
| 08:30 orders of the day | `signals` once more: new tickets only when the lists changed something |
| 08:45 approval, 09:20 execution, 15:00 cutoff | none, the trader places every order (R21) |
| 09:15-15:30 live loop | `alarms watch` every minute from 09:16 to 15:29 |
| 16:20 comparison, 16:30 profit and loss | `reconcile` at 15:45 and 16:20, then `alarms close` and `trades day` |
| 18:00-19:30 files | `evening` from 17:45 every ten minutes, P1 at 21:00, once more at 22:00 |
| 19:45 signals | as soon as the prices are in, from 19:00 on; at 22:30 in any case, so that the message says what is missing |
| 22:00 history | by hand: `evening --from DATE` |
| 23:00 old sessions of the login | there are none (ADR 0067) |
| 23:30 backup | `anchor_logs` as soon as the targets are there, from 19:00 on; the backup at 02:00 is made by a container of its own (ADR 0070) |
| Saturday 10:00 | the copy is read back every night (ADR 0070); the rest with P5 |

## Not met

- **Nobody tells when the whole machine is off,** or has no network, until the trader names a service outside that expects a sign of life (`BT_ALIVE_URL`, ADR 0069). The schedule tells it afterwards.
- The Kite CLI is not in the Docker image. With a book at the broker, stop the container and run the schedule on the machine that has the CLI. How it logs in on a server without a screen is not known yet.
- A message cannot be acknowledged (`/ack` in the spec). A P1 stops when its cause does.
- A Muhurat session in the evening (the next Diwali is 29 October 2027) is over after the times of the file. Move them for that day, or start comparison, value and evening by hand.
- The jobs of a day come from the file as it is now. A job that gets another name during a day starts again.

## Evidence

- Acceptance ("one full simulated trading day passes"): `tests/integration/test_trading_days.py` takes the shipped schedule and the real jobs from Monday evening to Wednesday morning, minute by minute, with a made-up market, exchange, broker and trader. Nobody does anything but place the tickets, and every job and message is as listed there. The second day goes wrong: no login until 08:48, a watch that breaks off, a computer asleep from 14:00 to 17:00, files that come at 19:50 and fail a check, and a person who accepts them at 21:00.
- 43 tests with a made-up machine and clock (`tests/integration/test_schedule.py`) for the rules of decisions 2 to 7, among them real processes that hang, break off or are killed; 93 without a database (`tests/unit/live/test_schedule.py`), among them every mistake in `config/schedule.yaml` that is refused; two for the check before the day (`tests/integration/test_preflight.py`).
- A day in real time: on Wednesday 30 December 2026 the schedule and the terminal ran from 14:43 to 23:30 as on a machine of their own, with a made-up exchange and broker. Every job started in its minute and was done, or had said itself what was wrong: K1 at 15:02 and at the close, the comparison with the broker at the third try (15:55), the files of the day at the third try (18:05), the targets for the next day at 19:00, and at 23:30 all 11 logs unchanged. The jobs of the morning were over when it started for the first time and were left out, as decided above.
- 220 deliberate errors, one at a time in a copy of the repository: a test fails for each of them.
