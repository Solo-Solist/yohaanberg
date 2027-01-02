# ADR 0095: P4 choices (a computer that is on in the evening only)

- Status: Accepted (2026-12-31)
- Scope: paper trading on a computer that is on from 17:45 to 19:30: `config/schedule.yaml`, `bt/live/schedule.py`, `bt/jobs/{schedule,evening}.py`, the table of jobs on HLTH, `docker-compose.yml`. It changes ADR 0068 at the places named there.

With the timetable as it was, every such evening would have begun with a P1, "The schedule stood still", and a list of the jobs of the morning that were missed. An alarm that is always wrong is one that nobody reads when it is right.

## Decisions

1. **A job can be `spare`:** a book on paper does without it. These are the check of the copy, the check before the day, the files of the night, the targets of the morning and the last try for the files. When the computer was off at their time nobody is told, and HLTH says "the computer was off". As soon as there is a book at the broker they count as before, because then they are what makes its tickets right.
2. **What comes at night is taken with the next evening** when the morning was missed: once, just before the new session, and only if something is missing. If that fails, the new session goes on. It gets a release of its own, because the date of a release is what its readers know.
3. **The heads of the logs are stored as soon as the targets are** (`needs: targets`), from 19:00 on, not at 23:30. On an evening on which the computer goes off at 19:30 they would never have been stored. Whatever is written later that night is under the heads of the next evening.
4. **"The schedule stood still" is only said when something was not done in time because of it.** Before, a job that had just become due was enough: at 17:47 that is always the one for the files of the day.
5. **The check of the copy may run until 19:00.** The container for the copies makes one as soon as the computer is on, when that of 02:00 was missed.
6. **A database that answers late keeps its connections.** Docker asks it every 5 seconds whether it is there, and cuts the question off after 3. That happens on a computer that is short of memory, and on one that went to sleep in the middle of it. The server was the first process of its container, which is given every process whose parent is gone. What was left of the question ended with code 2, the server took it for one of its own processes that broke off, and ended all connections: the job that was running broke off with them. Now a small program is the first process (`init: true`), as it was in the containers of the copies. Found in the rehearsal of the history, when a copy of the whole database kept it busy for 7 seconds.

## What is left

- Three P3 messages come on a normal evening: the data is in, the trades on paper, the logs. The last one is there on purpose: it is the witness outside of this computer.
- When NSE is late, 19:30 is too early. It is safe to switch off when the message with the trades has come.
- An evening that was missed as a whole is taken with the next one. A book on paper then has one decision less.

## Evidence

- `test_a_computer_that_is_on_in_the_evening_only` (`tests/integration/test_trading_days.py`): the shipped timetable and the real jobs from Monday 18:55 to Wednesday 17:55, asleep between the evenings. Every job and message is as listed there, all of them P3, and the deliveries of Monday are there on Tuesday evening.
- `tests/integration/test_schedule.py`, `tests/unit/live/test_schedule.py`: the rules one by one, with and without a book at the broker.
