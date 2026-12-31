# ADR 0069: P4 live choices (monitoring)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-14: `docker/prometheus/rules.yml` and `rules_test.yml`, `docker/alertmanager/alertmanager.yml`, `bt_heartbeat_timestamp_seconds` and `bt_disk_free_ratio` of the API, `unsent` and `sign_of_life` in `bt/live/notifier.py`, the warning and the slow clock in `bt/live/alarms.py`, `bt/signals/review.py`, two lines on HLTH.

## Decisions

1. **Whoever sees a fault first tells it.** Most rules of spec 11 s8.2 are about the data, the book or a job. The job that finds such a thing sends the message itself, with what to do, and needs no server for metrics. Prometheus is left with what no job can tell: trouble with the programs and the machine they run on.

| Rule of the spec | Here | Who tells it | Fault injected in |
|---|---|---|---|
| Last tick older than 30 s; stream down for 10 s | P1 (K1): more than 10% of the names without a price of the last 30 s, no answer from the broker, or a clock that is slow. No stream (ADR 0064) | watch, every minute | `test_alarms.py` (both) |
| Broker session not valid after 08:40 | P1 every five minutes | schedule | `test_trading_days.py`, second day |
| Egress IP; orders per second; unknown orders | none, no order leaves this system (R21). A trade that no ticket asked for is found by the comparison | comparison | `test_reconcile.py` |
| Differences to the broker | P1, no new tickets | comparison | `test_reconcile.py` |
| Day below -1.0%, below -1.5% | P2 (K0, new), P1 (K1, K2) | watch | `test_alarms.py` (both) |
| Live against paper, shortfall | none yet: there is no live trade before P7-03 | | |
| Data missing at 20:00 | P1 at 20:30, the hour of spec 02; F&O prices P2 | evening; the schedule at 21:00 when the job itself broke off | `test_evening.py`, `test_schedule.py` |
| Data checks failed | P1, no release and so no targets | evening | `test_evening.py` |
| Signal run failed | P1 | signal run; the schedule when it is late or broke off | `test_signals.py`, `test_schedule.py` |
| Chain of the logs broken | P1 for each log | heads of the logs | `test_signal_log.py` |
| IC of a factor, 60 days | P3, a line in the message of the evening; another rule, see 7 | signal run | `test_review.py`, `test_signals.py` |
| LLM cost, cache, escalation; lag of documents | with the text layer (P5) | | |
| Last WAL push older than ten minutes | P1 (ADR 0070) | Prometheus | `rules_test.yml` |
| not in the spec | P1: the copy of the night does not come back as it was | check of the copy | `test_backup.py` |
| Disk below 25%, below 10% | P2, P1 | Prometheus | `rules_test.yml` |
| Flow late by 15 minutes | each job has its own `late` (P1), the rest is a P2 | schedule | `test_schedule.py` |
| not in the spec | P1: the API, the database or the schedule does not answer. P2: Redis, Telegram | Prometheus | `rules_test.yml` |

2. **A message that does not go out makes a failure of its job.** The exit code of the job is then "broke off", so the schedule tells it in its place and starts the job again. Before, a comparison that found a difference ended with "I have told it" even when Telegram had refused the message.
3. **The schedule is watched by Prometheus.** It gives a sign of life every minute, also while a job runs (ADR 0068). Seven minutes without one are a P1. The API passes the sign on, because Docker asks it for its health every 15 seconds anyway.
4. **Nobody inside can tell that the machine is off, or that Telegram is out of reach.** So the schedule can ask for an address outside every minute (`BT_ALIVE_URL`), and for the same address with `/fail` while a message of its own waits. A service there sends an e-mail or a message when it hears nothing. healthchecks.io and Better Stack take exactly these two calls. Nothing about a book goes there. The address is kept like a password: whoever knows it can say that all is well. It is empty until the trader has an account; HLTH says so.
5. **A day of -1% is a warning (K0, P2): nothing stops and nothing has to be done.** Next to a stop it would say nothing new and is left out.
6. **A clock that is slow is a K1.** Whether a price is old is judged by the clock of this machine. On a slow one a price from half an hour ago looks new. So the newest price of all must not be more than 30 seconds ahead of the clock. A fast clock makes every price look old, which is told already.
7. **A factor that has lost its power is found by spec 04 T20, not by the 60 days of spec 11.** A healthy factor (monthly IC 0.03 on average, 0.10 around it) would be on the list of the 60-day rule a third of the time, with 1.3 new alarms a year, so about twelve for nine factors. T20 (mean of a year below zero at six month ends in a row, or for a year below half of the mean before) rings 0.14 times a year for it, and after 1.2 years when the factor has died (median of 2,000 simulated histories). It only asks for a look: the weights follow the ICs of the last months by themselves.
8. **No dashboards in Grafana.** What the four of the spec would show is on TODAY, PNL, RISK, SIG and HLTH, next to the forms that act on it. Grafana stays in the stack with Prometheus as its source, for a look at a metric by hand.
9. **A P1 comes again every 30 minutes, as from the schedule, everything else after a day.** While the database is down, nobody knows when the schedule was last alive, so only the database is told. A database that is down comes from both, Prometheus after one minute and the schedule after three: each has to work without the other.

## Not met

- Nobody tells when the whole machine is off until `BT_ALIVE_URL` is set. That needs an account of the trader.
- "Telegram delivery is failing" goes through Telegram itself, so it arrives when that works again.
- A P1 cannot be acknowledged. It stops when its cause does.
- When Prometheus, Alertmanager or the notifier is down, HLTH and the check at 05:30 say so, not a message at once.
- Without Docker there is no Prometheus: a schedule that hangs is then told only by the service outside.
- The clock is only checked by the prices, so not before 09:16 and only with a book at the broker.

## Sources (looked up 2026-12-30)

- healthchecks.io: [calls](https://healthchecks.io/docs/http_api/), [`/fail`](https://healthchecks.io/docs/signaling_failures/), [prices](https://healthchecks.io/pricing) (20 checks without charge), [who runs it](https://healthchecks.io/about). Better Stack: [heartbeats](https://betterstack.com/docs/uptime/cron-and-heartbeat-monitor).
- [Tests of alert rules](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/) with promtool.

## Evidence

- Acceptance ("each rule fires on an injected fault"): every line of the table has its test. The rules of Prometheus are run by its own tool in CI, with series that go wrong and series that only nearly do; the test fails when a rule has no fault (`tests/integration/test_core_stack.py`).
- Tried once in Docker with everything but the bot: the container of the schedule was stopped, the P1 came seven minutes later and the all-clear 37 seconds after the start. The disk of that machine had 18% free, and the P2 for that came too. In an Alertmanager with this configuration a database that is down held back the message about the schedule.
- `tests/unit/test_notifier.py` and `tests/integration/test_schedule.py`: what the service outside hears, minute by minute, while messages fail and work again; that the address is never in the log.
- 109 deliberate errors, 23 of them in the rules of Prometheus: a test fails for each of them.
