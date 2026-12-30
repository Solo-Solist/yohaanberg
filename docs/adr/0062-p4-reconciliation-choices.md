# ADR 0062: P4 live choices (comparison with the broker)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-08: `bt/live/reconcile.py`, `bt/jobs/reconcile.py`, migration `0014`, `obstacles` in `bt/live/tickets.py`.

## Decisions

1. **A comparison first records today's trades**, then looks for what does not fit. So the trader types nothing on a normal day, and what is left is a real difference.
2. **Three kinds of difference, each mistake is named once:**

| Kind | What it is | What to do |
|---|---|---|
| `external` | A trade of today without a ticket that is not in the book | Take it in (`trades adopt`) or find out where it comes from |
| `typed` | More was typed for a ticket than the account traded | Correct the entry, or compare again when all trades are in |
| `position` | The book before today and the trades of today do not add up to what is held | Enter the corporate action (`trades adjust`) or read in the tradebook of the missing day |

3. **Quantities must agree exactly.** The spec's tolerance for prices (0.01) is not needed: prices come from the broker's trades.
4. **Any difference is a P1 alert and stops new tickets** until the next clean comparison. So does a trade of an earlier session that was recorded after the last comparison. New tickets on the same day are not held up by the trades of that day.
5. **There is a way out by hand**: `--by-hand "note"` records that the trader has compared the two. It is needed when the program is not available, or when it counts something differently. The note stays in the log.
6. **No answer is no comparison.** The job ends with exit code 3 and the text of the program, which says when a new login is needed. The schedule tries again and sends the P1 when it is late (ADR 0068).
7. **`obstacles`** gives every reason why a book gets no tickets, not only the first. The levels of P4-09 go in there.

## Not met

- Cash and margin are not compared (spec 11 s4.6, d): the live book has no cash account yet.
- There is no comparison every 60 seconds during the day.
- Not run against a real account (ADR 0061).

## Evidence

- `tests/integration/test_reconcile.py` (8 tests, with a made-up account that answers like the program). Acceptance ("injected mismatch raises P1 and blocks next-day tickets until resolved"; spec 11 AT-11): a trade from the phone, and new shares overnight, each give a P1 alert, and the next sheet is refused until the trade or the shares are in the book and a comparison is clean. On 60 random days with one mistake on two of three, exactly that mistake was named.
- 37 deliberate errors in the code, each caught by a test.
