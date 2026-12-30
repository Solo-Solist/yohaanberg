"""Rebuild config/calendars/nse_holidays.csv from two independent open-source calendars.

Run (the two libraries are deliberately NOT project dependencies):

    uv run --with exchange_calendars --with pandas_market_calendars \
        python tools/build_holiday_seed.py

Method: take weekday closures 2010-2026 from exchange_calendars (XBOM) and from
pandas_market_calendars (NSE). Where both agree the date is written as a holiday.
Disagreements must be listed in RESOLVED below with a primary/secondary source,
otherwise the script fails. The libraries follow the exchange's list with a delay, so a
newer year is copied from the circular into PUBLISHED. Muhurat and weekend sessions live in
nse_special_sessions.csv, which is maintained by hand with a source per row.

The seed is evidence class HOLIDAY_MASTER. Ticket P1-20 reconciles it against
bhavcopy presence (spec 02 AT-14); bhavcopy wins.
"""

from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

import exchange_calendars as ec
import pandas as pd
import pandas_market_calendars as pmc

START, END = dt.date(2010, 1, 1), dt.date(2026, 12, 31)
OUT = Path(__file__).resolve().parents[1] / "config" / "calendars" / "nse_holidays.csv"
SPECIAL = OUT.with_name("nse_special_sessions.csv")

# date -> (is_holiday, source). Every library disagreement must be resolved here.
RESOLVED: dict[dt.date, tuple[bool, str]] = {
    # Muharram 2013 was moved from Thu 14-Nov to Fri 15-Nov.
    dt.date(2013, 11, 14): (
        False,
        "https://www.businesstoday.in/markets/stocks/story/stock-markets-closed-for-muharram-on-november-15-not-14-43430-2013-11-13",
    ),
    dt.date(2013, 11, 15): (
        True,
        "https://www.businesstoday.in/markets/stocks/story/stock-markets-closed-for-muharram-on-november-15-not-14-43430-2013-11-13",
    ),
}

# Weekday closures after END, from the exchange's own circular.
CIRCULAR = "https://nsearchives.nseindia.in/content/circulars/CMTR78111.pdf"
PUBLISHED = (
    dt.date(2027, 1, 26),
    dt.date(2027, 3, 10),
    dt.date(2027, 3, 22),
    dt.date(2027, 3, 26),
    dt.date(2027, 4, 14),
    dt.date(2027, 4, 15),
    dt.date(2027, 4, 19),
    dt.date(2027, 5, 17),
    dt.date(2027, 6, 16),
    dt.date(2027, 10, 29),
)


def main() -> int:
    weekdays = [d.date() for d in pd.bdate_range(START, END)]
    ec_open = set(ec.get_calendar("XBOM").sessions_in_range(str(START), str(END)).date)
    pmc_open = set(pmc.get_calendar("NSE").valid_days(str(START), str(END)).date)
    with SPECIAL.open() as fh:
        special = {dt.date.fromisoformat(r["session_date"]) for r in csv.DictReader(fh)}

    rows: list[tuple[dt.date, str]] = []
    unresolved: list[dt.date] = []
    versions = (
        f"exchange_calendars {ec.__version__} XBOM + pandas_market_calendars {pmc.__version__} NSE"
    )
    for d in weekdays:
        a, b = d not in ec_open, d not in pmc_open
        if d in RESOLVED:
            closed, source = RESOLVED[d]
        elif d in special:
            # Weekday Muhurat day: closed for the regular session by definition.
            closed, source = True, "nse_special_sessions.csv"
        elif a == b:
            closed, source = a, versions
        else:
            unresolved.append(d)
            continue
        if closed:
            rows.append((d, source))
    if unresolved:
        print("Unresolved library disagreements:", [str(d) for d in unresolved], file=sys.stderr)
        return 1

    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["holiday_date", "evidence", "source"])
        for d, source in rows:
            w.writerow([d.isoformat(), "HOLIDAY_MASTER", source])
        for d in PUBLISHED:
            w.writerow([d.isoformat(), "CIRCULAR", CIRCULAR])
    print(f"wrote {len(rows) + len(PUBLISHED)} weekday closures to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
