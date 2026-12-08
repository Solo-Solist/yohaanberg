"""A Nifty 50 shaped fixture around two published changes.

Real (ADR 0028): the press release of 2025-08-22 puts InterGlobe Aviation and Max
Healthcare into Nifty 50 and takes Hero MotoCorp and IndusInd Bank out, effective
2025-09-30; Jio Financial entered as the Reliance demerger's dummy constituent on
2023-07-20 and left effective 2023-09-07 (press release of 2023-09-05).

Not real: the other 47 members are placeholders, every other change of those years is
left out, and the announcement date of the dummy's entry is a placeholder.
"""

from __future__ import annotations

import datetime as dt

from bt.common.timeutil import IST, UTC
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.index_membership import Change, IndicesConfig, load_indices
from bt.data.master.timeline import AttrRow, Period
from tests.conftest import CONFIG_DIR

CONFIG: IndicesConfig = load_indices(CONFIG_DIR)
NIFTY = "NIFTY50"
PLACEHOLDERS = tuple(range(1, 48))
RELIANCE, HEROMOTOCO, INDUSINDBK, INDIGO, MAXHEALTH, JIOFIN = 103, 201, 202, 203, 204, 205
SYMBOLS = {
    RELIANCE: "RELIANCE",
    HEROMOTOCO: "HEROMOTOCO",
    INDUSINDBK: "INDUSINDBK",
    INDIGO: "INDIGO",
    MAXHEALTH: "MAXHEALTH",
}
SEED_DATE = dt.date(2025, 10, 1)
SEED = (*PLACEHOLDERS, RELIANCE, INDIGO, MAXHEALTH)
HORIZON = dt.date(2023, 1, 2)

SEPT_2025_ANNOUNCED = dt.datetime(2025, 8, 22, 17, 0, tzinfo=IST)
SEPT_2025_EFFECTIVE = dt.date(2025, 9, 30)
DUMMY_IN = dt.date(2023, 7, 20)
DUMMY_IN_ANNOUNCED = dt.datetime(2023, 7, 6, 17, 0, tzinfo=IST)  # placeholder
DUMMY_OUT = dt.date(2023, 9, 7)
DUMMY_OUT_ANNOUNCED = dt.datetime(2023, 9, 5, 17, 0, tzinfo=IST)
JIOFIN_LISTED = dt.date(2023, 8, 21)

CHANGES = (
    Change(NIFTY, DUMMY_IN, DUMMY_IN_ANNOUNCED, included=(JIOFIN,), dummies=frozenset({JIOFIN})),
    Change(NIFTY, DUMMY_OUT, DUMMY_OUT_ANNOUNCED, excluded=(JIOFIN,)),
    Change(
        NIFTY,
        SEPT_2025_EFFECTIVE,
        SEPT_2025_ANNOUNCED,
        included=(INDIGO, MAXHEALTH),
        excluded=(HEROMOTOCO, INDUSINDBK),
    ),
)

CHANGE_FILE = """\
index_code,announced_on,announced_time,effective_date,action,symbol,company,is_dummy,resolve_on,source_url
NIFTY50,2023-07-06,,2023-07-20,INCLUDE,JIOFIN,Jio Financial Services Ltd.,true,2023-08-21,
NIFTY50,2023-09-05,,2023-09-07,EXCLUDE,JIOFIN,Jio Financial Services Ltd.,,,https://www.niftyindices.com/Press_Release/ind_prs05092023.pdf
NIFTY50,2025-08-22,,2025-09-30,EXCLUDE,HEROMOTOCO,Hero MotoCorp Ltd.,,,https://niftyindices.com/Press_Release/ind_prs22082025.pdf
NIFTY50,2025-08-22,,2025-09-30,EXCLUDE,INDUSINDBK,IndusInd Bank Ltd.,,,https://niftyindices.com/Press_Release/ind_prs22082025.pdf
NIFTY50,2025-08-22,,2025-09-30,INCLUDE,INDIGO,InterGlobe Aviation Ltd.,,,https://niftyindices.com/Press_Release/ind_prs22082025.pdf
NIFTY50,2025-08-22,,2025-09-30,INCLUDE,MAXHEALTH,Max Healthcare Institute Ltd.,,,https://niftyindices.com/Press_Release/ind_prs22082025.pdf
"""


def identifier_index() -> IdentifierIndex:
    listed = dt.datetime(2010, 1, 1, tzinfo=UTC)
    always = Period(dt.date(2010, 1, 1))
    rows = [AttrRow(sid, "NSE_SYMBOL", symbol, always, listed) for sid, symbol in SYMBOLS.items()]
    rows.append(AttrRow(JIOFIN, "NSE_SYMBOL", "JIOFIN", Period(JIOFIN_LISTED), listed))
    # One security under two symbols over time (Zomato became Eternal on 2025-04-09).
    renamed = dt.date(2025, 4, 9)
    rows.append(AttrRow(300, "NSE_SYMBOL", "ZOMATO", Period(dt.date(2021, 7, 23), renamed), listed))
    rows.append(AttrRow(300, "NSE_SYMBOL", "ETERNAL", Period(renamed), listed))
    return IdentifierIndex(rows)
