"""Rules Q10 to Q13 on ``fo_eod`` (spec 02 s8). ``fo`` holds one session's rows."""

from __future__ import annotations

import datetime as dt
import math

import pyarrow as pa

from bt.data.quality.config import FoEodChecks
from bt.data.quality.result import CheckResult, Severity, result
from bt.data.quality.sql import rows

DATASET = "fo_eod"
_CONTRACT = "underlying_symbol, instrument_type, expiry_date, strike, option_type"


def q10_contract_terms(fo: pa.Table, day: dt.date) -> CheckResult:
    """Not expired; options have a positive strike; futures have none."""
    bad = rows(
        f"SELECT contract_id, {_CONTRACT}, trade_date FROM fo "
        "WHERE expiry_date < trade_date "
        "OR (instrument_type LIKE 'OPT%' AND (strike IS NULL OR strike <= 0 "
        "OR option_type IS NULL)) "
        "OR (instrument_type LIKE 'FUT%' AND (strike IS NOT NULL OR option_type IS NOT NULL)) "
        "ORDER BY contract_id",
        {"fo": fo},
    )
    return result("Q10", DATASET, day, Severity.BLOCK, bad, fo.num_rows)


def q11_open_interest(fo: pa.Table, previous: pa.Table, day: dt.date) -> CheckResult:
    """``oi(t) - oi(t-1) == oi_change(t)`` for contracts present on both sessions.

    ``previous`` holds the rows of the session before. A contract that is new today has
    no earlier open interest to compare with and is not judged.
    """
    tables = {"fo": fo, "previous": previous}
    joined = (
        f"SELECT t.contract_id, {', '.join('t.' + c.strip() for c in _CONTRACT.split(','))}, "
        "p.oi AS previous_oi, t.oi, t.oi_change, t.oi - p.oi AS observed_change "
        "FROM fo t JOIN previous p USING (contract_id)"
    )
    compared = rows(f"SELECT count(*) AS n FROM ({joined})", tables)[0]["n"]
    bad = rows(
        f"SELECT * FROM ({joined}) WHERE observed_change <> oi_change ORDER BY contract_id",
        tables,
    )
    return result("Q11", DATASET, day, Severity.WARN, bad, compared)


def q12_basis(
    fo: pa.Table,
    day: dt.date,
    config: FoEodChecks,
    *,
    underlying_closes: pa.Table | None = None,
) -> CheckResult:
    """Futures close within 5% (index) or 10% (stock) of the underlying close.

    The underlying close is the file's own ``underlying_price``; where the file has none,
    ``underlying_closes`` (columns ``underlying_symbol``, ``close``) supplies it. Futures
    with neither are counted in the note and not judged.
    """
    closes = underlying_closes or pa.table(
        {"underlying_symbol": pa.array([], pa.string()), "close": pa.array([], pa.float64())}
    )
    tables = {"fo": fo, "closes": closes}
    joined = (
        f"SELECT t.contract_id, {', '.join('t.' + c.strip() for c in _CONTRACT.split(','))}, "
        "t.close, coalesce(CAST(t.underlying_price AS DOUBLE), CAST(c.close AS DOUBLE)) "
        "AS underlying, CASE WHEN t.instrument_type = 'FUTSTK' THEN ? ELSE ? END AS allowed "
        "FROM fo t LEFT JOIN closes c USING (underlying_symbol) "
        "WHERE t.instrument_type LIKE 'FUT%'"
    )
    limits = [config.basis.stock, config.basis.index]
    counts = rows(
        f"SELECT count(underlying) AS judged, count(*) - count(underlying) AS unknown "
        f"FROM ({joined})",
        tables,
        limits,
    )[0]
    bad = rows(
        f"SELECT *, CAST(close AS DOUBLE) / underlying - 1 AS basis FROM ({joined}) "
        "WHERE underlying > 0 AND abs(CAST(close AS DOUBLE) / underlying - 1) > allowed "
        "ORDER BY contract_id",
        tables,
        limits,
    )
    note = f"{counts['unknown']} futures without an underlying close" if counts["unknown"] else None
    return result("Q12", DATASET, day, Severity.WARN, bad, counts["judged"], note)


def q13_parity(fo: pa.Table, day: dt.date, config: FoEodChecks) -> CheckResult:
    """Put-call parity at the money in the near month: ``|C - P - (F - K) * DF| / F``.

    Per underlying: F is the close of the nearest future, K the strike nearest to F that
    has a traded call and a traded put (European, same expiry). DF discounts at the
    configured rate over the days to expiry.
    """
    rule = config.parity
    pairs = rows(
        "WITH fut AS (SELECT underlying_symbol, expiry_date, CAST(close AS DOUBLE) AS f, "
        "row_number() OVER (PARTITION BY underlying_symbol ORDER BY expiry_date) AS rn "
        "FROM fo WHERE instrument_type LIKE 'FUT%' AND expiry_date >= trade_date), "
        "pairs AS (SELECT c.underlying_symbol, c.expiry_date, c.trade_date, "
        "CAST(c.strike AS DOUBLE) AS k, CAST(c.close AS DOUBLE) AS call, "
        "CAST(p.close AS DOUBLE) AS put FROM fo c JOIN fo p "
        "USING (underlying_symbol, expiry_date, strike) "
        "WHERE c.option_type = 'CE' AND p.option_type = 'PE' "
        "AND coalesce(c.contracts, 1) > 0 AND coalesce(p.contracts, 1) > 0), "
        "atm AS (SELECT pairs.*, fut.f, row_number() OVER (PARTITION BY underlying_symbol "
        "ORDER BY abs(k - f), k) AS pick FROM pairs JOIN fut "
        "USING (underlying_symbol, expiry_date) WHERE fut.rn = 1 AND fut.f > 0) "
        "SELECT underlying_symbol, expiry_date, trade_date, k AS strike, call, put, "
        "f AS future FROM atm WHERE pick = 1 ORDER BY underlying_symbol",
        {"fo": fo},
    )
    bad = []
    for pair in pairs:
        years = (pair["expiry_date"] - pair["trade_date"]).days / 365
        discount = math.exp(-rule.annual_rate * years)
        gap = abs(pair["call"] - pair["put"] - (pair["future"] - pair["strike"]) * discount)
        if gap / pair["future"] > rule.tolerance:
            bad.append({**pair, "gap": gap / pair["future"]})
    return result("Q13", DATASET, day, Severity.INFO, bad, len(pairs))
