"""Messages that a job says only once, because its next start finds nothing to do (P4-13)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

from bt.common.timeutil import to_ist
from bt.live.chain import Connection
from bt.live.notifier import Alert, Outcome, Severity


def say_once(
    conn: Connection,
    now: dt.datetime,
    source: str,
    out: Callable[[Alert], object],
    *alerts: Alert,
) -> None:
    """Send them, and with them what did not go out at an earlier start. A message stays in
    ``ops.unsent`` until it is out. As long as one is not, the job counts as broken off
    (``bt/jobs/__main__.py``), so the schedule starts it again."""
    query = """
        INSERT INTO ops.unsent (key, source, severity, title, body, at)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (key) DO UPDATE
          SET (severity, title, body, at) =
              (excluded.severity, excluded.title, excluded.body, excluded.at)
    """
    for alert in alerts:
        conn.execute(query, [alert.key, source, alert.severity, alert.title, alert.body, now])
    conn.commit()
    query = "SELECT key, severity, title, body, at FROM ops.unsent WHERE source = %s ORDER BY at"
    for key, severity, title, body, at in conn.execute(query, [source]).fetchall():
        late = f"\nFrom {to_ist(at):%a %d %b %H:%M}, when it could not be sent." if at < now else ""
        if out(Alert(key, Severity(severity), title, body + late, source)) is not Outcome.FAILED:
            conn.execute("DELETE FROM ops.unsent WHERE key = %s", [key])
    conn.commit()
