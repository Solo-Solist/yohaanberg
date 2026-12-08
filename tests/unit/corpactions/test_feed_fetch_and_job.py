from __future__ import annotations

import datetime as dt
import itertools
import random
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import pytest

from bt.common.errors import ConfigError
from bt.common.settings import Settings
from bt.common.timeutil import UTC, FixedClock
from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.feeds import FeedError, fetch_feed_to_raw
from bt.data.connectors.http import HttpxTransport, PoliteClient
from bt.data.store.raw import LocalBackend, LocalCatalog, RawStore
from bt.jobs import ingest_corporate_actions as job
from tests.conftest import CONFIG_DIR
from tests.unit.corpactions.ca_fixtures import (
    GENSOL,
    GENSOL_EX,
    KOTAK_EX,
    KOTAK_OLD_ISIN,
    KOTAK_SPLIT,
    SID_GENSOL,
    MemoryStore,
    doc,
    master_index,
    nse_record,
)
from tests.unit.data.bhavcopy_fixtures import make_isin

NOW = dt.datetime(2026, 12, 8, 13, 0, tzinfo=UTC)
CONFIG = load_sources(CONFIG_DIR)
SPEC = CONFIG.feeds["NSE_CA_API"]
Handler = Callable[[httpx.Request], httpx.Response]
D = dt.date


class Rig:
    def __init__(self, tmp_path: Path, handler: Handler) -> None:
        self.queries: list[dict[str, str]] = []

        def record(request: httpx.Request) -> httpx.Response:
            url = urlsplit(str(request.url))
            if not url.path.endswith(SPEC.path):
                return httpx.Response(200, content=b"<html></html>")  # warm-up page
            self.queries.append({k: v[0] for k, v in parse_qs(url.query).items()})
            return handler(request)

        self.catalog = LocalCatalog(tmp_path)
        self.raw = RawStore(LocalBackend(tmp_path), self.catalog)
        self.client = PoliteClient(
            CONFIG,
            transport_factory=lambda n, c: HttpxTransport(httpx.MockTransport(record)),
            monotonic=lambda: 0.0,
            sleep=lambda s: None,
            rng=random.Random(1),
        )
        self.clock = FixedClock(NOW)

    def outcomes(self) -> list[str]:
        return [e["outcome"] for e in self.catalog.read_fetch_log(NOW.date())]


def test_query_formats_the_window_and_keeps_fixed_params() -> None:
    assert SPEC.query(D(2023, 10, 1), D(2023, 10, 31)) == {
        "index": "equities",
        "from_date": "01-10-2023",
        "to_date": "31-10-2023",
    }


def test_query_rejects_a_reversed_or_too_long_window() -> None:
    with pytest.raises(ValueError, match="before it starts"):
        SPEC.query(D(2023, 10, 2), D(2023, 10, 1))
    start = D(2023, 1, 1)
    SPEC.query(start, start + dt.timedelta(days=SPEC.max_window_days - 1))
    with pytest.raises(ValueError, match="longer than"):
        SPEC.query(start, start + dt.timedelta(days=SPEC.max_window_days))


def test_a_feed_must_name_a_known_host() -> None:
    raw = CONFIG.model_dump()
    raw["feeds"]["NSE_CA_API"]["host"] = "nowhere"
    with pytest.raises(ValueError, match=r"feeds\.NSE_CA_API\.host"):
        SourcesConfig.model_validate(raw)


def test_fetch_stores_the_body_with_the_window_end_as_business_date(tmp_path: Path) -> None:
    body = doc([GENSOL])
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=body))
    document = fetch_feed_to_raw(
        rig.client,
        rig.raw,
        CONFIG,
        feed="NSE_CA_API",
        start=D(2023, 10, 1),
        end=D(2023, 10, 31),
        clock=rig.clock,
    )
    assert document.source == "NSE_CA_API"
    assert document.business_date == D(2023, 10, 31)
    assert document.fetched_at == NOW
    assert rig.raw.read(document) == body
    assert rig.queries == [
        {"index": "equities", "from_date": "01-10-2023", "to_date": "31-10-2023"}
    ]


def test_same_answer_twice_is_one_document_and_a_changed_answer_is_a_second(
    tmp_path: Path,
) -> None:
    bodies = [doc([GENSOL]), doc([GENSOL]), doc([])]
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=bodies.pop(0)))

    def fetch() -> str:
        return fetch_feed_to_raw(
            rig.client,
            rig.raw,
            CONFIG,
            feed="NSE_CA_API",
            start=D(2023, 10, 1),
            end=D(2023, 10, 31),
            clock=rig.clock,
        ).sha256

    first, second, third = fetch(), fetch(), fetch()
    assert first == second
    assert third != first
    assert len(rig.queries) == 3  # a feed is asked every time


@pytest.mark.parametrize(
    ("response", "outcome", "message"),
    [
        (httpx.Response(404), "REJECTED", "HTTP 404"),
        (httpx.Response(200, content=b"<html>Access Denied</html>"), "REJECTED", "not JSON"),
        (httpx.Response(200, content=b"  "), "REJECTED", "not JSON"),
    ],
)
def test_a_bad_answer_is_logged_and_not_stored(
    tmp_path: Path, response: httpx.Response, outcome: str, message: str
) -> None:
    rig = Rig(tmp_path, lambda r: response)
    with pytest.raises(FeedError, match=message):
        fetch_feed_to_raw(
            rig.client,
            rig.raw,
            CONFIG,
            feed="NSE_CA_API",
            start=D(2023, 10, 1),
            end=D(2023, 10, 31),
            clock=rig.clock,
        )
    assert rig.outcomes() == [outcome]
    assert rig.raw.find_by_date("NSE_CA_API", D(2023, 10, 31)) == []


def test_a_transport_failure_is_logged_as_an_error(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    rig = Rig(tmp_path, refuse)
    with pytest.raises(FeedError, match=r"NSE_CA_API 2023-10-01\.\.2023-10-31"):
        fetch_feed_to_raw(
            rig.client,
            rig.raw,
            CONFIG,
            feed="NSE_CA_API",
            start=D(2023, 10, 1),
            end=D(2023, 10, 31),
            clock=rig.clock,
        )
    assert rig.outcomes() == ["ERROR"]


def test_windows_cover_the_range_without_gaps_or_overlap() -> None:
    chunks = list(job.windows(D(2023, 1, 1), D(2023, 12, 31), 90))
    assert chunks[0] == (D(2023, 1, 1), D(2023, 3, 31))
    assert chunks[-1][1] == D(2023, 12, 31)
    assert all((high - low).days < 90 for low, high in chunks)
    assert all(nxt[0] == prev[1] + dt.timedelta(days=1) for prev, nxt in itertools.pairwise(chunks))
    assert list(job.windows(D(2023, 1, 5), D(2023, 1, 5), 90)) == [(D(2023, 1, 5), D(2023, 1, 5))]
    assert list(job.windows(D(2023, 1, 5), D(2023, 1, 4), 90)) == []


def _by_window(request: httpx.Request) -> httpx.Response:
    start = parse_qs(urlsplit(str(request.url)).query)["from_date"][0]
    if start == "01-10-2023":
        unknown = nse_record("NOSUCH", make_isin("INE000X0101"), "Bonus 1:1", D(2023, 10, 20))
        return httpx.Response(200, content=doc([GENSOL, unknown]))
    if start == "30-12-2023":
        return httpx.Response(403)
    return httpx.Response(200, content=doc([]))


def test_run_ingests_each_window_and_commits_after_each(tmp_path: Path) -> None:
    rig = Rig(tmp_path, _by_window)
    store = MemoryStore()
    commits: list[int] = []
    results = job.run(
        rig.client,
        rig.raw,
        store,
        master_index(),
        CONFIG,
        D(2023, 10, 1),
        D(2024, 1, 31),
        clock=rig.clock,
        commit=lambda: commits.append(1),
    )
    assert [(r.start, r.end, r.ok) for r in results] == [
        (D(2023, 10, 1), D(2023, 12, 29), True),
        (D(2023, 12, 30), D(2024, 1, 31), False),
    ]
    assert len(commits) == 2
    first = results[0].report
    assert first is not None
    assert sum(first.misses.values()) == 1  # the unknown security is reported, not stored
    assert "403" in results[1].detail
    (stored,) = store.current(SID_GENSOL)
    assert stored.record.ex_date == GENSOL_EX
    # No broadcast time and first seen years later: knowable from the ex-date open, 09:00 IST.
    assert stored.record.published_at == dt.datetime(2023, 10, 17, 3, 30, tzinfo=UTC)
    assert stored.record.published_basis == "EX_DATE_OPEN"


def test_run_fails_a_window_with_an_unreadable_record(tmp_path: Path) -> None:
    broken = nse_record("KOTAKBANK", KOTAK_OLD_ISIN, KOTAK_SPLIT, KOTAK_EX) | {"exDate": "soon"}
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=doc([GENSOL, broken])))
    results = job.run(
        rig.client, rig.raw, MemoryStore(), master_index(), CONFIG, GENSOL_EX, GENSOL_EX
    )
    (result,) = results
    assert not result.ok
    assert result.quarantined == 1
    assert result.report is not None
    assert len(result.report.inserted) == 1  # the readable record is still ingested


def test_run_fails_a_window_whose_body_is_not_the_feed(tmp_path: Path) -> None:
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=b'{"error": "try later"}'))
    (result,) = job.run(
        rig.client, rig.raw, MemoryStore(), master_index(), CONFIG, GENSOL_EX, GENSOL_EX
    )
    assert not result.ok
    assert result.report is None


def test_main_needs_postgres(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, raw_root=tmp_path, config_dir=CONFIG_DIR)  # type: ignore[call-arg]
    with pytest.raises(ConfigError, match="BT_POSTGRES_DSN"):
        job.main(["--from", "2023-10-01", "--to", "2023-10-31"], settings)
