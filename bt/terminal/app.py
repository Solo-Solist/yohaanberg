"""The pages and forms of the terminal (spec 11 s7; ticket P4-12).

A page is read in a transaction that cannot write. A form calls the same functions as the
jobs of the command line and then sends the browser back to its page; when something is
wrong, the page comes back with what was typed and says why. Nothing here trades.

There is no login yet (P4-11): the API must be reachable on this machine or the VPN only. A
form is taken only from these pages, so no other web site can send one.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, urlencode, urlsplit

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from jinja2 import Environment, PackageLoader, StrictUndefined
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from bt.common.errors import BTError
from bt.common.logging import get_logger
from bt.common.numbers import crore, grouped, percent
from bt.common.settings import Settings
from bt.common.timeutil import Clock, SystemClock, ist_date, to_ist
from bt.jobs.alarms import Desk, to_trade
from bt.live.broker import Ask, ask_kite
from bt.live.chain import Connection
from bt.live.notifier import Alert, send_alert
from bt.live.ticket_export import kite_baskets, render_html
from bt.live.tickets import Sheet
from bt.terminal import data, text
from bt.terminal.commands import PAGES, parse
from bt.terminal.forms import FORMS, Typed, Unsure
from bt.terminal.views import VIEWS, Context, Query

LARGEST_FILE = 5_000_000
REFRESH = 30  # seconds between two looks for new prices
_ONLY_HERE = (
    "default-src 'none'; script-src 'self'; font-src 'self'; img-src 'self'; "
    "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; "
)
HEADERS = {
    "Content-Security-Policy": _ONLY_HERE + "style-src 'self'",
    "Referrer-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}
log = get_logger(__name__)


def _here_only(name: str | None) -> Callable[[Request], None]:
    """Refuses a page asked for under a name that is not ours (a web site can point its own
    name to this machine), and a form that was not sent from one of these pages."""

    def guard(request: Request) -> None:
        host = request.url.hostname or ""
        known = host in ("localhost", name)
        with suppress(ValueError):
            known = known or bool(ipaddress.ip_address(host))
        if not known:
            raise HTTPException(421, f"the terminal is not called {host}: set BT_TERMINAL_HOST")
        if request.method != "GET":
            origin = urlsplit(request.headers.get("origin", "")).netloc
            if origin != request.headers.get("host"):
                raise HTTPException(403, "this form was not sent from the terminal")

    return guard


async def _typed(request: Request) -> dict[str, str]:
    typed = {}
    async with request.form(max_files=1, max_part_size=LARGEST_FILE) as form:
        for name, value in form.items():
            if isinstance(value, UploadFile):
                content = await value.read(LARGEST_FILE + 1)
                if len(content) > LARGEST_FILE:
                    raise HTTPException(413, "the file is larger than 5 MB")
                typed[name] = content.decode("utf-8-sig", errors="replace")
            else:
                typed[name] = value
    return typed


Filled = Annotated[dict[str, str], Depends(_typed)]


def _refused(error: psycopg.Error) -> BTError:
    return BTError(f"the database refused it: {error.diag.message_primary or error}")


def _templates(static: Path) -> Environment:
    files = sorted(path for path in static.iterdir() if path.is_file())
    version = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:10]
    pages = Environment(
        loader=PackageLoader("bt.terminal"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    pages.filters |= {
        "grouped": grouped,
        "crore": crore,
        "percent": percent,
        "day": text.day,
        "time": text.time,
        "ist_date": ist_date,
        "json": lambda value: json.dumps(value, allow_nan=False),
    }
    pages.globals |= {"pages": PAGES, "version": version}
    return pages


def create_terminal(
    settings: Settings,
    clock: Clock | None = None,
    ask: Ask = ask_kite,
    send: Callable[[Alert, Settings], object] = send_alert,
) -> FastAPI:
    clock = clock or SystemClock()
    desk = Desk.load(settings.config_dir)
    static = Path(__file__).parent / "static"
    pages = _templates(static)
    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(_here_only(settings.terminal_host or None))],
    )
    app.mount("/static", StaticFiles(directory=static))

    def connect(*, read_only: bool) -> Connection:
        if settings.postgres_dsn is None:
            raise HTTPException(503, "BT_POSTGRES_DSN is not set")
        conn = psycopg.connect(str(settings.postgres_dsn), connect_timeout=5)
        conn.read_only = read_only
        conn.execute("SET jit = off")  # it takes 0.6 s to compile a query of 2 ms
        return conn

    def context(conn: Connection, book: str) -> Context:
        if book not in data.books(conn):
            raise HTTPException(404, f"there is no book {book}")
        return Context(
            conn, book, clock.now(), desk, settings, ask, lambda alert: send(alert, settings)
        )

    def plain(name: str, status: int = 200, **values: Any) -> HTMLResponse:
        html = pages.get_template(name).render(**values)
        return HTMLResponse(html, status, HEADERS)

    def show(
        at: Context,
        code: str,
        query: Query,
        *,
        status: int = 200,
        problem: BTError | None = None,
        form: str = "",
        typed: Typed | None = None,
        shown: Mapping[str, Any] | None = None,
    ) -> HTMLResponse:
        """``form``: the one that was sent, with what was ``typed`` in it when there is a
        ``problem``."""
        content = VIEWS[code](at, query) | dict(shown or {})
        kept = {name: value for name, value in query.items() if name in ("session", "sheet")}
        now = to_ist(at.now)
        busy = desk.calendar.is_session(at.day) and 8 <= now.hour < 18
        return plain(
            f"{code.lower()}.html",
            status,
            at=at,
            book=at.book,
            books=data.books(at.conn),
            page=PAGES[code],
            address=f"/{quote(at.book)}/{code}" + (f"?{urlencode(kept)}" if kept else ""),
            refresh=REFRESH if busy and shown is None else 0,
            now=now,
            seen=at.seen,
            stops=at.stops,
            query=query,
            problem=problem,
            unsure=isinstance(problem, Unsure),
            form=form,
            typed=typed or {},
            **content,
        )

    @app.get("/")
    def start() -> Response:
        with connect(read_only=True) as conn:
            found = data.books(conn)
        return RedirectResponse(f"/{quote(found[0])}/TODAY" if found else "/new", 303)

    @app.get("/new")
    def new() -> Response:
        return plain("new.html", problem=None, typed={})

    @app.post("/new")
    def begin(typed: Filled) -> Response:
        """The first money of a new book."""
        try:
            with connect(read_only=False) as conn:
                name = text.words(typed.get("book", ""), "the name of the book").upper()
                if not name.isalnum():
                    raise text.InputError("the name of a book has letters and digits only")
                if name in data.books(conn):
                    raise text.InputError(f"there is a book {name} already")
                at = Context(conn, name, clock.now(), desk, settings, ask, lambda _: None)
                FORMS["PNL", "money"](at, {**typed, "kind": "in", "written": "0"})
        except (psycopg.IntegrityError, psycopg.DataError) as error:
            return plain("new.html", 422, problem=_refused(error), typed=typed)
        except BTError as problem:
            return plain("new.html", 422, problem=problem, typed=typed)
        return RedirectResponse(f"/{quote(name)}/POS", 303)

    @app.get("/go")
    def go(q: str = "", book: str = "") -> Response:
        with connect(read_only=True) as conn:
            found = data.books(conn)
            if not found:
                return RedirectResponse("/", 303)
            book = book if book in found else found[0]
            try:
                book, page, query = parse(q, found, book, ist_date(clock.now()))
            except BTError as problem:
                return show(context(conn, book), "HELP", {}, status=404, problem=problem)
        return RedirectResponse(
            f"/{quote(book)}/{page.code}" + (f"?{urlencode(query)}" if query else ""), 303
        )

    @app.get("/{book}/TKT/sheet")
    def sheet(book: str, request: Request) -> HTMLResponse:
        """As it was given out, to print."""
        with connect(read_only=True) as conn:
            found = VIEWS["TKT"](context(conn, book), request.query_params)["found"]
        if found is None:
            raise HTTPException(404, "there are no tickets for that day")
        policy = _ONLY_HERE + "style-src 'unsafe-inline'"
        html = render_html(book, found.number, found.sheet)
        return HTMLResponse(html, headers=HEADERS | {"Content-Security-Policy": policy})

    def basket(sheet: Sheet, name: str, number: int) -> Response:
        baskets = kite_baskets(sheet)
        if not 1 <= number <= len(baskets):
            raise HTTPException(404, "there is nothing to place")
        name = f"{name}-{number}.json"
        return Response(
            baskets[number - 1],
            media_type="application/json",
            headers=HEADERS | {"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/{book}/TKT/basket/{number}")
    def ticket_basket(book: str, number: int, request: Request) -> Response:
        """What is left of the open tickets, for Kite web."""
        with connect(read_only=True) as conn:
            at = context(conn, book)
            shown = VIEWS["TKT"](at, request.query_params)
        if shown["found"] is None:
            raise HTTPException(404, "there are no tickets for that day")
        name = f"{book}-{shown['session']:%Y%m%d}-{shown['found'].number}-{to_ist(at.now):%H%M}"
        return basket(shown["to_place"], name, number)

    @app.get("/{book}/RISK/basket/{number}")
    def risk_basket(book: str, number: int, everything: bool = False) -> Response:
        """What is left to cut or close the book, at the prices of this moment."""
        with connect(read_only=True) as conn:
            at = context(conn, book)
            way = to_trade(conn, book, at.now, ask, desk, close_all=everything)
        name = f"{book}-{'close' if everything else 'cut'}-{to_ist(at.now):%H%M}"
        return basket(way, name, number)

    @app.get("/{book}/{code}")
    def page(book: str, code: str, request: Request) -> Response:
        if code not in PAGES:
            raise HTTPException(404, f"there is no page {code}")
        with connect(read_only=True) as conn:
            at = context(conn, book)
            if at.paper and not PAGES[code].paper:
                return RedirectResponse(f"/{quote(book)}/TGT", 303)
            try:
                return show(at, code, request.query_params)
            except text.InputError as problem:
                return show(at, "HELP", {}, status=404, problem=problem)

    @app.post("/{book}/{code}/{form}")
    def post(book: str, code: str, form: str, typed: Filled) -> Response:
        if (code, form) not in FORMS:
            raise HTTPException(404, f"there is no form {form} on {code}")
        problem: BTError
        try:
            with connect(read_only=False) as conn:
                answer = FORMS[code, form](context(conn, book), typed)
        except BTError as error:
            problem = error
        except (psycopg.IntegrityError, psycopg.DataError) as error:
            problem = _refused(error)
        else:
            if answer.shown is None:
                return RedirectResponse(f"/{quote(book)}/{code}?{urlencode(answer.query)}", 303)
            with connect(read_only=True) as conn:
                return show(context(conn, book), code, typed, form=form, shown=answer.shown)
        with connect(read_only=True) as conn:
            return show(
                context(conn, book), code, typed, status=422, problem=problem, form=form,
                typed=typed,
            )  # fmt: skip

    @app.exception_handler(StarletteHTTPException)
    async def refused(_: Request, error: StarletteHTTPException) -> Response:
        return plain("error.html", error.status_code, said=error.detail)

    @app.exception_handler(BTError)
    async def failed(_: Request, error: BTError) -> Response:
        return plain("error.html", 502, said=str(error))

    @app.exception_handler(Exception)
    async def broken(_: Request, error: Exception) -> Response:
        # Starlette raises it again after the answer, so it is in the log.
        return plain("error.html", 500, said=f"the terminal has a fault, {type(error).__name__}")

    @app.exception_handler(psycopg.OperationalError)
    async def no_database(_: Request, error: psycopg.OperationalError) -> Response:
        # The text of the driver can contain the address and the user of the database.
        log.warning("terminal_database", error_type=type(error).__name__)
        return plain("error.html", 503, said="the database does not answer")

    return app
