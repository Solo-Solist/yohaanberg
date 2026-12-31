"""A page of the terminal as the trader sees it: texts, rows of tables, links and forms. A
minus is a hyphen here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser

VOID = {"input", "link", "meta"}
INLINE = {"a", "b", "code", "kbd", "small", "span", "time"}
UNSEEN = {"datalist", "script", "style", "title"}


@dataclass
class Form:
    action: str
    fields: dict[str, str] = field(default_factory=dict)
    buttons: dict[str, dict[str, str]] = field(default_factory=dict)  # text: what it adds


class Page(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.text = ""
        self.title = ""
        self.said: list[str] = []  # problems, notices and stops
        self.rows: list[list[str]] = []  # of all tables
        self.links: dict[str, str] = {}
        self.forms: list[Form] = []
        self.chosen: str | None = None  # the ticket that is open for typing
        self.charts: list[str] = []
        self.address = ""  # where the browser looks for new prices
        self.refresh = 0  # and after how many seconds, or never
        self._open: list[tuple[str, list[str], Callable[[str], None]]] = []
        self._form: Form | None = None
        self._named: dict[str, Form] = {}
        self._select = ""
        self.feed(html)
        self.close()
        assert self._open == []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        given = {name: value or "" for name, value in attrs}
        classes = set(given.get("class", "").split())
        use: Callable[[str], None] = lambda _: None  # noqa: E731
        form = self._form
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            use = self.rows[-1].append
        elif tag == "a":

            def use(text: str) -> None:
                self.links[text] = given["href"]

        elif tag == "form" and given.get("method") == "post":
            self._form = Form(given["action"])
            self.forms.append(self._form)
            self._named[given.get("id", "")] = self._form
        elif tag == "button":
            to = self._named[given["form"]] if "form" in given else form
            adds = {given["name"]: given["value"]} if "name" in given else {}

            def use(text: str) -> None:
                if to:
                    to.buttons[text] = adds

        elif tag == "input" and form and given.get("type") != "file":
            form.fields[given["name"]] = given.get("value", "")
        elif tag == "select":
            self._select = given["name"]
        elif tag == "option" and form and self._select:
            if "selected" in given or self._select not in form.fields:
                form.fields[self._select] = given["value"]
        elif tag == "tbody" and "now" in classes:
            self.chosen = given["id"]
        elif tag == "body":
            self.address = given.get("data-address", "")
            self.refresh = int(given.get("data-refresh", "0"))

            def use(text: str) -> None:
                self.text = text

        elif tag == "title":

            def use(text: str) -> None:
                self.title = text

        elif "data-chart" in given:
            self.charts.append(given["data-chart"])
        elif {"problem", "notice", "stop"} & classes:
            use = self.said.append
        if tag not in VOID:
            self._open.append((tag, [], use))

    def handle_endtag(self, tag: str) -> None:
        name, text, use = self._open.pop()
        assert name == tag, f"<{name}> is closed by </{tag}>"
        use(" ".join("".join(text).split()))
        if tag not in INLINE:
            for _, around, _ in self._open:
                around.append(" ")
        if tag == "form":
            self._form = None
        elif tag == "select":
            self._select = ""

    def handle_data(self, data: str) -> None:
        unseen = any(tag in UNSEEN for tag, _, _ in self._open)
        for tag, text, _ in self._open:
            if not unseen or tag == "title":
                text.append(data.replace("\N{MINUS SIGN}", "-"))

    def form(self, action: str, **fields: str) -> Form:
        """The one that is sent to ``action`` and has ``fields``."""
        [found] = [
            form
            for form in self.forms
            if form.action.endswith(action) and fields.items() <= form.fields.items()
        ]
        return found

    def row(self, *start: str) -> list[str]:
        """The one that has ``start`` among its cells, in this order."""
        [found] = [
            row for row in self.rows
            if any(row[i : i + len(start)] == [*start] for i in range(len(row)))
        ]  # fmt: skip
        return found
