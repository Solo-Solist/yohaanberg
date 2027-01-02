"""Turn an exchange's free-text corporate-action subject into typed terms (spec 02 s6.2).

``"Bonus 2:1"`` becomes ``BONUS`` with ``ratio_new=2, ratio_old=1``. One subject can hold
several actions (``"Annual General Meeting/Dividend - Rs 3 Per Share"``); each becomes its
own :class:`ParsedAction`, except that several dividends in one subject are summed into one
cash amount, as the spec requires.

Nothing is guessed. Text that names a price-affecting action without the numbers needed,
text that is not recognised, and every demerger, merger, capital reduction and scheme of
arrangement come back with ``needs_review=True``; the ingest stores them as
``pending_review`` and no factor is applied until an analyst fills them in.

A dividend whose amount is not given, or not clear, is kept without one: it moves nothing, and
the check of the prices (``bt.data.adjust.factor_fill``) finds the few that mattered.

NSE's daily file has 25 characters for all of it, so its words are cut short and run together:
``AGM/DIV-FIN-RS3+SPLRS 2.5``, ``FVSPLT FRM RS 10 TO RE 1``, ``RIGHTS 10:121@PRM RS 38``. Such a
text is read word by word, and only when every word of it is known.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import NamedTuple


class CaType(enum.StrEnum):
    """``ref.ca_type`` (spec 02 s5.1)."""

    SPLIT = "SPLIT"
    CONSOLIDATION = "CONSOLIDATION"
    BONUS = "BONUS"
    RIGHTS = "RIGHTS"
    DIVIDEND = "DIVIDEND"
    SPECIAL_DIVIDEND = "SPECIAL_DIVIDEND"
    DEMERGER = "DEMERGER"
    MERGER = "MERGER"
    BUYBACK = "BUYBACK"
    CAPITAL_REDUCTION = "CAPITAL_REDUCTION"
    ISIN_CHANGE = "ISIN_CHANGE"
    SYMBOL_CHANGE = "SYMBOL_CHANGE"
    NAME_CHANGE = "NAME_CHANGE"
    SERIES_CHANGE = "SERIES_CHANGE"
    DELISTING = "DELISTING"
    SUSPENSION = "SUSPENSION"
    REVOCATION = "REVOCATION"
    INTEREST = "INTEREST"
    REDEMPTION = "REDEMPTION"
    OTHER = "OTHER"


@dataclass(frozen=True, slots=True)
class ParsedAction:
    ca_type: CaType
    ratio_new: Decimal | None = None  # bonus x:y -> x; rights x:y -> x
    ratio_old: Decimal | None = None  # bonus x:y -> y
    fv_old: Decimal | None = None
    fv_new: Decimal | None = None
    cash_per_share: Decimal | None = None  # INR
    rights_price: Decimal | None = None  # INR, issue price including premium
    needs_review: bool = False
    note: str = ""


_AMOUNT = r"(?:\b(?:rs|re|inr)|₹)\.?\s*-?\s*(\d+(?:\.\d+)?)"
_RATIO = r"(\d+)\s*:\s*(\d+)"
_UNRECOGNISED = "subject not recognised"
_SPLIT_WORD = re.compile(r"sub-?\s*division|split", re.IGNORECASE)
_CONSOLIDATION_WORD = re.compile(r"consol", re.IGNORECASE)
_TWO_AMOUNTS = re.compile(_AMOUNT + r".*?" + _AMOUNT, re.IGNORECASE)
_BONUS = re.compile(r"bonus", re.IGNORECASE)
_RIGHTS = re.compile(r"\brights?\b", re.IGNORECASE)
_PREMIUM = re.compile(r"premium\s*(?:of\s*)?" + _AMOUNT, re.IGNORECASE)
_PRICE = re.compile(r"(?:price|@)\s*(?:of\s*)?" + _AMOUNT, re.IGNORECASE)
_DIVIDEND = re.compile(r"dividend|\bdiv(?!is|es)", re.IGNORECASE)
_SPECIAL = re.compile(r"special", re.IGNORECASE)
_AMOUNT_RE = re.compile(_AMOUNT, re.IGNORECASE)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_RATIO_RE = re.compile(_RATIO)
_REVIEW_TYPES: tuple[tuple[re.Pattern[str], CaType], ...] = (
    (re.compile(r"de-?merger|spin[\s-]?off|hive[\s-]?off", re.IGNORECASE), CaType.DEMERGER),
    (re.compile(r"amalgamation|merger", re.IGNORECASE), CaType.MERGER),
    (re.compile(r"\bcap(ital)?\s+red|reduction\s+of\s+(share\s+)?cap", re.IGNORECASE),
     CaType.CAPITAL_REDUCTION),
    (re.compile(r"scheme\s+of\s+arrangement", re.IGNORECASE), CaType.OTHER),
)  # fmt: skip
_PLAIN_TYPES: tuple[tuple[re.Pattern[str], CaType], ...] = (
    (re.compile(r"buy\s*-?\s*back", re.IGNORECASE), CaType.BUYBACK),
    (re.compile(r"interest", re.IGNORECASE), CaType.INTEREST),
    (re.compile(r"redemption", re.IGNORECASE), CaType.REDEMPTION),
    (re.compile(r"general\s+meeting|\ba\.?g\.?m\b|\be\.?g\.?m\b|book\s+closure|postal\s+ballot"
                r"|\bannual\s+bc\b|corporate\s+purpose", re.IGNORECASE), CaType.OTHER),
)  # fmt: skip
# "/" and "and" separate actions; "Rs 10/-" is an amount, not a separator.
_RUPEE_SLASH = re.compile(r"/\s*-")
_SEPARATOR = re.compile(r"\s*/\s*|\s+and\s+|\s*&\s*|\s*;\s*", re.IGNORECASE)


def _decimal(text: str) -> Decimal:
    try:
        return Decimal(text)
    except InvalidOperation:  # pragma: no cover - the regexes only capture digits
        raise ValueError(text) from None


def _split_like(segment: str, consolidation_word: bool) -> ParsedAction:
    amounts = _TWO_AMOUNTS.search(segment)
    default = CaType.CONSOLIDATION if consolidation_word else CaType.SPLIT
    if amounts is None:
        return ParsedAction(default, needs_review=True, note="face values not found")
    fv_old, fv_new = _decimal(amounts.group(1)), _decimal(amounts.group(2))
    if fv_old <= 0 or fv_new <= 0 or fv_old == fv_new:
        return ParsedAction(
            default, fv_old=fv_old, fv_new=fv_new, needs_review=True, note="face values unusable"
        )
    ca_type = CaType.SPLIT if fv_new < fv_old else CaType.CONSOLIDATION
    return ParsedAction(ca_type, fv_old=fv_old, fv_new=fv_new)


def _bonus(segment: str) -> ParsedAction:
    ratio = _RATIO_RE.search(segment)
    if ratio is None:
        return ParsedAction(CaType.BONUS, needs_review=True, note="bonus ratio not found")
    new, old = _decimal(ratio.group(1)), _decimal(ratio.group(2))
    if new <= 0 or old <= 0:
        return ParsedAction(CaType.BONUS, needs_review=True, note="bonus ratio unusable")
    return ParsedAction(CaType.BONUS, ratio_new=new, ratio_old=old)


def _rights(segment: str, face_value: Decimal | None) -> ParsedAction:
    ratio = _RATIO_RE.search(segment)
    if ratio is None:
        return ParsedAction(CaType.RIGHTS, needs_review=True, note="rights ratio not found")
    new, old = _decimal(ratio.group(1)), _decimal(ratio.group(2))
    if new <= 0 or old <= 0:
        return ParsedAction(CaType.RIGHTS, needs_review=True, note="rights ratio unusable")
    premium = _PREMIUM.search(segment)
    if premium is not None:
        if face_value is None:
            return ParsedAction(
                CaType.RIGHTS,
                ratio_new=new,
                ratio_old=old,
                needs_review=True,
                note=f"premium {premium.group(1)} quoted but face value unknown",
            )
        price = face_value + _decimal(premium.group(1))
        return ParsedAction(CaType.RIGHTS, ratio_new=new, ratio_old=old, rights_price=price)
    quoted = _PRICE.search(segment)
    if quoted is None:
        return ParsedAction(
            CaType.RIGHTS,
            ratio_new=new,
            ratio_old=old,
            needs_review=True,
            note="rights price not found",
        )
    return ParsedAction(
        CaType.RIGHTS, ratio_new=new, ratio_old=old, rights_price=_decimal(quoted.group(1))
    )


def _dividend(segment: str, face_value: Decimal | None) -> ParsedAction:
    ca_type = CaType.SPECIAL_DIVIDEND if _SPECIAL.search(segment) else CaType.DIVIDEND
    amounts = _AMOUNT_RE.findall(segment)
    if len(amounts) == 1:
        return ParsedAction(ca_type, cash_per_share=_decimal(amounts[0]))
    percent = _PERCENT.search(segment)
    if amounts or percent is None:
        return ParsedAction(ca_type, note=f"{len(amounts) or 'no'} amounts")
    # Older records quote a percentage of the face value.
    share = f"{percent.group(1)}% of"
    if face_value is None:
        return ParsedAction(ca_type, note=f"{share} an unknown face value")
    cash = face_value * _decimal(percent.group(1)) / 100
    return ParsedAction(ca_type, cash_per_share=cash, note=f"{share} face")


def _one(segment: str, face_value: Decimal | None) -> ParsedAction:
    consolidation = bool(_CONSOLIDATION_WORD.search(segment))
    if _SPLIT_WORD.search(segment) or consolidation:
        return _split_like(segment, consolidation)
    if _BONUS.search(segment):
        return _bonus(segment)
    if _RIGHTS.search(segment):
        return _rights(segment, face_value)
    if _DIVIDEND.search(segment):
        return _dividend(segment, face_value)
    for pattern, ca_type in _REVIEW_TYPES:
        if pattern.search(segment):
            return ParsedAction(ca_type, needs_review=True, note="terms set by an analyst")
    for pattern, ca_type in _PLAIN_TYPES:
        if pattern.search(segment):
            return ParsedAction(ca_type)
    return ParsedAction(CaType.OTHER, needs_review=True, note=_UNRECOGNISED)


def _merge_dividends(actions: list[ParsedAction]) -> list[ParsedAction]:
    """Several dividends in one subject are one cash amount (spec 02 s6.2)."""
    dividends = [a for a in actions if a.ca_type in (CaType.DIVIDEND, CaType.SPECIAL_DIVIDEND)]
    if len(dividends) < 2:
        return actions
    rest = [a for a in actions if a not in dividends]
    all_special = all(a.ca_type is CaType.SPECIAL_DIVIDEND for a in dividends)
    ca_type = CaType.SPECIAL_DIVIDEND if all_special else CaType.DIVIDEND
    if any(a.cash_per_share is None for a in dividends):
        merged = ParsedAction(ca_type, note="a dividend amount is missing")
    else:
        total = sum((a.cash_per_share for a in dividends if a.cash_per_share), Decimal(0))
        merged = ParsedAction(
            ca_type, cash_per_share=total, note=f"sum of {len(dividends)} dividends"
        )
    return [*rest, merged]


# ------------------------------------------------------------- the words of the daily file

WIDTH = 25  # characters
_WORD = re.compile(
    r"(?P<split>FV ?SPLI?T)|(?P<bonus>BONUS)|(?P<rights>RIGHTS?)"
    r"|(?P<from>FRO?M)|(?P<to>TO)|(?P<premium>PREMIUM|PRM)|(?P<meeting>[AE]GM)"
    r"|(?P<special>SPECIAL|SPL|SP(?=DI?V))|(?P<dividend>DIVIDEND|DI?V)"
    r"|(?P<which>INTERIM|INT|FINAL|FIN|\d(?:ST|ND|RD|TH))"
    r"|(?P<ratio>\d+ ?: ?\d+)"
    r"|(?P<amount>(?:(?P<rupees>R[SE])(?P<dot>\.?)[- ]*)?(?P<number>\d+(?:\.\d+)?|\.\d+)(?:/ ?-)?)"
    r"|(?P<unit>P[ER]{0,2} ?(?:EQ )?(?:S[HARE]{0,4})?)"
    r"|(?P<plus>[/+&])|(?P<joint>[-.@ ])"
)
_CASH = frozenset({"dividend", "special"})
_LONG = frozenset({"split", "bonus", "rights", "from", "to", "premium"})


class _Word(NamedTuple):
    kind: str
    text: str
    whole: bool = True  # else it may go on where the column ends


def _words(subject: str) -> list[_Word]:
    """Nothing when one of them is not known."""
    text, at, words = subject.upper(), 0, []
    while at < len(text):
        found = _WORD.match(text, at)
        if found is None or found.lastgroup is None:
            return []
        at, word = found.end(), _Word(found.lastgroup, found.group(), found.lastgroup != "ratio")
        if word.kind == "amount":
            number, one = found["number"], found["rupees"] == "RE"
            if one and found["dot"] and number.isdigit() and int(number) > 1:
                number = f"0.{number}"  # "RE.50" is half a rupee, "RS.50" are fifty
            word = _Word("amount", f"Rs {number}", one or "." in number)
        words.append(word)
    return words


def _cash(words: list[_Word], whole: bool) -> ParsedAction:
    """``DIV-FIN RS.13+SPL RS.7.50`` names two dividends, ``DIV/SPDV RE 0.75 RE 0.75`` as well."""
    names: list[set[str]] = []
    amounts: list[Decimal] = []
    fresh = True
    for word in words:
        if word.kind in _CASH or word.kind == "which":
            if fresh:
                names.append(set())
            names[-1].add(word.kind)
        elif word.kind == "amount":
            amounts.append(_decimal(word.text.removeprefix("Rs ")))
        if word.kind != "joint":
            fresh = word.kind not in _CASH and word.kind != "which"
    names = [name for name in names if name & _CASH]
    ca_type = (
        CaType.SPECIAL_DIVIDEND if all("special" in name for name in names) else CaType.DIVIDEND
    )
    if len(amounts) != len(names):
        return ParsedAction(ca_type, note=f"{len(amounts) or 'no'} amounts, {len(names)} dividends")
    note = f"sum of {len(names)} dividends" if len(names) > 1 else ""
    if not whole:
        note = "the last amount may be cut off"
    return ParsedAction(ca_type, cash_per_share=sum(amounts, Decimal(0)), note=note)


def _short(subject: str, face_value: Decimal | None) -> ParsedAction | None:
    """``None`` when it is not in these words or names more than one kind of action."""
    words = _words(subject)
    about = {word.kind for word in words} & {"split", "bonus", "rights", *_CASH}
    if not about:
        return None
    whole = len(subject) != WIDTH or words[-1].whole
    if about <= _CASH:
        return _cash(words, whole)
    if len(about) > 1:
        return None
    # In long words, as the patterns above want them.
    text = " ".join(word.kind if word.kind in _LONG else word.text for word in words)
    if about == {"split"}:
        action = _split_like(text, consolidation_word=False)
        # "FRM RS 10 TO RS 2" cannot go on: there is no split from 10 to 20.
        whole = whole or action.fv_new is None or action.fv_new * 10 >= (action.fv_old or 0)
    else:
        action = _bonus(text) if about == {"bonus"} else _rights(text, face_value)
    if whole:
        return action
    return replace(action, needs_review=True, note="the last number may be cut off")


def parse_subject(subject: str, *, face_value: Decimal | None = None) -> tuple[ParsedAction, ...]:
    """Every action named in ``subject``. ``face_value`` is the record's current face value."""
    short = _short(subject.strip(), face_value)
    if short is not None:
        return (short,)
    text = _RUPEE_SLASH.sub(" ", subject).strip()
    if not text:
        return (ParsedAction(CaType.OTHER, needs_review=True, note="empty subject"),)
    segments = [part.strip() for part in _SEPARATOR.split(text) if part.strip()]
    parsed = [(segment, _one(segment, face_value)) for segment in segments]
    known = [action for _, action in parsed if action.note != _UNRECOGNISED]
    if not known:
        # No part reads on its own: read the text as one action.
        return (_one(text, face_value),)
    actions = _merge_dividends(known)
    # A meeting or book closure next to a real action is not worth a row of its own.
    real = [a for a in actions if a.ca_type is not CaType.OTHER or a.needs_review] or actions
    unknown = [segment for segment, action in parsed if action.note == _UNRECOGNISED]
    if unknown:
        note = "part of the subject not recognised: " + " | ".join(unknown)
        real.append(ParsedAction(CaType.OTHER, needs_review=True, note=note))
    unique: list[ParsedAction] = []
    for action in real:
        if action not in unique:
            unique.append(action)
    return tuple(unique)
