"""Turn an exchange's free-text corporate-action subject into typed terms (spec 02 s6.2).

``"Bonus 2:1"`` becomes ``BONUS`` with ``ratio_new=2, ratio_old=1``. One subject can hold
several actions (``"Annual General Meeting/Dividend - Rs 3 Per Share"``); each becomes its
own :class:`ParsedAction`, except that several dividends in one subject are summed into one
cash amount, as the spec requires.

Nothing is guessed. Text that names a price-affecting action without the numbers needed,
text that is not recognised, and every demerger, merger, capital reduction and scheme of
arrangement come back with ``needs_review=True``; the ingest stores them as
``pending_review`` and no factor is applied until an analyst fills them in.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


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
_CONSOLIDATION_WORD = re.compile(r"consolidation", re.IGNORECASE)
_TWO_AMOUNTS = re.compile(_AMOUNT + r".*?" + _AMOUNT, re.IGNORECASE)
_BONUS = re.compile(r"bonus", re.IGNORECASE)
_RIGHTS = re.compile(r"\brights?\b", re.IGNORECASE)
_PREMIUM = re.compile(r"premium\s*(?:of\s*)?" + _AMOUNT, re.IGNORECASE)
_PRICE = re.compile(r"(?:price|@)\s*(?:of\s*)?" + _AMOUNT, re.IGNORECASE)
_DIVIDEND = re.compile(r"dividend", re.IGNORECASE)
_SPECIAL = re.compile(r"special", re.IGNORECASE)
_AMOUNT_RE = re.compile(_AMOUNT, re.IGNORECASE)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_RATIO_RE = re.compile(_RATIO)
_REVIEW_TYPES: tuple[tuple[re.Pattern[str], CaType], ...] = (
    (re.compile(r"de-?merger|spin[\s-]?off|hive[\s-]?off", re.IGNORECASE), CaType.DEMERGER),
    (re.compile(r"amalgamation|merger", re.IGNORECASE), CaType.MERGER),
    (re.compile(r"capital\s+reduction|reduction\s+of\s+capital", re.IGNORECASE),
     CaType.CAPITAL_REDUCTION),
    (re.compile(r"scheme\s+of\s+arrangement", re.IGNORECASE), CaType.OTHER),
)  # fmt: skip
_PLAIN_TYPES: tuple[tuple[re.Pattern[str], CaType], ...] = (
    (re.compile(r"buy\s*-?\s*back", re.IGNORECASE), CaType.BUYBACK),
    (re.compile(r"interest", re.IGNORECASE), CaType.INTEREST),
    (re.compile(r"redemption", re.IGNORECASE), CaType.REDEMPTION),
    (re.compile(r"general\s+meeting|\ba\.?g\.?m\b|\be\.?g\.?m\b|book\s+closure|postal\s+ballot",
                re.IGNORECASE), CaType.OTHER),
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
    amount = _AMOUNT_RE.search(segment)
    if amount is not None:
        return ParsedAction(ca_type, cash_per_share=_decimal(amount.group(1)))
    percent = _PERCENT.search(segment)
    if percent is not None:
        # Older records quote a percentage of the face value.
        if face_value is None:
            return ParsedAction(
                ca_type, needs_review=True, note=f"{percent.group(1)}% of an unknown face value"
            )
        cash = face_value * _decimal(percent.group(1)) / 100
        return ParsedAction(ca_type, cash_per_share=cash, note=f"{percent.group(1)}% of face")
    return ParsedAction(ca_type, needs_review=True, note="dividend amount not found")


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
    if any(a.needs_review or a.cash_per_share is None for a in dividends):
        merged = ParsedAction(ca_type, needs_review=True, note="a dividend amount is missing")
    else:
        total = sum((a.cash_per_share for a in dividends if a.cash_per_share), Decimal(0))
        merged = ParsedAction(
            ca_type, cash_per_share=total, note=f"sum of {len(dividends)} dividends"
        )
    return [*rest, merged]


def parse_subject(subject: str, *, face_value: Decimal | None = None) -> tuple[ParsedAction, ...]:
    """Every action named in ``subject``. ``face_value`` is the record's current face value."""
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
