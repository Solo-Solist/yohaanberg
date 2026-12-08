"""P1-09: corporate-action subject parsing (spec 02 s6.2)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from bt.data.corpactions.subject import CaType, ParsedAction, parse_subject

D = Decimal


def one(subject: str, face_value: str | None = None) -> ParsedAction:
    actions = parse_subject(subject, face_value=D(face_value) if face_value else None)
    assert len(actions) == 1, actions
    return actions[0]


# --- bonus -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "new", "old"),
    [
        ("Bonus 2:1", 2, 1),  # GENSOL, ex 2023-10-17 (NSE record quoted in spec 02 s3.3)
        ("Bonus 1:1", 1, 1),
        ("BONUS 3 : 5", 3, 5),
        ("Bonus issue 1:1", 1, 1),  # BSE wording
        ("Bonus Issue 1:150", 1, 150),
    ],
)
def test_bonus(subject: str, new: int, old: int) -> None:
    action = one(subject)
    assert (action.ca_type, action.ratio_new, action.ratio_old) == (CaType.BONUS, D(new), D(old))
    assert not action.needs_review


def test_bonus_without_a_ratio_needs_review() -> None:
    action = one("Bonus")
    assert action.ca_type is CaType.BONUS
    assert action.needs_review


# --- split and consolidation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "old", "new", "ca_type"),
    [
        (
            "Face Value Split (Sub-Division) - From Rs 5/- Per Share To Re 1/- Per Share",
            "5", "1", CaType.SPLIT,
        ),
        (
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share",
            "10", "2", CaType.SPLIT,
        ),
        ("Stock  Split From Rs.5/- to Rs.2/-", "5", "2", CaType.SPLIT),  # BSE wording
        ("Sub Division From Rs.10 To Re.1", "10", "1", CaType.SPLIT),
        ("Subdivision from Rs 2 to Re 0.50", "2", "0.50", CaType.SPLIT),
        (
            "Consolidation - From Re 1/- Per Share To Rs 10/- Per Share",
            "1", "10", CaType.CONSOLIDATION,
        ),
        # The face values decide, whatever word the exchange used.
        ("Face Value Split - From Re 1/- Per Share To Rs 10/- Per Share", "1", "10",
         CaType.CONSOLIDATION),
    ],
)  # fmt: skip
def test_split_and_consolidation(subject: str, old: str, new: str, ca_type: CaType) -> None:
    action = one(subject)
    assert (action.ca_type, action.fv_old, action.fv_new) == (ca_type, D(old), D(new))
    assert not action.needs_review


@pytest.mark.parametrize(
    "subject", ["Face Value Split", "Consolidation of Shares", "Split From Rs 10/- To Rs 10/-"]
)
def test_split_without_usable_face_values_needs_review(subject: str) -> None:
    action = one(subject)
    assert action.ca_type in (CaType.SPLIT, CaType.CONSOLIDATION)
    assert action.needs_review


# --- dividends -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "cash", "ca_type"),
    [
        ("Interim Dividend - Rs 5 Per Share", "5", CaType.DIVIDEND),
        ("Dividend - Rs 2.50 Per Share", "2.50", CaType.DIVIDEND),
        ("Final Dividend - Re 0.50 Per Share", "0.50", CaType.DIVIDEND),
        ("Interim Dividend - Rs. - 18.0000", "18.0000", CaType.DIVIDEND),  # BSE wording
        ("Special Dividend - Rs 100 Per Share", "100", CaType.SPECIAL_DIVIDEND),
        ("Dividend Rs.3/- Per Share", "3", CaType.DIVIDEND),
    ],
)
def test_dividend(subject: str, cash: str, ca_type: CaType) -> None:
    action = one(subject)
    assert (action.ca_type, action.cash_per_share) == (ca_type, D(cash))
    assert not action.needs_review


def test_several_dividends_in_one_subject_are_summed() -> None:
    action = one("Final Dividend - Rs 8 Per Share / Special Dividend - Rs 2 Per Share")
    assert (action.ca_type, action.cash_per_share) == (CaType.DIVIDEND, D(10))
    assert action.note == "sum of 2 dividends"
    special = one("Special Dividend - Rs 5 Per Share And Special Dividend - Rs 7 Per Share")
    assert (special.ca_type, special.cash_per_share) == (CaType.SPECIAL_DIVIDEND, D(12))


def test_percent_dividend_uses_the_face_value() -> None:
    action = one("Dividend - 35%", face_value="10")
    assert (action.ca_type, action.cash_per_share) == (CaType.DIVIDEND, D("3.5"))
    unknown = one("Dividend - 35%")
    assert unknown.needs_review
    assert unknown.cash_per_share is None


def test_dividend_without_an_amount_needs_review() -> None:
    assert one("Dividend").needs_review
    assert one("Interim Dividend - Rs 2 Per Share / Final Dividend").needs_review


def test_meeting_next_to_a_dividend_is_dropped() -> None:
    action = one("Annual General Meeting/Dividend - Rs 3 Per Share")
    assert (action.ca_type, action.cash_per_share) == (CaType.DIVIDEND, D(3))


# --- rights ----------------------------------------------------------------------------


def test_rights_with_premium_adds_the_face_value() -> None:
    action = one("Rights 1:10 @ Premium Rs 190/-", face_value="10")
    assert (action.ca_type, action.ratio_new, action.ratio_old) == (CaType.RIGHTS, D(1), D(10))
    assert action.rights_price == D(200)
    assert not action.needs_review


def test_rights_with_premium_but_no_face_value_needs_review() -> None:
    action = one("Rights 3:8 @ Premium Rs 15/-")
    assert (action.ratio_new, action.ratio_old, action.rights_price) == (D(3), D(8), None)
    assert action.needs_review


def test_rights_with_a_plain_price() -> None:
    action = one("Rights 1:4 @ Rs 250")
    assert action.rights_price == D(250)
    assert not action.needs_review


@pytest.mark.parametrize("subject", ["Rights 1:5", "Right Issue of Equity Shares"])
def test_rights_without_price_or_ratio_needs_review(subject: str) -> None:
    action = one(subject)
    assert action.ca_type is CaType.RIGHTS
    assert action.needs_review


# --- never auto-factored ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("subject", "ca_type"),
    [
        ("Demerger", CaType.DEMERGER),  # RELIANCE, ex 2023-07-20
        ("Spin Off", CaType.DEMERGER),
        ("Amalgamation", CaType.MERGER),
        ("Scheme Of Arrangement", CaType.OTHER),
        ("Capital Reduction", CaType.CAPITAL_REDUCTION),
        ("Reduction of Capital", CaType.CAPITAL_REDUCTION),
        ("Something The Exchange Never Said Before", CaType.OTHER),
        ("", CaType.OTHER),
    ],
)
def test_review_types(subject: str, ca_type: CaType) -> None:
    action = one(subject)
    assert action.ca_type is ca_type
    assert action.needs_review


@pytest.mark.parametrize(
    ("subject", "ca_type"),
    [
        ("Buyback", CaType.BUYBACK),
        ("Buy Back of Shares", CaType.BUYBACK),
        ("Interest Payment", CaType.INTEREST),
        ("Redemption", CaType.REDEMPTION),
        ("Annual General Meeting", CaType.OTHER),
        ("E.G.M.", CaType.OTHER),
    ],
)
def test_informational_types_need_no_review(subject: str, ca_type: CaType) -> None:
    action = one(subject)
    assert action.ca_type is ca_type
    assert not action.needs_review


# --- several actions in one subject ----------------------------------------------------


def test_bonus_and_split_in_one_subject() -> None:
    actions = parse_subject("Bonus 1:1 And Face Value Split From Rs 10/- To Rs 5/-")
    assert [a.ca_type for a in actions] == [CaType.BONUS, CaType.SPLIT]
    assert (actions[1].fv_old, actions[1].fv_new) == (D(10), D(5))


def test_unrecognised_part_is_flagged_not_dropped() -> None:
    actions = parse_subject("Bonus 1:1 / Conversion Of Warrants")
    assert [a.ca_type for a in actions] == [CaType.BONUS, CaType.OTHER]
    assert actions[1].needs_review
    assert "Conversion Of Warrants" in actions[1].note


def test_words_ending_in_re_are_not_read_as_rupees() -> None:
    # "Share 5" must not become Re 5.
    assert one("Dividend Per Share 5").needs_review
