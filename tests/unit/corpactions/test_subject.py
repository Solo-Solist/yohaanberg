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
        ("FVCONSOL RE 1 TO RS 10", "1", "10", CaType.CONSOLIDATION),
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
    assert (unknown.cash_per_share, unknown.note) == (None, "35% of an unknown face value")
    unclear = one("Dividend - 35%, Rs 3.5 Or Rs 4", face_value="10")
    assert (unclear.cash_per_share, unclear.note) == (None, "2 amounts")


@pytest.mark.parametrize(
    "subject",
    [
        "Dividend",
        "Interim Dividend - Rs 2 Per Share / Final Dividend",
        "Interim Dividend - Rs 2 Per Equity Share / Final Dividend",
        "Interim Dividend - Rs 2 Per Share, one more of Rs 3",
        "INTERIM DIVIDEND",
        "AGM/DIVIDEND",
        "AGM/DIV/SPDV-RS 9",
        "DIV-RS 2 + RS 3",
        "AGM/DIV-RS 2/3/4",
        "DIV XYZ",
    ],
)
def test_a_dividend_without_a_clear_amount_is_kept_without_one(subject: str) -> None:
    action = one(subject)
    assert (action.ca_type, action.cash_per_share) == (CaType.DIVIDEND, None)
    assert not action.needs_review
    assert action.note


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
        ("Division Of The Company", CaType.OTHER),
        ("Divestment", CaType.OTHER),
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
    assert one("Dividend For Each Share 5").cash_per_share is None


# --- the short words of the daily file (made-up numbers in its wordings) ----------------


@pytest.mark.parametrize(
    ("subject", "cash"),
    [
        ("DIV-RS 6 PER SH", "6"),
        ("AGM/DIV-RS.3.50 PER SHARE", "3.50"),
        ("AGM/DIV - RE 0.60 PER SHA", "0.60"),
        ("INTDIV-RS7/-PER SHARE", "7"),
        ("2ND INT DIV-RS 1.75 PER S", "1.75"),
        ("AGM/FINDIV RS 12.125 PR S", "12.125"),
        ("DIVRE 0.80", "0.80"),
        ("AGM/DIV.RS. 45 PER SHR", "45"),
        ("/DIV@RS-4 PER EQ SH", "4"),
        ("INT DV RE.75", "0.75"),
        ("INT DV RE 2 PER SH", "2"),
        ("AGM/DIV-RE .35 PER SH", "0.35"),
        ("AGM/DIV-62 PER SHARE", "62"),
        ("FINAL DIV 1.4/- PER SHARE", "1.4"),
    ],
)
def test_short_dividend(subject: str, cash: str) -> None:
    assert one(subject) == ParsedAction(CaType.DIVIDEND, cash_per_share=D(cash))


@pytest.mark.parametrize(
    ("subject", "cash"),
    [
        ("DIV-FIN RS.14+SPL RS.6.50", "20.50"),
        ("AGM/DIV-FIN-RS3+SPLRS 2.5", "5.5"),
        ("DIV-RE 0.70 + RE 0.40 SPL", "1.10"),
        ("INT DIV 0.90+SPL DIV 0.30", "1.20"),
        ("DIV-4.5/SPLDIV-1.5PER SH", "6.0"),
        ("DIV-RS110SPLDIV-RS230", "340"),
        ("AGMDIV/SPDV RE 0.35&0.45", "0.80"),
        ("DIV/SPDV RE 0.65 RE 0.65", "1.30"),
        ("AGM/DIV/SPDV RS12/3", "15"),
        ("DIV/SPDV - RS 6 & RS 1.5", "7.5"),
    ],
)
def test_two_short_dividends_are_one_amount(subject: str, cash: str) -> None:
    action = one(subject)
    assert (action.ca_type, action.cash_per_share) == (CaType.DIVIDEND, D(cash))
    assert not action.needs_review


def test_a_short_special_dividend() -> None:
    action = one("SPL INT DIV-RS 18 PER SH")
    assert (action.ca_type, action.cash_per_share) == (CaType.SPECIAL_DIVIDEND, D(18))


@pytest.mark.parametrize(
    ("subject", "old", "new"),
    [
        ("FVSPLT FRM RS 10 TO RE 1", 10, 1),
        ("FV SPLT FRM RS 10 TO RS 5", 10, 5),  # full: 5 cannot be the start of 50
        ("FVSPLT FRMRS 100 TO RS 10", 100, 10),
        ("FVSPLT FRM RS100 TO RE 1", 100, 1),
        ("FV SPLIT RS.10 TO RS.2", 10, 2),
    ],
)
def test_short_split(subject: str, old: int, new: int) -> None:
    assert one(subject) == ParsedAction(CaType.SPLIT, fv_old=D(old), fv_new=D(new))


def test_short_rights_and_bonus() -> None:
    for subject in ("RIGHTS 3:40@PRM RS 90", "RIGHTS 3:40 @ PRMRS90/-"):
        action = one(subject, "2")
        assert (action.ratio_new, action.ratio_old, action.rights_price) == (D(3), D(40), D(92))
        assert not action.needs_review
    assert one("RIGHTS 3:40@PRM RS 90").needs_review
    assert one("RIGHTS 2:1").needs_review
    assert one("BONUS 3:2") == ParsedAction(CaType.BONUS, ratio_new=D(3), ratio_old=D(2))


def test_a_number_at_the_end_of_the_column_may_go_on() -> None:
    full = (
        "AGM/DIV-FIN RS 3+SPL RS 1", "FVSPLT FRM RS 100 TO RS 1", "RIGHTS 10:123 @PRM RS 380",
        "AGM/EGM/AGM - BONUS 10:11",
    )  # fmt: skip
    assert {len(subject) for subject in full} == {25}
    dividend, split, rights, bonus = (one(subject, "10") for subject in full)
    assert (dividend.cash_per_share, dividend.needs_review) == (D(4), False)
    assert "cut off" in dividend.note
    for half in (split, rights, bonus):
        assert half.needs_review
        assert "cut off" in half.note
    assert not one("RIGHTS 10:123 @PRMRS 380", "10").needs_review  # one shorter


@pytest.mark.parametrize(
    ("subject", "kinds"),
    [
        ("DEMERGER/FV SPL/CAP REDTN", [CaType.DEMERGER, CaType.CAPITAL_REDUCTION, CaType.OTHER]),
        ("BONUS 1:1/FVSPLT 10 TO 5", [CaType.BONUS, CaType.OTHER]),
        ("CAPITAL REDUCTION", [CaType.CAPITAL_REDUCTION]),
        ("SCHEME OF ARRANGEMENT", [CaType.OTHER]),
    ],
)
def test_short_words_for_what_a_person_decides(subject: str, kinds: list[CaType]) -> None:
    actions = parse_subject(subject)
    assert [action.ca_type for action in actions] == kinds
    assert actions[-1].needs_review


@pytest.mark.parametrize(
    "subject",
    ["ANNUAL GENERAL MEETING", "EGM", "ANNUAL BC / AGM", "ANNUAL BOOK CLOSURE", "BUY BACK",
     "GEN CORPORATE PURPOSE", "EXTRA GENERAL MEETING"],
)  # fmt: skip
def test_short_words_for_what_moves_no_price(subject: str) -> None:
    action = one(subject)
    assert action.ca_type in (CaType.OTHER, CaType.BUYBACK)
    assert not action.needs_review
