"""The event engine's ledger (P2-05): cash buckets that reconcile (P12), corporate
actions on holdings that reproduce the returns engine (P9), delisting cash (P5)."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import total_returns
from bt.data.corpactions.subject import CaType
from bt.eval.event.ledger import CashFlow, Ledger, LedgerError
from tests.unit.adjust.adjust_fixtures import CONFIG, eod, event, row

D = Decimal
T0, T1, T2 = dt.date(2024, 3, 4), dt.date(2024, 3, 5), dt.date(2024, 3, 6)


def reconciles(ledger: Ledger) -> bool:
    payable = sum((f.amount for f in ledger.payables), D(0))
    assert ledger.blocked == payable  # blocked money is exactly what purchases still owe
    total = ledger.cash("settled") + ledger.cash("unsettled") + ledger.cash("blocked")
    return total - payable == ledger.cash("total")


@pytest.mark.pitfall("P12")
def test_a_purchase_blocks_its_value_until_settlement() -> None:
    ledger = Ledger(D("100000"))
    ledger.buy(7, 100, D("250.50"), D("31.20"), settle_on=T1)
    assert (ledger.free, ledger.blocked) == (D("74918.80"), D("25050.00"))
    assert ledger.quantity(7) == 100
    assert ledger.cash("total") == D("74918.80")
    assert ledger.nav({7: 250.5}) == pytest.approx(100000 - 31.20)
    assert reconciles(ledger)
    assert ledger.settle(T0) == 0
    assert ledger.settle(T1) == D("-25050.00")
    assert (ledger.free, ledger.blocked, ledger.payables) == (D("74918.80"), D(0), [])
    assert reconciles(ledger)


@pytest.mark.pitfall("P12")
def test_sale_proceeds_are_unsettled_until_the_settlement_date() -> None:
    """Pitfall P12: bought before the T+1 migration settles T+2; the caller passes the date."""
    ledger = Ledger(D("100000"))
    ledger.buy(7, 100, D("250.00"), D(0), settle_on=T0)
    ledger.settle(T0)
    ledger.sell(7, 40, D("260.00"), D("15.34"), settle_on=T2)
    assert ledger.quantity(7) == 60
    assert ledger.cash("settled") == D("75000.00")
    assert ledger.cash("unsettled") == D("10384.66")
    assert ledger.receivables == [CashFlow(T2, D("10384.66"), "SALE", 7)]
    assert reconciles(ledger)
    ledger.settle(T1)
    assert ledger.cash("settled") == D("75000.00")  # not yet
    assert ledger.settle(T2) == D("10384.66")
    assert ledger.cash("settled") == D("85384.66")
    assert ledger.cash("unsettled") == 0
    ledger.sell(7, 60, D("260.00"), D(0), settle_on=T2)
    assert ledger.positions == {}


def test_buying_power_counts_the_configured_share_of_sale_proceeds() -> None:
    def after_sale(usable: str) -> Ledger:
        ledger = Ledger(D("10000"), usable_sale_proceeds=D(usable))
        ledger.buy(1, 100, D("100"), D(0), settle_on=T0)
        ledger.settle(T0)
        ledger.sell(1, 100, D("100"), D(0), settle_on=T1)
        return ledger

    assert after_sale("1").buying_power() == D("10000.00")
    assert after_sale("0.8").buying_power() == D("8000.00")
    assert after_sale("0").buying_power() == D("0.00")
    full = after_sale("1")
    full.buy(2, 50, D("200"), D(0), settle_on=T1)  # paid for by the sale of the same day
    assert full.free == D("-10000.00")
    assert full.cash("total") == D("0.00")
    assert reconciles(full)
    full.settle(T1)
    assert (full.free, full.blocked) == (D("0.00"), D("0.00"))
    with pytest.raises(LedgerError, match="exceeds the buying power"):
        after_sale("0.8").buy(2, 50, D("200"), D(0), settle_on=T1)


@pytest.mark.pitfall("P12", catches=True)
@pytest.mark.pitfall("P18", catches=True)
def test_what_the_book_cannot_do_is_refused() -> None:
    ledger = Ledger(D("1000"))
    with pytest.raises(LedgerError, match=r"exceeds the buying power 1000\.00"):
        ledger.buy(1, 10, D("100"), D("0.01"), settle_on=T1)
    ledger.buy(1, 10, D("100"), D(0), settle_on=T1)
    with pytest.raises(LedgerError, match="cannot be short overnight"):
        ledger.sell(1, 11, D("100"), D(0), settle_on=T1)
    with pytest.raises(LedgerError, match="with 0 held"):
        ledger.sell(2, 1, D("100"), D(0), settle_on=T1)
    for bad in ((0, "100", "0"), (1, "0", "0"), (1, "100", "-1")):
        with pytest.raises(ValueError, match="needs a positive quantity"):
            ledger.buy(1, bad[0], D(bad[1]), D(bad[2]), settle_on=T1)
        with pytest.raises(ValueError, match="needs a positive quantity"):
            ledger.sell(1, bad[0], D(bad[1]), D(bad[2]), settle_on=T1)
    with pytest.raises(ValueError, match="initial_cash must be positive"):
        Ledger(D(0))
    with pytest.raises(ValueError, match="between 0 and 1"):
        Ledger(D(1), usable_sale_proceeds=D("1.1"))


# ------------------------------------------------------------------ corporate actions

CUM = D("1000.00")
# name: (action, shares before, shares after, cash booked, a close on the ex-date)
CASES = {
    "split 1:10": (event(1, CaType.SPLIT, T1, r="0.1", m="10"), 37, 370, "0", "101.30"),
    "bonus 3:2": (event(1, CaType.BONUS, T1, r="0.4", m="2.5"), 1037, 2592, "200.00", "405.20"),
    "consolidation 10:1": (
        event(1, CaType.CONSOLIDATION, T1, r="10", m="0.1"),
        1037,
        103,
        "7000.00",
        "10050.00",
    ),
    "dividend": (event(1, CaType.DIVIDEND, T1, r="0.985", cash="15.00"), 37, 37, "555.00", "990"),
    "dividend from its factor": (
        event(1, CaType.SPECIAL_DIVIDEND, T1, r="0.98"),
        37,
        37,
        "740.00",
        "985",
    ),
    # 2400 / 0.96 = 2500 shares: the holder ends with more shares, as the adjusted price says.
    "rights": (event(1, CaType.RIGHTS, T1, r="0.96"), 2400, 2500, "0", "990"),
    "rights with a fraction": (event(1, CaType.RIGHTS, T1, r="0.96"), 3700, 3854, "160.00", "990"),
    "demerger": (event(1, CaType.DEMERGER, T1, r="0.9", m="1"), 37, 37, "3700.00", "880"),
}
EXACT = ("split 1:10", "dividend", "dividend from its factor", "rights", "demerger")


@pytest.mark.parametrize("name", list(CASES))
def test_a_corporate_action_on_a_holding_reproduces_the_returns_engine(name: str) -> None:
    action, before, after, cash_text, close_text = CASES[name]
    cash, ex_close = D(cash_text), D(close_text)
    ledger = Ledger(D("10000000"))
    ledger.buy(1, before, CUM, D(0), settle_on=T0)
    ledger.settle(T0)
    result = ledger.apply_action(action, CUM, cash_due=T2)
    assert result is not None
    assert (result.quantity_before, result.quantity_after, result.cash) == (before, after, cash)
    assert ledger.quantity(1) == after
    assert ledger.cash("unsettled") == cash
    assert reconciles(ledger)
    # The holder's return over the ex-date, against the P1 returns engine.
    book = PriceBook.from_table(
        eod([row(T0, 1, CUM), row(T1, 1, ex_close, CUM)]), series=CONFIG.price_series
    )
    reference = total_returns(book, [action]).rows[-1].ret
    assert reference is not None
    ours = float((after * ex_close + cash) / (before * CUM) - 1)
    # Exact for whole shares; a fraction of a share is paid at the theoretical ex-price.
    assert ours == pytest.approx(reference, abs=1e-12 if name in EXACT else 1e-4)
    ledger.settle(T2)
    assert ledger.cash("unsettled") == 0


def test_actions_that_do_not_apply_change_nothing() -> None:
    ledger = Ledger(D("100000"))
    dividend = event(1, CaType.DIVIDEND, T1, r="0.985", cash="15.00")
    assert ledger.apply_action(dividend, CUM, cash_due=T2) is None  # nothing held
    ledger.buy(1, 10, CUM, D(0), settle_on=T0)
    before = ledger.state_hash()
    rejected = event(1, CaType.SPLIT, T1, r="0.1", m="10", status="rejected")
    assert ledger.apply_action(rejected, CUM, cash_due=T2) is None
    assert ledger.apply_action(event(1, CaType.SPLIT, T1), CUM, cash_due=T2) is None  # no factor
    assert ledger.apply_action(event(1, CaType.DIVIDEND, T1), CUM, cash_due=T2) is None
    assert ledger.state_hash() == before


@pytest.mark.pitfall("P5")
def test_a_delisted_holding_becomes_cash() -> None:
    """Pitfall P5: last close 80, delisting return -55%: Rs 36 a share."""
    ledger = Ledger(D("100000"))
    ledger.buy(1, 500, D("100"), D(0), settle_on=T0)
    ledger.settle(T0)
    assert ledger.delist(1, D("80") * (1 + D("-0.55")), cash_due=T2) == D("18000.00")
    assert ledger.positions == {}
    assert ledger.receivables == [CashFlow(T2, D("18000.00"), "DELISTING", 1)]
    assert ledger.nav({}) == pytest.approx(68000.0)
    assert ledger.delist(1, D("36"), cash_due=T2) == 0
    ledger.buy(2, 1, D("10"), D(0), settle_on=T0)
    assert ledger.delist(2, D(0), cash_due=T2) == 0  # worthless: position gone, no cash
    assert ledger.quantity(2) == 0
    ledger.buy(3, 1, D("10"), D(0), settle_on=T0)
    with pytest.raises(ValueError, match="must not be negative"):
        ledger.delist(3, D("-1"), cash_due=T2)


def test_a_ledger_comes_back_from_its_state() -> None:
    ledger = Ledger(D("100000"), usable_sale_proceeds=D("0.5"))
    ledger.buy(7, 100, D("250.55"), D("31.20"), settle_on=T1)
    ledger.buy(3, 10, D("99.05"), D("1.00"), settle_on=T2)
    ledger.sell(7, 40, D("251"), D("12.40"), settle_on=T2)
    ledger.receivables.append(CashFlow(T2, D("5.25"), "DIVIDEND"))
    back = Ledger.from_state(json.loads(json.dumps(ledger.state())), usable_sale_proceeds=D("0.5"))
    assert back.state() == ledger.state()
    assert back.positions == {7: 60, 3: 10}
    assert back.receivables == sorted(ledger.receivables, key=lambda f: str(f.amount))
    assert back.buying_power() == ledger.buying_power()
    for day in (T1, T2):
        assert back.settle(day) == ledger.settle(day) != 0
    assert (back.free, back.blocked) == (ledger.free, ledger.blocked)


def test_equal_books_have_equal_state_hashes() -> None:
    def book(price: str) -> Ledger:
        ledger = Ledger(D("100000"))
        ledger.buy(2, 10, D(price), D("1.00"), settle_on=T1)
        ledger.buy(1, 5, D("50"), D(0), settle_on=T1)
        ledger.sell(2, 3, D(price), D(0), settle_on=T2)
        return ledger

    assert book("100").state_hash() == book("100").state_hash()
    assert book("100").state_hash() != book("100.01").state_hash()
    assert book("100").state()["positions"] == {"1": 5, "2": 7}
    with pytest.raises(KeyError):
        book("100").nav({1: 50.0})  # a holding without a price is an error, not zero
