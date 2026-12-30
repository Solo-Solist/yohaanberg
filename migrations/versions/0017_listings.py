"""The security master is filled from the daily files (P4-03).

Two more attributes: the sector of the company and the price band of the share. One more
asset class for what trades on the exchange and is none of the others: warrants, rights
entitlements, partly paid shares and shares with other voting rights.

Revision ID: 0017
Revises: 0016
"""

from __future__ import annotations

from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels = None
depends_on = None

CLASSES = "'EQUITY','ETF','REIT','INVIT','INDEX','PREF','DEBT','MF'"
ATTRS = (
    "'ISIN','NSE_SYMBOL','NSE_SERIES','BSE_SCRIP','BSE_SYMBOL','NAME','FACE_VALUE',"
    "'LISTING_STATUS','FO_ELIGIBLE','LOT_SIZE','SURV_GSM','SURV_ASM_LT','SURV_ASM_ST',"
    "'SURV_ESM','FO_BAN'"
)


def _allow(classes: str, attrs: str) -> None:
    op.execute("ALTER TABLE ref.security DROP CONSTRAINT security_asset_class_check")
    op.execute(
        "ALTER TABLE ref.security ADD CONSTRAINT security_asset_class_check "
        f"CHECK (asset_class IN ({classes}))"
    )
    op.execute("ALTER TABLE ref.security_attr DROP CONSTRAINT security_attr_attr_check")
    op.execute(
        "ALTER TABLE ref.security_attr ADD CONSTRAINT security_attr_attr_check "
        f"CHECK (attr IN ({attrs}))"
    )


def upgrade() -> None:
    _allow(CLASSES + ",'OTHER'", ATTRS + ",'SECTOR','PRICE_BAND'")


def downgrade() -> None:
    _allow(CLASSES, ATTRS)
