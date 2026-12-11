"""Add expiring conversation topic context."""

import sqlalchemy as sa

from alembic import op

revision = "0005_conversations"
down_revision = "0004_privacy_approvals"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.String(128), nullable=False),
        sa.Column("patient_id", sa.String(128), nullable=False),
        sa.Column("topics", sa.JSON(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    for field in ("user_id", "patient_id", "expires_at"):
        op.create_index("ix_conversations_" + field, "conversations", [field])


def downgrade() -> None:
    op.drop_table("conversations")
