"""Add durable prediction context without changing existing patient grants."""

import sqlalchemy as sa

from alembic import op

revision = "0006_prediction_context"
down_revision = "0005_conversations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("patients", sa.Column("id", sa.String(128), primary_key=True))
    op.execute(
        "INSERT INTO patients (id) SELECT patient_id FROM patient_grants "
        "UNION SELECT patient_id FROM documents"
    )
    op.create_table(
        "prediction_contexts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "patient_id",
            sa.String(128),
            sa.ForeignKey("patients.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    op.create_index(
        "ix_prediction_patient_generated", "prediction_contexts", ["patient_id", "generated_at"]
    )


def downgrade() -> None:
    op.drop_table("prediction_contexts")
    op.drop_table("patients")
