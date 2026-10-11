"""store provider final and pending-final state for games"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "20261011_120000"
down_revision = "20261010_030000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("chl_games", sa.Column("provider_final", sa.Boolean(), nullable=True))
    op.add_column("chl_games", sa.Column("provider_pending_final", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("chl_games", "provider_pending_final")
    op.drop_column("chl_games", "provider_final")
