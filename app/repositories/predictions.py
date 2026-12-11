"""Private persistence for trusted prediction snapshots."""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import PredictionContextModel
from app.schemas.prediction import PredictionContext


class PredictionRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def add(self, context: PredictionContext) -> UUID:
        context_id = uuid4()
        async with self._sessions.begin() as session:
            session.add(
                PredictionContextModel(
                    id=context_id,
                    patient_id=context.patient_id,
                    generated_at=context.generated_at,
                    payload=context.model_dump(mode="json", exclude={"patient_id", "generated_at"}),
                )
            )
        return context_id

    async def get(
        self, *, context_id: UUID, patient_id: str, as_of: datetime
    ) -> PredictionContext | None:
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        async with self._sessions() as session:
            row = await session.scalar(
                select(PredictionContextModel).where(
                    PredictionContextModel.id == context_id,
                    PredictionContextModel.patient_id == patient_id,
                    PredictionContextModel.generated_at <= as_of,
                )
            )
            if row is None:
                return None
            return PredictionContext.model_validate(
                {
                    **row.payload,
                    "patient_id": row.patient_id,
                    "generated_at": row.generated_at,
                }
            )
