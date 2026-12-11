"""Short-lived, user/patient-scoped topic context; no stored clinical facts."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import AppError
from app.models import ConversationModel


class ConversationRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def get(self, user_id: str, patient_id: str, conversation_id: UUID) -> list[str]:
        async with self.sessions() as session:
            row = await session.scalar(
                select(ConversationModel).where(
                    ConversationModel.id == conversation_id,
                    ConversationModel.user_id == user_id,
                    ConversationModel.patient_id == patient_id,
                    ConversationModel.expires_at > datetime.now(UTC),
                )
            )
            if row is None:
                raise AppError(404, "conversation_not_found", "The conversation was not found.")
            return list(row.topics)

    async def create(self, user_id: str, patient_id: str, topics: list[str]) -> UUID:
        now = datetime.now(UTC)
        row = ConversationModel(
            id=uuid4(),
            user_id=user_id,
            patient_id=patient_id,
            topics=topics,
            expires_at=now + timedelta(days=1),
        )
        async with self.sessions.begin() as session:
            await session.execute(
                delete(ConversationModel).where(ConversationModel.expires_at <= now)
            )
            session.add(row)
        return row.id

    async def delete(self, user_id: str, patient_id: str, conversation_id: UUID) -> bool:
        async with self.sessions.begin() as session:
            found = await session.scalar(
                delete(ConversationModel)
                .where(
                    ConversationModel.id == conversation_id,
                    ConversationModel.user_id == user_id,
                    ConversationModel.patient_id == patient_id,
                )
                .returning(ConversationModel.id)
            )
            return found is not None

    async def update_topics(
        self, user_id: str, patient_id: str, conversation_id: UUID, topics: list[str]
    ) -> None:
        async with self.sessions.begin() as session:
            found = await session.scalar(
                update(ConversationModel)
                .where(
                    ConversationModel.id == conversation_id,
                    ConversationModel.user_id == user_id,
                    ConversationModel.patient_id == patient_id,
                    ConversationModel.expires_at > datetime.now(UTC),
                )
                .values(topics=topics)
                .returning(ConversationModel.id)
            )
            if found is None:
                raise AppError(404, "conversation_not_found", "The conversation was not found.")
