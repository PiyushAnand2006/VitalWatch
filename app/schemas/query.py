"""Public document-only query contracts."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.evidence import EvidencePackage
from app.schemas.orchestration import OrchestrationResult
from app.schemas.retrieval import RetrievalFilter


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    filters: RetrievalFilter = Field(default_factory=RetrievalFilter)
    conversation_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class QueryResponse(BaseModel):
    request_id: str
    conversation_id: UUID | None = None
    evidence: EvidencePackage
    result: OrchestrationResult
    verification_summary: str
