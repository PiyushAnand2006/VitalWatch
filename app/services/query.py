"""Connect local evidence compilation to the privacy-gated orchestrator."""

import re

from app.core.exceptions import AppError
from app.orchestration.service import OrchestrationService
from app.privacy.policy import classify_question
from app.repositories.conversations import ConversationRepository
from app.schemas.evidence import EvidencePackage
from app.schemas.orchestration import OrchestrationResult, OrchestrationStatus
from app.schemas.query import QueryRequest, QueryResponse
from app.services.evidence import LAB_ALIASES, EvidenceCompiler
from app.services.replay import Replay
from app.services.retrieval import RetrievalService
from app.services.temporal_evidence import merge_replay_evidence


class QueryService:
    def __init__(
        self,
        retrieval: RetrievalService,
        compiler: EvidenceCompiler,
        orchestration: OrchestrationService,
        conversations: ConversationRepository | None = None,
        replay: Replay | None = None,
    ) -> None:
        self.replay = replay
        self.conversations = conversations
        self.retrieval = retrieval
        self.compiler = compiler
        self.orchestration = orchestration

    async def retrieve(self, patient_id: str, body: QueryRequest) -> EvidencePackage:
        retrieved = await self.retrieval.retrieve(
            patient_id=patient_id, query=body.question, **body.filters.model_dump()
        )
        evidence = self.compiler.compile(retrieval=retrieved, as_of=body.filters.as_of)
        if self.replay is not None:
            evidence = merge_replay_evidence(evidence, self.replay, patient_id)
        return evidence.model_copy(
            update={"requested_labs": sorted(classify_question(body.question).requested_labs)}
        )

    async def query(
        self, patient_id: str, body: QueryRequest, request_id: str, user_id: str = ""
    ) -> QueryResponse:
        topics = sorted(
            {
                name
                for alias, name in LAB_ALIASES.items()
                if re.search(r"\b" + re.escape(alias) + r"\b", body.question, re.I)
            }
        )
        conversation_id = body.conversation_id
        if conversation_id is not None:
            if self.conversations is None:
                raise AppError(503, "context_unavailable", "Conversation context is unavailable.")
            previous = await self.conversations.get(user_id, patient_id, conversation_id)
            if not topics and previous:
                topics = previous
                body = body.model_copy(
                    update={"question": body.question + " (" + ", ".join(topics) + ")"}
                )
            if topics != previous:
                await self.conversations.update_topics(user_id, patient_id, conversation_id, topics)
        evidence = await self.retrieve(patient_id, body)
        if not evidence.observations:
            result = OrchestrationResult(
                status=OrchestrationStatus.INSUFFICIENT_EVIDENCE, abstain_reason="no_observations"
            )
        else:
            result = await self.orchestration.run(
                evidence=evidence, question=body.question, request_id=request_id
            )
        if self.conversations is not None and conversation_id is None:
            conversation_id = await self.conversations.create(user_id, patient_id, topics)
        return QueryResponse(
            request_id=request_id,
            conversation_id=conversation_id,
            evidence=evidence,
            result=result,
            verification_summary="passed"
            if result.status == OrchestrationStatus.VERIFIED
            else "not_verified",
        )
