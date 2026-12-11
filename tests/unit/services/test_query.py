from unittest.mock import AsyncMock, Mock

import pytest

from app.schemas.evidence import EvidencePackage
from app.schemas.query import QueryRequest
from app.schemas.retrieval import RetrievalFilter, RetrievalStatus
from app.services.query import QueryService


async def test_empty_evidence_never_calls_orchestrator():
    retrieval, compiler, orchestration = AsyncMock(), Mock(), AsyncMock()
    compiler.compile.return_value = EvidencePackage(
        query="Sodium?",
        patient_id="p",
        retrieval_status=RetrievalStatus.NO_EVIDENCE,
        filters=RetrievalFilter(),
        observations=[],
        findings=[],
        conflicts=[],
        missing_information=[],
        excluded_after_as_of=[],
        sources=[],
    )
    result = await QueryService(retrieval, compiler, orchestration).query(
        "p", QueryRequest(question="Sodium?"), "r"
    )
    assert result.result.status == "insufficient_evidence"
    orchestration.run.assert_not_awaited()
    retrieval.retrieve.assert_awaited_once()


@pytest.mark.parametrize("question", ["", "   ", "a" * 2001])
def test_invalid_question(question):
    with pytest.raises(ValueError):
        QueryRequest(question=question)


async def test_followup_retrieves_again_without_using_old_facts():
    from uuid import uuid4

    from app.schemas.evidence import EvidencePackage
    from app.schemas.retrieval import RetrievalFilter

    memory = AsyncMock()
    memory.get.return_value = ["Potassium"]
    retrieval, compiler, orchestration = AsyncMock(), Mock(), AsyncMock()
    compiler.compile.return_value = EvidencePackage(
        query="again",
        patient_id="p",
        retrieval_status="no_evidence",
        filters=RetrievalFilter(),
        observations=[],
        findings=[],
        conflicts=[],
        missing_information=[],
        excluded_after_as_of=[],
        sources=[],
    )
    service = QueryService(retrieval, compiler, orchestration, memory)
    conversation = uuid4()
    await service.query(
        "p", QueryRequest(question="What about it?", conversation_id=conversation), "r", "u"
    )
    memory.get.assert_awaited_once_with("u", "p", conversation)
    assert retrieval.retrieve.call_args.kwargs["query"] == "What about it? (Potassium)"
    orchestration.run.assert_not_awaited()


async def test_explicit_topic_switch_updates_followup_context():
    from uuid import uuid4

    memory = AsyncMock()
    memory.get.return_value = ["Potassium"]
    retrieval, compiler, orchestration = AsyncMock(), Mock(), AsyncMock()
    compiler.compile.return_value = EvidencePackage(
        query="Sodium",
        patient_id="p",
        retrieval_status="no_evidence",
        filters=RetrievalFilter(),
        observations=[],
        findings=[],
        conflicts=[],
        missing_information=[],
        excluded_after_as_of=[],
        sources=[],
    )
    service = QueryService(retrieval, compiler, orchestration, memory)
    conversation = uuid4()
    await service.query(
        "p", QueryRequest(question="Now sodium", conversation_id=conversation), "r", "u"
    )
    memory.update_topics.assert_awaited_once_with("u", "p", conversation, ["Sodium"])
    memory.get.return_value = ["Sodium"]
    await service.query(
        "p", QueryRequest(question="What about it?", conversation_id=conversation), "r", "u"
    )
    assert retrieval.retrieve.call_args.kwargs["query"] == "What about it? (Sodium)"
