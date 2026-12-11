"""Synthetic Stage 9 API vertical slice using real local storage and retrieval."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from huggingface_hub.constants import HF_HUB_CACHE

from app.core.application import create_app
from app.core.config import AppEnvironment, Settings
from app.llm.errors import LLMProviderError
from app.schemas.providers import LLMErrorCode
from tests.integration.test_document_indexing_api import (
    PATIENT_ID,
    SECRET,
    USER_ID,
    _bearer,
    _grant_access,
)
from tests.integration.test_orchestration_graph import (
    EMPTY_CRITIQUE,
    VALID_ADJUDICATION,
    VALID_CANDIDATE,
    make_service,
)
from tests.unit.services.test_extraction import TESSERACT, _image_with_text, _pdf_with_text


@pytest.mark.integration
def test_stage9_vertical_slice(postgres_uri, postgres_connection, tmp_path):
    _grant_access(postgres_connection)
    postgres_connection.execute(
        "insert into patient_grants (id, user_id, patient_id, created_at) "
        "values (%s, %s, %s, now())",
        (uuid4(), USER_ID, "synthetic-patient-b"),
    )
    app = create_app(
        Settings(
            _env_file=None,
            app_env=AppEnvironment.TEST,
            app_secret_key=SECRET,
            database_url=postgres_uri.replace("postgresql://", "postgresql+psycopg://", 1),
            document_storage_directory=tmp_path / "documents",
            embedding_model_directory=Path(HF_HUB_CACHE),
            retrieval_min_score=0.0,
            tesseract_command=TESSERACT,
        )
    )
    orchestration, providers, _ = make_service(
        {
            "reasoner_a": [VALID_CANDIDATE],
            "reasoner_b": [VALID_CANDIDATE, EMPTY_CRITIQUE],
            "reasoner_c": [VALID_CANDIDATE, EMPTY_CRITIQUE],
            "final_adjudicator": [VALID_ADJUDICATION],
        }
    )
    app.state.orchestration = orchestration
    headers = {"Authorization": f"Bearer {_bearer()}"}
    base = f"/api/v1/patients/{PATIENT_ID}"
    with TestClient(app) as client:
        upload = client.post(
            base + "/documents",
            headers=headers,
            files={
                "file": (
                    "synthetic.pdf",
                    _pdf_with_text("Potassium 5.4 mmol/L (3.5-5.1 mmol/L)"),
                    "application/pdf",
                )
            },
        )
        assert upload.status_code == 201, upload.text
        body = {"question": "Interpret the potassium result."}
        retrieved = client.post(base + "/retrieve", headers=headers, json=body)
        assert retrieved.status_code == 200, retrieved.text
        assert retrieved.json()["observations"]
        assert all(p.calls == 0 for p in providers.values())
        answer = client.post(base + "/query", headers=headers, json=body)
        assert answer.status_code == 200, answer.text
        assert answer.json()["result"]["status"] == "verified", answer.text
        assert (
            answer.json()["result"]["verified_facts"][0]["citations"][0]["document_id"]
            == upload.json()["id"]
        )
        source_id = upload.json()["id"]
        foreign_source = client.post(
            "/api/v1/patients/synthetic-patient-b/retrieve",
            headers=headers,
            json={**body, "filters": {"document_ids": [source_id]}},
        )
        assert foreign_source.status_code == 200, foreign_source.text
        assert foreign_source.json()["sources"] == []

        outage, outage_providers, _ = make_service(
            {
                "reasoner_a": [LLMProviderError(LLMErrorCode.TIMEOUT)],
                "final_adjudicator": [],
            }
        )
        app.state.orchestration = outage
        unavailable = client.post(base + "/query", headers=headers, json=body)
        assert unavailable.status_code == 200, unavailable.text
        failed_result = unavailable.json()["result"]
        assert failed_result["status"] != "verified"
        assert not failed_result["verified_facts"]
        assert failed_result["provider_usage"][0]["error_code"] == "timeout"
        assert outage_providers["final_adjudicator"].calls == 0
        assert unavailable.json()["evidence"]["observations"]

        conversation = answer.json()["conversation_id"]
        local, local_providers, _ = make_service(
            {"reasoner_a": [], "final_adjudicator": []}, local_only=True
        )
        app.state.orchestration = local
        local_response = client.post(
            base + "/query",
            headers=headers,
            json={"question": "What about it?", "conversation_id": conversation},
        )
        assert local_response.status_code == 200, local_response.text
        assert local_response.json()["result"]["status"] == "privacy_blocked"
        assert local_response.json()["evidence"]["observations"]
        assert all(provider.calls == 0 for provider in local_providers.values())

        blocked = client.post("/api/v1/patients/other/query", headers=headers, json=body)
        assert blocked.status_code == 403
        assert client.post(base + "/query", json=body).status_code == 401
        assert (
            client.post(
                base + "/query",
                headers=headers,
                json={"question": "x", "conversation_id": str(uuid4())},
            ).status_code
            == 404
        )
        deleted = client.delete(base + "/conversations/" + conversation, headers=headers)
        assert deleted.status_code == 204
        assert (
            client.post(
                base + "/query",
                headers=headers,
                json={"question": "again?", "conversation_id": conversation},
            ).status_code
            == 404
        )
        empty = client.post(
            base + "/query",
            headers=headers,
            json={"question": "potassium", "filters": {"document_ids": []}},
        )
        assert empty.json()["result"]["status"] == "insufficient_evidence"

        scanned = client.post(
            base + "/documents",
            headers=headers,
            files={"file": ("synthetic.png", _image_with_text("SODIUM 140 mmol/L"), "image/png")},
        )
        assert scanned.status_code == 201, scanned.text
        ocr = client.post(
            base + "/retrieve",
            headers=headers,
            json={"question": "Sodium?", "filters": {"document_ids": [scanned.json()["id"]]}},
        )
        assert ocr.status_code == 200, ocr.text
        source = ocr.json()["observations"][0]["source"]
        assert source["document_id"] == scanned.json()["id"]
        assert source["page_number"] == 1
        assert source["method"] == "ocr"
        assert source["quality"] == "uncertain"
        assert all(provider.calls == 0 for provider in local_providers.values())


@pytest.mark.integration
async def test_conversation_scope_expiry_and_deletion(sessions):
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from app.core.exceptions import AppError
    from app.models import ConversationModel
    from app.repositories.conversations import ConversationRepository

    repository = ConversationRepository(sessions.sessionmaker)
    conversation = await repository.create("u", "p", ["Potassium"])
    assert await repository.get("u", "p", conversation) == ["Potassium"]
    await repository.update_topics("u", "p", conversation, ["Sodium"])
    assert await repository.get("u", "p", conversation) == ["Sodium"]
    for user, patient in [("other", "p"), ("u", "other")]:
        with pytest.raises(AppError):
            await repository.get(user, patient, conversation)
        assert not await repository.delete(user, patient, conversation)
    async with sessions.sessionmaker.begin() as session:
        await session.execute(
            update(ConversationModel)
            .where(ConversationModel.id == conversation)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )
    with pytest.raises(AppError):
        await repository.get("u", "p", conversation)
    assert await repository.delete("u", "p", conversation)
