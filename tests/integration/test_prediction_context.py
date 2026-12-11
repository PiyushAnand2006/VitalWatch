"""Synthetic Stage 10 contract, graph, and PostgreSQL persistence checks."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError

from app.core.exceptions import AppError
from app.integrations.prediction import EvidencePredictionContextBuilder
from app.models import PatientModel
from app.orchestration.verifiers.prediction import verify_prediction
from app.repositories.predictions import PredictionRepository
from app.schemas.prediction import PredictionContext
from tests.integration.test_orchestration_graph import (
    QUESTION,
    VALID_ADJUDICATION,
    VALID_CANDIDATE,
    _default_evidence,
    make_service,
)

GENERATED = datetime(2026, 11, 9, tzinfo=UTC)


def _data():
    evidence = _default_evidence()
    return {
        "schema_version": "1.0",
        "patient_id": evidence.patient_id,
        "generated_at": GENERATED.isoformat(),
        "model_name": "synthetic-model",
        "model_version": "v1",
        "predictions": [
            {
                "parameter": "Potassium",
                "current_value": "5.40",
                "predicted_value": "5.75",
                "unit": "mmol/L",
                "prediction_horizon": "30 days",
                "threshold": "6.0",
                "uncertainty": {"lower": "4.5", "upper": "6.5"},
                "source_observation_ids": [evidence.observations[0].evidence_id],
            }
        ],
    }


def test_roundtrip_and_optional_context():
    context = PredictionContext.model_validate(_data())
    assert PredictionContext.model_validate_json(context.model_dump_json()) == context
    assert context.model_dump(mode="json")["predictions"][0]["current_value"] == "5.40"
    with pytest.raises(ValidationError):
        context.model_name = "modified"
    builder = EvidencePredictionContextBuilder()
    assert builder.build(evidence=_default_evidence(), prediction=None) is None
    assert builder.build(evidence=_default_evidence(), prediction=context) is context
    assert not verify_prediction(None, context)


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "2.0"},
        {"generated_at": "2026-11-09T00:00:00"},
        {"predictions": []},
    ],
)
def test_invalid_context_contract(change):
    with pytest.raises(ValidationError):
        PredictionContext.model_validate({**_data(), **change})


@pytest.mark.parametrize(
    "field, value",
    [
        ("patient_id", "synthetic-other"),
        ("generated_at", "2026-11-10T00:00:01Z"),
        ("generated_at", "2026-01-04T00:00:00Z"),
        ("source_observation_ids", ["unknown-source"]),
    ],
)
def test_scope_time_and_source_checks(field, value):
    data = _data()
    if field in data:
        data[field] = value
    else:
        data["predictions"][0][field] = value
    with pytest.raises(AppError):
        EvidencePredictionContextBuilder().build(
            evidence=_default_evidence(), prediction=PredictionContext.model_validate(data)
        )


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("patient_id", "synthetic-other"),
        ("generated_at", "2026-11-08T00:00:00Z"),
        ("model_name", "synthetic-other-model"),
        ("model_version", "v2"),
        ("parameter", "Sodium"),
        ("current_value", "5.3"),
        ("predicted_value", "5.8"),
        ("unit", "mg/dL"),
        ("prediction_horizon", "31 days"),
        ("threshold", "6.1"),
        ("uncertainty", {"lower": "4.6", "upper": "6.5"}),
        ("uncertainty", {"lower": "4.5", "upper": "6.6"}),
        ("source_observation_ids", ["other-source"]),
    ],
)
def test_verify_rejects_changed_field(field, replacement):
    data = _data()
    trusted = PredictionContext.model_validate(data)
    if field in data:
        data[field] = replacement
    else:
        data["predictions"][0][field] = replacement
    assert not verify_prediction(trusted, PredictionContext.model_validate(data))


@pytest.mark.parametrize("altered", [False, True])
async def test_graph_keeps_prediction_local_and_rejects_tampering(altered):
    data = _data()
    trusted = PredictionContext.model_validate(data)
    answer = VALID_ADJUDICATION
    if altered:
        data["predictions"][0]["threshold"] = "6.99"
        answer = json.dumps({**json.loads(VALID_ADJUDICATION), "prediction_context": data})
    service, providers, evidence = make_service(
        {
            "reasoner_a": [VALID_CANDIDATE],
            "final_adjudicator": [answer, answer],
        }
    )
    result = await service.run(
        evidence=evidence, question=QUESTION, request_id="stage10-test", prediction_context=trusted
    )
    assert result.status == ("verification_failed" if altered else "verified")
    assert result.prediction_context == trusted
    adjudicator = providers["final_adjudicator"]
    assert adjudicator.calls == (2 if altered else 1)
    for provider in providers.values():
        assert all(
            "synthetic-model" not in request.model_dump_json() for request in provider.requests
        )


@pytest.mark.integration
async def test_prediction_persistence_is_scoped_and_has_patient_fk(sessions):
    snapshot = PredictionContext.model_validate(_data())
    repository = PredictionRepository(sessions.sessionmaker)
    with pytest.raises(IntegrityError):
        await repository.add(snapshot)
    async with sessions.sessionmaker.begin() as session:
        session.add(PatientModel(id=snapshot.patient_id))
    context_id = await repository.add(snapshot)
    key = {"context_id": context_id, "patient_id": snapshot.patient_id, "as_of": GENERATED}
    assert await repository.get(**key) == snapshot
    assert await repository.get(**{**key, "patient_id": "synthetic-other"}) is None
    assert await repository.get(**{**key, "as_of": GENERATED - timedelta(seconds=1)}) is None
    async with sessions.sessionmaker.begin() as session:
        await session.execute(delete(PatientModel).where(PatientModel.id == snapshot.patient_id))
    assert await repository.get(**key) is None
