"""Local validation boundary for an optional prediction handoff."""

from datetime import UTC, datetime
from typing import Protocol

from app.core.exceptions import AppError
from app.schemas.evidence import EvidencePackage
from app.schemas.prediction import PredictionContext


class PredictionContextBuilder(Protocol):
    def build(
        self, *, evidence: EvidencePackage, prediction: PredictionContext | None
    ) -> PredictionContext | None: ...


class EvidencePredictionContextBuilder:
    """Resolve sources against the current authorized evidence, without predicting anything."""

    def build(
        self, *, evidence: EvidencePackage, prediction: PredictionContext | None
    ) -> PredictionContext | None:
        if prediction is None:
            return None
        as_of = evidence.as_of or datetime.now(UTC)
        if prediction.patient_id != evidence.patient_id or prediction.generated_at > as_of:
            raise AppError(
                400, "invalid_prediction_scope", "Prediction is outside the evidence scope."
            )
        observed_by_generation = {
            row.evidence_id
            for row in evidence.observations
            if row.source.document_created_at <= prediction.generated_at
            and (row.observed_date is None or row.observed_date <= prediction.generated_at.date())
        }
        if any(
            not observed_by_generation.issuperset(row.source_observation_ids)
            for row in prediction.predictions
        ):
            raise AppError(400, "invalid_prediction_sources", "Prediction sources are unavailable.")
        return prediction
