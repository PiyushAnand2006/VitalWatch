"""Merge the caller's synthetic replay (vitals + temporal sepsis risk) into the evidence package.

Linkage is the patient ID itself: only a replay patient's own frames are used, and only
hours the caller's replay clock has already reached (no future data).
"""

from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from app.core.exceptions import AppError
from app.schemas.evidence import (
    EvidencePackage,
    EvidenceSource,
    ObservationStatus,
    ParsedObservation,
    TemporalContext,
)
from app.schemas.replay import PatientHour
from app.services.replay import Replay

VITAL_NAMES = {
    "HR": "Heart rate",
    "O2Sat": "Oxygen saturation",
    "Temp": "Temperature",
    "SBP": "Systolic blood pressure",
    "DBP": "Diastolic blood pressure",
    "Resp": "Respiratory rate",
}
RISK_NAME = "Sepsis risk"
TREND_HOURS = 3


def merge_replay_evidence(
    evidence: EvidencePackage, replay: Replay, patient_id: str
) -> EvidencePackage:
    """Return the package with replay observations added, or unchanged for non-replay IDs."""

    try:
        history = replay.history(patient_id)
    except AppError:
        return evidence
    current = history[-1]
    earlier = next((row for row in history if row.hour >= current.hour - TREND_HOURS), current)
    rows = [earlier, current] if earlier is not current else [current]
    info = replay.info
    created = datetime.now(UTC)
    observations: list[ParsedObservation] = []
    sources: list[EvidenceSource] = []
    for row in rows:
        source = _source(replay, patient_id, row, created)
        sources.append(source)
        for key, name in VITAL_NAMES.items():
            value = row.vitals.get(key)
            if value is not None:
                observations.append(
                    _observation(source, row.hour, name, f"{value:g}", info.units.get(key))
                )
        observations.append(
            _observation(
                source,
                row.hour,
                RISK_NAME,
                f"{row.score * 100:.1f}",
                "%",
                threshold=f"{info.threshold * 100:.1f}",
            )
        )
    context = TemporalContext(
        model=info.model,
        model_version=info.version,
        horizon_hours=info.horizon_hours,
        alert_threshold_percent=f"{info.threshold * 100:.1f}",
        current_hour=current.hour,
        model_alert=current.alert,
        vital_sign_rule_alert=current.rule_alert,
    )
    return evidence.model_copy(
        update={
            "observations": [*evidence.observations, *observations],
            "sources": [*evidence.sources, *sources],
            "temporal_context": context,
        }
    )


def _source(replay: Replay, patient_id: str, row: PatientHour, created: datetime) -> EvidenceSource:
    key = f"{replay.session_id}:{patient_id}:{row.hour}"
    return EvidenceSource(
        document_id=uuid5(NAMESPACE_URL, f"vitalwatch-replay:{replay.session_id}:{patient_id}"),
        chunk_id=f"replay-h{row.hour}",
        page_number=row.hour,
        content_hash=sha256(key.encode()).hexdigest(),
        method="synthetic_replay",
        quality="high",
        document_created_at=created,
        score=1.0,
    )


def _observation(
    source: EvidenceSource,
    hour: int,
    name: str,
    value: str,
    unit: str | None,
    *,
    threshold: str | None = None,
) -> ParsedObservation:
    digest = sha256(f"{source.content_hash}:{name}".encode()).hexdigest()[:24]
    outside = None if threshold is None else Decimal(value) >= Decimal(threshold)
    return ParsedObservation(
        evidence_id=f"ev_{digest}",
        raw_name=name,
        canonical_name=name,
        value_lexeme=value,
        value_decimal=Decimal(value),
        unit_lexeme=unit,
        # The alert threshold is carried as the upper bound so claims may cite it exactly.
        reference_range_lexeme=f"alert threshold {threshold} %" if threshold else None,
        reference_low_lexeme="0" if threshold else None,
        reference_high_lexeme=threshold,
        reference_low=Decimal(0) if threshold else None,
        reference_high=Decimal(threshold) if threshold else None,
        reference_unit_lexeme="%" if threshold else None,
        outside_reference_range=outside,
        status=ObservationStatus.EXPLICIT,
        flags=[],
        replay_hour=hour,
        source=source,
    )
