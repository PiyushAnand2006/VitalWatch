"""Replay vitals and sepsis risk join the evidence and reach the approved payload."""

from app.orchestration.context import build_verification_context
from app.schemas.privacy import PrivacyStatus
from app.schemas.replay import ReplayData
from app.services.replay import Replay
from app.services.temporal_evidence import RISK_NAME, merge_replay_evidence
from tests.privacy_fixtures import PATIENT_ID, make_evidence
from tests.unit.privacy.test_gate import DESTINATION, make_gate


def replay_at(hour: int) -> Replay:
    data = ReplayData(
        model="gru_baseline",
        version="v1",
        threshold=0.08,
        units={"HR": "bpm", "Temp": "deg C"},
        horizon_hours=6,
        warmup_hours=48,
        frames=[
            [
                dict(
                    patient_id=PATIENT_ID,
                    hour=h,
                    vitals={"HR": 100.0 + h - 49, "Temp": None if h == 53 else 37.5},
                    forecast={"HR": 99},
                    score=0.02 * (h - 48),
                    score_change=0.02,
                    alert=h >= 53,
                    rule_alert=False,
                    description="Synthetic reading.",
                )
            ]
            for h in range(49, 56)
        ],
    )
    replay = Replay(data)
    replay.position = hour - 49
    return replay


def test_merges_current_and_three_hours_earlier_without_future_data() -> None:
    merged = merge_replay_evidence(make_evidence(), replay_at(53), PATIENT_ID)

    replay_rows = [o for o in merged.observations if o.replay_hour is not None]
    assert {o.replay_hour for o in replay_rows} == {50, 53}  # hours 54-55 are in the future
    risk = {o.replay_hour: o for o in replay_rows if o.canonical_name == RISK_NAME}
    assert risk[53].value_lexeme == "10.0" and risk[53].unit_lexeme == "%"
    assert risk[53].reference_high_lexeme == "8.0" and risk[53].outside_reference_range is True
    assert risk[50].outside_reference_range is False
    # A missing vital is omitted, never invented.
    assert not [o for o in replay_rows if o.replay_hour == 53 and o.canonical_name == "Temperature"]
    assert merged.temporal_context.current_hour == 53 and merged.temporal_context.model_alert
    assert len(merged.observations) == len(replay_rows) + 1  # report evidence kept


def test_non_replay_patient_is_unchanged() -> None:
    evidence = make_evidence()
    assert merge_replay_evidence(evidence, replay_at(53), "demo-a") is evidence


async def test_replay_context_reaches_payload_even_for_a_named_lab_question() -> None:
    evidence = merge_replay_evidence(make_evidence(), replay_at(52), PATIENT_ID)
    gate, _, _ = make_gate()

    decision = await gate.prepare(
        evidence=evidence,
        question="Interpret the potassium result.",
        destination=DESTINATION,
        request_id="req-temporal",
    )

    assert decision.status is PrivacyStatus.APPROVED
    payload = decision.payload
    hours = {(o.lab, o.hour) for o in payload.observations}
    assert ("Potassium", None) in hours and (RISK_NAME, 52) in hours and (RISK_NAME, 49) in hours
    assert payload.temporal_context is not None and payload.temporal_context.current_hour == 52
    # Equal values at different hours resolve to their own evidence only.
    context = build_verification_context(payload, evidence)
    assert all(len(ids) == 1 for ids in context.token_map.values())
