"""Consistency verifier: internal contradictions and conflict preservation."""

from __future__ import annotations

from collections.abc import Mapping

from app.orchestration.verifiers.base import extract_measured_numbers
from app.schemas.orchestration import CandidateClaim, ReasoningCandidate, VerifierName
from app.schemas.orchestration import VerifierResult as Result
from app.schemas.privacy import MinimizedConflict, MinimizedObservation


def verify_consistency(
    *,
    claim: CandidateClaim,
    candidate: ReasoningCandidate,
    cited_observations: list[MinimizedObservation],
    payload_conflicts: list[MinimizedConflict],
) -> Result:
    """A value asserted for a source-conflicted lab must be surfaced as a conflict.

    Silently resolving a genuine source conflict is prohibited: a claim may state
    one source value only when the candidate also reports the conflict exists.
    """

    conflicted_values = {conflict.lab: set(conflict.values) for conflict in payload_conflicts}
    surfaced_labs = {conflict.lab for conflict in candidate.conflicts}
    for observation in cited_observations:
        values = conflicted_values.get(observation.lab)
        if not values or observation.value is None:
            continue
        asserted = {
            number.lexeme
            for number in extract_measured_numbers(claim.text)
            if number.has_decimal and number.lexeme == observation.value
        }
        if asserted and observation.lab not in surfaced_labs:
            return Result(
                verifier=VerifierName.CONSISTENCY,
                passed=False,
                reason_codes=["conflict_not_surfaced"],
            )
    return Result(verifier=VerifierName.CONSISTENCY, passed=True)


def find_internal_contradictions(
    candidate: ReasoningCandidate,
    ref_labs: dict[str, frozenset[str]],
    ref_values: dict[str, frozenset[tuple[str, str | None]]],
    ref_groups: Mapping[str, str],
) -> list[str]:
    """Detect one observation (or one source-conflict group) asserted with two values.

    Only (value, unit) pairs that exactly match a cited observation's own value
    count as assertions; reference-range bounds and other payload numbers are not
    competing value claims. Different values from separate, non-conflicting refs
    are a serial trend, not a contradiction. ``ref_groups`` maps each ref of a
    payload conflict to that conflict's group; any other ref is its own group.
    """

    asserted: dict[tuple[str, str], set[str]] = {}
    for claim in candidate.claims:
        for number in extract_measured_numbers(claim.text):
            if number.unit is None:
                continue
            pair = (number.lexeme, number.unit)
            for ref in claim.evidence_refs:
                if pair not in ref_values.get(ref, frozenset()):
                    continue
                for lab in ref_labs.get(ref, frozenset()):
                    key = (lab, ref_groups.get(ref, ref))
                    asserted.setdefault(key, set()).add(f"{number.lexeme} {number.unit}")
    return [
        f"{lab}: {', '.join(sorted(values))}"
        for (lab, _), values in asserted.items()
        if len(values) > 1
    ]
