"""Verify optional structured predictions against the trusted handoff."""

from app.schemas.prediction import PredictionContext


def verify_prediction(
    expected: PredictionContext | None, proposed: PredictionContext | None
) -> bool:
    """Providers may omit predictions; any supplied context must match every field."""
    return proposed is None or proposed == expected
