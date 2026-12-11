"""Immutable, versioned handoff for future Part 1 model outputs."""

from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.common import AwareDatetime

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Number = Annotated[Decimal, Field(allow_inf_nan=False, max_digits=32, decimal_places=16)]


class PredictionUncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    lower: Number
    upper: Number

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("uncertainty bounds must be ordered")
        return self


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    parameter: Label
    current_value: Number
    predicted_value: Number
    unit: Label
    prediction_horizon: str = Field(pattern=r"^[1-9][0-9]{0,5} (?:minutes?|hours?|days?|weeks?)$")
    threshold: Number | None = None
    uncertainty: PredictionUncertainty | None = None
    source_observation_ids: tuple[Label, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def check_sources_and_interval(self) -> Self:
        if len(set(self.source_observation_ids)) != len(self.source_observation_ids):
            raise ValueError("source observation IDs must be unique")
        if self.uncertainty is not None and not (
            self.uncertainty.lower <= self.predicted_value <= self.uncertainty.upper
        ):
            raise ValueError("predicted value must be inside its uncertainty interval")
        return self


class PredictionContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["1.0"]
    patient_id: Label
    generated_at: AwareDatetime
    model_name: Label
    model_version: Label
    predictions: tuple[Prediction, ...] = Field(min_length=1, max_length=64)
