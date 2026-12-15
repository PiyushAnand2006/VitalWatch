"""Public, synthetic-only replay messages."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class PlaybackSpeed(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds_per_hour: float = Field(ge=0.25, le=60, strict=True)


class PatientHour(BaseModel):
    patient_id: str
    data_origin: Literal["synthetic"] = "synthetic"
    hour: int
    vitals: dict[str, FiniteFloat | None]
    forecast: dict[str, FiniteFloat]
    score: float = Field(ge=0, le=1)
    score_change: FiniteFloat
    alert: bool
    rule_alert: bool
    description: str


class ModelInfo(BaseModel):
    model: str
    version: str
    threshold: float = Field(gt=0, lt=1)
    units: dict[str, str]
    horizon_hours: int
    warmup_hours: int


class ReplayData(ModelInfo):
    frames: list[list[PatientHour]] = Field(min_length=1)


class Snapshot(BaseModel):
    event: Literal["snapshot"] = "snapshot"
    data_origin: Literal["synthetic"] = "synthetic"
    session_id: UUID
    sequence: int
    status: Literal["running", "paused", "completed"]
    seconds_per_hour: float
    hour: int
    end_hour: int
    prediction: ModelInfo
    patients: list[PatientHour]
