"""Per-user clocks over a shared, immutable set of synthetic predictions."""

import asyncio
import logging
import secrets
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import uuid4

from app.core.exceptions import AppError
from app.schemas.replay import ModelInfo, PatientHour, ReplayData, Snapshot

logger = logging.getLogger(__name__)
Command = Literal["start", "pause", "step", "reset", "speed"]


def _load(directory: Path, seed: int = 42) -> ReplayData:
    if not (directory / "settings.json").is_file():
        raise FileNotFoundError
    from ml.replay import build_replay

    return ReplayData.model_validate(build_replay(directory, seed=seed))


class Replay:
    def __init__(self, data: ReplayData, seed: int = 42) -> None:
        self.info = ModelInfo.model_validate(data.model_dump(exclude={"frames"}))
        self.frames = data.frames
        self.seed = seed
        self.session_id = uuid4()
        self.position = 0
        self.sequence = 0
        self.speed = 3.0
        self.next_tick: float | None = None
        self.changed = asyncio.Event()
        self.last_used = monotonic()

    def _sync(self) -> None:
        # Derive elapsed ticks even if no browser is connected.
        self.last_used = monotonic()
        if self.next_tick is None or self.last_used < self.next_tick:
            return
        ticks = 1 + int((self.last_used - self.next_tick) / self.speed)
        ticks = min(ticks, len(self.frames) - 1 - self.position)
        self.position += ticks
        self.sequence += ticks
        self.next_tick += ticks * self.speed
        if self.position == len(self.frames) - 1:
            self.next_tick = None

    def control(self, command: Command, speed: float | None = None) -> Snapshot:
        self._sync()
        if command == "reset":
            self.session_id = uuid4()
            self.position = self.sequence = 0
            self.next_tick = None
        elif command == "pause":
            self.next_tick = None
        elif command == "speed":
            assert speed is not None
            self.speed = speed
            if self.next_tick is not None:
                self.next_tick = self.last_used + self.speed
        elif self.position == len(self.frames) - 1:
            raise AppError(409, "replay_complete", "Reset the completed replay first.")
        elif command == "start":
            if self.next_tick is None:
                self.next_tick = self.last_used + self.speed
        elif command == "step":
            self.next_tick = None
            self.position += 1
        self.sequence += 1
        self.changed.set()
        self.changed = asyncio.Event()
        return self.snapshot()

    def reset_data(self, data: ReplayData, seed: int) -> Snapshot:
        self._sync()
        self.info = ModelInfo.model_validate(data.model_dump(exclude={"frames"}))
        self.frames = data.frames
        self.seed = seed
        self.session_id = uuid4()
        self.position = 0
        self.sequence += 1
        self.next_tick = None
        self.changed.set()
        self.changed = asyncio.Event()
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        self._sync()
        return Snapshot(
            session_id=self.session_id,
            sequence=self.sequence,
            status="completed"
            if self.position == len(self.frames) - 1
            else "running"
            if self.next_tick is not None
            else "paused",
            seconds_per_hour=self.speed,
            hour=self.info.warmup_hours + self.position + 1,
            end_hour=self.info.warmup_hours + len(self.frames),
            prediction=self.info,
            patients=self.frames[self.position],
        )

    def history(self, patient_id: str) -> list[PatientHour]:
        self._sync()
        result = [
            patient
            for frame in self.frames[: self.position + 1]
            for patient in frame
            if patient.patient_id == patient_id
        ]
        if not result:
            raise AppError(404, "unknown_demo_patient", "Unknown synthetic patient.")
        return result


class ReplayService:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.data: ReplayData | None = None
        self.lock = asyncio.Lock()
        self.sessions: dict[str, Replay] = {}

    async def _load_random(self, action: str) -> tuple[ReplayData, int]:
        seed = secrets.randbits(32)
        try:
            data = await asyncio.to_thread(_load, self.directory, seed)
        except Exception as exc:
            logger.error("Replay %s failed: %s", action, type(exc).__name__)
            raise AppError(
                503,
                "replay_unavailable",
                "Check the replay dependencies and trusted model bundle.",
            ) from None
        return data, seed

    async def session(self, user_id: str) -> Replay:
        now = monotonic()
        for key in list(self.sessions):
            if now - self.sessions[key].last_used > 3600:
                del self.sessions[key]
        if user_id not in self.sessions:
            async with self.lock:
                if user_id not in self.sessions:
                    if self.data is not None:
                        data, seed = self.data, 42
                    else:
                        data, seed = await self._load_random("initialization")
                    self.sessions[user_id] = Replay(data, seed)
        return self.sessions[user_id]

    async def reset(self, replay: Replay) -> Snapshot:
        if self.data is not None:
            return replay.control("reset")
        data, seed = await self._load_random("reset")
        return replay.reset_data(data, seed)
