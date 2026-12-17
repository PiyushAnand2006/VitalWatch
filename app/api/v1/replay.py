"""Authenticated controls and a read-only stream for synthetic patients."""

import asyncio
from contextlib import suppress
from time import monotonic
from typing import Annotated, Literal, cast

from anyio import CancelScope
from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect

from app.core.auth import AuthenticatedUser, decode_access_token, get_current_user
from app.core.config import AppEnvironment
from app.core.exceptions import AppError
from app.schemas.replay import PatientHour, PlaybackSpeed, Snapshot
from app.services.replay import Replay, ReplayService

router = APIRouter(tags=["synthetic replay"])


async def current_replay(
    request: Request, user: Annotated[AuthenticatedUser, Depends(get_current_user)]
) -> Replay:
    service: ReplayService = request.app.state.replay
    return await service.session(user.session_id or user.user_id)


Session = Annotated[Replay, Depends(current_replay)]


@router.get("/replay/patients")
async def patients(session: Session) -> Snapshot:
    return session.snapshot()


@router.get("/replay/patients/{patient_id}/history")
async def history(patient_id: str, session: Session) -> list[PatientHour]:
    return session.history(patient_id)


@router.post("/replay/speed")
async def speed(body: PlaybackSpeed, session: Session) -> Snapshot:
    return session.control("speed", body.seconds_per_hour)


@router.post("/replay/{command}")
async def control(
    command: Literal["start", "pause", "step", "reset"],
    request: Request,
    session: Session,
) -> Snapshot:
    if command == "reset":
        service = cast(ReplayService, request.app.state.replay)
        return await service.reset(session)
    return session.control(command)


async def _stream(
    socket: WebSocket,
    session: Replay,
    token: str,
    secret: bytes,
    allow_non_expiring: bool,
) -> None:
    sent = None
    while True:
        decode_access_token(token, secret, allow_non_expiring=allow_non_expiring)
        snapshot = session.snapshot()
        changed = session.changed
        # A timer can wake slightly early on Windows. Emit only new state.
        revision = (snapshot.session_id, snapshot.sequence)
        if revision != sent:
            await socket.send_json(snapshot.model_dump(mode="json"))
            sent = revision
        timeout = 15.0
        if session.next_tick is not None:
            timeout = min(timeout, max(0.02, session.next_tick - monotonic()))
        # Recheck credentials even when paused.
        with suppress(TimeoutError):
            await asyncio.wait_for(changed.wait(), timeout)


@router.websocket("/ws/replay")
async def replay_stream(socket: WebSocket) -> None:
    await socket.accept()
    try:
        # Browser WebSockets cannot set Authorization. Keep credentials out of URLs.
        first = await asyncio.wait_for(socket.receive(), timeout=5)
        if first["type"] == "websocket.disconnect":
            return
        token = first.get("text")
        if not isinstance(token, str) or len(token) > 4096:
            await socket.close(code=4401)
            return
        secret = socket.app.state.settings.app_secret_key.get_secret_value().encode()
        allow_non_expiring = socket.app.state.settings.app_env is AppEnvironment.DEVELOPMENT
        user = decode_access_token(token, secret, allow_non_expiring=allow_non_expiring)
        service = cast(ReplayService, socket.app.state.replay)
        session = await service.session(user.session_id or user.user_id)
        stream = asyncio.create_task(_stream(socket, session, token, secret, allow_non_expiring))
        incoming = asyncio.create_task(socket.receive())
        try:
            done, _ = await asyncio.wait({stream, incoming}, return_when=asyncio.FIRST_COMPLETED)
            if stream in done:
                stream.result()
            elif incoming.result()["type"] != "websocket.disconnect":
                await socket.close(code=1008)
        finally:
            for task in (stream, incoming):
                task.cancel()
            # Let both tasks finish cleanup if the ASGI scope closes concurrently.
            with CancelScope(shield=True):
                await asyncio.gather(stream, incoming, return_exceptions=True)
    except TimeoutError:
        await socket.close(code=4401)
    except AppError as exc:
        await socket.close(code=4401 if exc.status_code == 401 else 1013)
    except WebSocketDisconnect:
        return
