"""Synthetic replay controls, release boundaries and authenticated streaming."""

import base64
import hashlib
import hmac
import json
import time
from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

from app.schemas.replay import ReplayData
from app.services import replay
from tests.conftest import TEST_SECRET

BASE = "/api/v1/replay"
WS = "/api/v1/ws/replay"


def token(subject="one", lifetime=300):
    def encode(raw):
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    header = encode(b'{"alg":"HS256","typ":"JWT"}')
    payload = encode(json.dumps({"sub": subject, "exp": int(time.time()) + lifetime}).encode())
    data = f"{header}.{payload}"
    signature = hmac.new(TEST_SECRET.encode(), data.encode(), hashlib.sha256).digest()
    return f"{data}.{encode(signature)}"


@pytest.fixture
def demo(client):
    client.app.state.replay.data = ReplayData(
        model="test",
        version="v1",
        threshold=0.1,
        units={"HR": "bpm"},
        horizon_hours=6,
        warmup_hours=48,
        frames=[
            [
                dict(
                    patient_id="S01",
                    hour=hour,
                    vitals={"HR": hour + 30},
                    forecast={"HR": 99},
                    score=0.01,
                    score_change=0.0,
                    alert=False,
                    rule_alert=False,
                    description="Synthetic reading.",
                )
            ]
            for hour in range(49, 53)
        ],
    )
    client.headers["Authorization"] = "Bearer " + token()
    return client


def test_auth_and_missing_models(client, tmp_path):
    client.app.state.replay.directory = tmp_path
    assert client.get(BASE + "/patients").status_code == 401
    for invalid in ("invalid", token(lifetime=-1)):
        with client.websocket_connect(WS) as socket:
            socket.send_text(invalid)
            with pytest.raises(WebSocketDisconnect) as error:
                socket.receive_json()
            assert error.value.code == 4401
    result = client.get(BASE + "/patients", headers={"Authorization": "Bearer " + token()})
    assert result.status_code == 503
    assert result.json()["error"]["code"] == "replay_unavailable"
    assert client.get("/api/v1/health").status_code == 200


def test_clock_and_history(demo, monkeypatch):
    now = 500.0
    monkeypatch.setattr(replay, "monotonic", lambda: now)
    path = BASE + "/patients/S01/history"
    first = demo.get(BASE + "/patients").json()
    assert first["status"] == "paused" and first["hour"] == 49
    assert len(demo.get(path).json()) == 1
    assert demo.get(BASE + "/patients/unknown/history").status_code == 404
    assert demo.post(BASE + "/speed", json={"seconds_per_hour": 0}).status_code == 422
    demo.post(BASE + "/start")
    now += 3.2
    assert demo.post(BASE + "/pause").json()["hour"] == 50
    now += 300
    assert demo.get(BASE + "/patients").json()["hour"] == 50
    assert demo.post(BASE + "/step").json()["hour"] == 51
    assert [r["hour"] for r in demo.get(path).json()] == [49, 50, 51]
    other = demo.get(BASE + "/patients", headers={"Authorization": "Bearer " + token("two")}).json()
    assert other["hour"] == 49 and other["session_id"] != first["session_id"]
    demo.post(BASE + "/start")
    now += 20
    assert demo.get(BASE + "/patients").json()["status"] == "completed"
    assert demo.post(BASE + "/step").status_code == 409
    reset = demo.post(BASE + "/reset").json()
    assert reset["session_id"] != first["session_id"] and len(demo.get(path).json()) == 1


def test_socket_ticks_and_reconnects(demo):
    response = demo.post(BASE + "/speed", json={"seconds_per_hour": 0.5})
    assert response.json()["seconds_per_hour"] == 0.5
    with demo.websocket_connect(WS) as socket:
        socket.send_text(token())
        initial = socket.receive_json()
        assert initial["data_origin"] == "synthetic"
        demo.post(BASE + "/start")
        assert socket.receive_json()["status"] == "running"
        tick = socket.receive_json()
        assert tick["hour"] == 50 and tick["sequence"] > initial["sequence"]
        assert socket.receive_json()["hour"] == 51
        paused = demo.post(BASE + "/pause").json()
    with demo.websocket_connect(WS) as socket:
        socket.send_text(token())
        assert socket.receive_json() == paused
        assert demo.post(BASE + "/reset").json() == socket.receive_json()


def test_bundled_replay_files():
    directory = Path("models/temporal/v1")
    selected = json.loads((directory / "settings.json").read_text())["selected"]
    for name in (
        "schema.json",
        "forecasts.joblib",
        "references.joblib",
        f"{selected}.pt",
        f"{selected}_scaler.joblib",
    ):
        assert (directory / name).is_file(), name


def test_local_models_are_causal(client):
    pytest.importorskip("pyarrow", reason="Install the replay extra to load v1 reference data")
    pytest.importorskip("pandas", reason="Install the replay extra for temporal features")
    from ml.replay import HOURS, WARMUP, score_stays, synthetic_stays

    client.headers["Authorization"] = "Bearer " + token()
    state = client.get(BASE + "/patients").json()
    assert len(state["patients"]) == 6 and state["end_hour"] == WARMUP + HOURS
    session = client.app.state.replay.sessions["one"]
    data = ReplayData.model_validate(
        {
            **session.info.model_dump(),
            "frames": session.frames,
        }
    )
    rows = synthetic_stays(seed=session.seed)
    for n in (1, 5, 12):
        prefix = rows[rows.ICULOS <= WARMUP + n].reset_index(drop=True)
        partial = ReplayData.model_validate(score_stays(prefix, client.app.state.replay.directory))
        for a, b in zip(partial.frames, data.frames[:n], strict=True):
            for left, right in zip(a, b, strict=True):
                assert left.patient_id == right.patient_id
                assert left.score == pytest.approx(right.score, abs=1e-6)
                assert left.forecast == pytest.approx(right.forecast, abs=0.011)
                assert left.alert == right.alert
    missing = next(p for p in data.frames[4] if p.vitals["Temp"] is None)
    assert missing.vitals["Temp"] is None and "No reading" in missing.description
    previous = {}
    max_score = 0.0
    for frame in data.frames:
        assert [p.score for p in frame] == sorted([p.score for p in frame], reverse=True)
        for patient in frame:
            max_score = max(max_score, patient.score)
            assert len(patient.forecast) == 6
            if patient.patient_id in previous:
                pair = (previous[patient.patient_id], patient.score)
                assert patient.alert == (min(pair) >= data.threshold)
            previous[patient.patient_id] = patient.score
    assert max_score > 0.20


def test_synthetic_stays_varies_by_seed_and_live_reset(client):
    pytest.importorskip("pyarrow", reason="Install the replay extra to load v1 reference data")
    pytest.importorskip("pandas", reason="Install the replay extra for temporal features")
    from ml.replay import synthetic_stays

    stays_a = synthetic_stays(seed=101)
    stays_b = synthetic_stays(seed=202)
    assert not stays_a.equals(stays_b)

    client.headers["Authorization"] = "Bearer " + token("live-reset")
    first = client.get(BASE + "/patients").json()
    session = client.app.state.replay.sessions["live-reset"]
    first_seed = session.seed

    reset = client.post(BASE + "/reset").json()
    assert reset["hour"] == 49
    assert reset["session_id"] != first["session_id"]
    assert session.seed != first_seed
