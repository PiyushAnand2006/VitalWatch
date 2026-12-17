"""Score seeded synthetic stays with the local v1 artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .evaluation import rule_score, sustained
from .forecast import forecast_inputs
from .recurrent import VARIANTS, RiskRNN, inputs
from .temporal import HORIZON, UNITS, VERSION, VITALS, make_features

WARMUP = 48
HOURS = 24


_DELTA_BOUNDS = {
    "stable": (
        (25.0, 25.0), (-5.0, -5.0), (1.5, 1.5), (-22.0, -22.0), (-14.0, -14.0), (9.0, 9.0)
    ),
    "transient": (
        (28.0, 42.0), (-8.0, -5.0), (1.4, 2.3), (-34.0, -22.0), (-22.0, -14.0), (8.0, 14.0)
    ),
    "oscillating": (
        (26.0, 40.0), (-9.0, -5.0), (1.4, 2.2), (-34.0, -22.0), (-22.0, -14.0), (8.0, 14.0)
    ),
    "moderate": (
        (30.0, 44.0), (-9.0, -6.0), (1.6, 2.5), (-38.0, -26.0), (-24.0, -16.0), (10.0, 15.0)
    ),
    "acute": (
        (44.0, 62.0), (-12.0, -8.0), (2.4, 3.5), (-54.0, -40.0), (-33.0, -24.0), (14.0, 21.0)
    ),
    "severe": (
        (52.0, 70.0), (-14.0, -9.0), (2.7, 3.8), (-60.0, -44.0), (-35.0, -26.0), (16.0, 23.0)
    ),
}


def _trajectory(rng, t: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "stable":
        pattern = np.full(len(t), rng.uniform(-0.05, 0.08))
    elif kind == "transient":
        peak = rng.uniform(-1.0, 8.0)
        width = rng.uniform(9.0, 15.0)
        pattern = np.clip(1 - np.abs(t - peak) / width, 0, 1)
    elif kind == "oscillating":
        phase = rng.uniform(0.0, 6.0)
        period = rng.uniform(1.8, 3.2)
        pattern = (1 + np.sin((t - phase) / period)) / 2
    else:
        onset_range = (-2.0, 7.0) if kind == "moderate" else (-6.0, 4.0)
        ramp_range = (8.0, 15.0) if kind == "moderate" else (7.0, 13.0)
        onset = rng.uniform(*onset_range)
        ramp = rng.uniform(*ramp_range)
        pattern = np.clip((t - onset) / ramp, 0, 1)
    change = np.array([rng.uniform(low, high) for low, high in _DELTA_BOUNDS[kind]])
    return pattern, change


def synthetic_stays(seed: int = 42):
    """Build varied synthetic trajectories; an explicit seed keeps runs reproducible."""
    rng = np.random.default_rng(seed)
    hour = np.arange(1, WARMUP + HOURS + 1)
    t = hour - WARMUP
    patient_ids = [f"S0{i}" for i in range(1, 7)]
    archetypes = list(_DELTA_BOUNDS)
    rng.shuffle(archetypes)
    missing_patient = str(rng.choice(patient_ids))
    stays = []
    for patient_id, kind in zip(patient_ids, archetypes, strict=True):
        sbp0 = rng.uniform(112.0, 136.0)
        start = np.array(
            [
                rng.uniform(70.0, 94.0),
                rng.uniform(95.5, 99.5),
                rng.uniform(36.3, 37.3),
                sbp0,
                min(sbp0 - 25.0, rng.uniform(62.0, 82.0)),
                rng.uniform(14.0, 19.5),
            ]
        )
        pattern, change = _trajectory(rng, t, kind)
        noise = rng.normal(size=(len(t), 6)) * [2.2, 0.5, 0.12, 2.5, 1.5, 1.1]
        values = start + pattern[:, None] * change + noise
        values[:, 0] = values[:, 0].clip(40.0, 185.0)
        values[:, 1] = values[:, 1].clip(70.0, 100.0)
        values[:, 2] = values[:, 2].clip(34.0, 41.5)
        values[:, 3] = values[:, 3].clip(55.0, 200.0)
        values[:, 4] = np.minimum(values[:, 4].clip(30.0, 130.0), values[:, 3] - 10.0)
        values[:, 5] = values[:, 5].clip(8.0, 45.0)
        stay = pd.DataFrame(values, columns=VITALS).round(1)
        temp_phase = int(rng.integers(0, 4))
        stay.loc[(t < 1) & (hour % 4 != temp_phase), "Temp"] = np.nan
        if kind in ("acute", "severe"):
            stay.loc[hour % 4 != temp_phase, "Temp"] = np.nan
        if patient_id == missing_patient:
            stay.loc[(t >= 3) & (t <= 7), ["Temp", "SBP", "DBP"]] = np.nan
            stay.loc[t == 5, "O2Sat"] = np.nan
        stays.append(stay.assign(patient_id=patient_id, ICULOS=hour))
    return pd.concat(stays, ignore_index=True)


def describe(current, earlier):
    changes = []
    for key, label, unit in (("HR", "Heart rate", "bpm"), ("O2Sat", "Oxygen saturation", "%")):
        a, b = earlier[key], current[key]
        if a is not None and b is not None:
            changes.append(f"{label} went from {a:g} to {b:g} {unit} over 3 hours.")
    labels = (
        "heart rate",
        "oxygen saturation",
        "temperature",
        "systolic pressure",
        "diastolic pressure",
        "respiratory rate",
    )
    missing = [label for key, label in zip(VITALS, labels, strict=True) if current[key] is None]
    if missing:
        changes.append("No reading for " + ", ".join(missing) + ".")
    return " ".join(changes)


def score_stays(rows, directory: Path):
    """Run one forward-only pass per patient. Each output depends only on its prefix."""
    settings = json.loads((directory / "settings.json").read_text())
    schema = json.loads((directory / "schema.json").read_text())
    name = settings["selected"]
    threshold = settings["thresholds"][name]
    if (
        schema["version"] != VERSION
        or schema["horizon_hours"] != HORIZON
        or schema["units"] != dict(zip(VITALS, UNITS, strict=True))
        or settings["alert_consecutive_hours"] != 2
        or name not in VARIANTS
        or not 0 < threshold < 1
    ):
        raise ValueError("Incompatible replay model settings")

    model = RiskRNN(name)
    model.load_state_dict(
        torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    scaler = joblib.load(directory / f"{name}_scaler.joblib")
    forecasts = joblib.load(directory / "forecasts.joblib")
    limits = joblib.load(directory / "references.joblib")["limits"]

    features = make_features(rows)
    x = scaler.transform(inputs(features, VARIANTS[name]))
    lengths = rows.groupby("patient_id", sort=False).size().tolist()
    stays = torch.from_numpy(np.nan_to_num(x)).float().split(lengths)
    with torch.inference_mode():
        scores = torch.cat([model(s[None])[0].sigmoid() for s in stays]).numpy()
    alerts = sustained(rows, scores).ge(threshold)
    rules = sustained(rows, rule_score(rows, limits)).ge(2)

    future_x = forecast_inputs(features.assign(patient_id=rows.patient_id))
    predictions = pd.DataFrame({v: forecasts[v].predict(future_x) for v in VITALS})
    vitals = rows[VITALS].astype(object).where(rows[VITALS].notna(), None).to_dict("records")
    frames = []
    for hour, group in rows[rows.ICULOS > WARMUP].groupby("ICULOS"):
        patients = []
        for i in group.index:
            patients.append(
                {
                    "patient_id": rows.at[i, "patient_id"],
                    "hour": int(hour),
                    "vitals": vitals[i],
                    "forecast": predictions.iloc[i].astype(float).round(2).to_dict(),
                    "score": float(scores[i]),
                    "score_change": float(scores[i] - scores[i - 1]),
                    "alert": bool(alerts[i]),
                    "rule_alert": bool(rules[i]),
                    "description": describe(vitals[i], vitals[i - 3]),
                }
            )
        frames.append(sorted(patients, key=lambda p: p["score"], reverse=True))
    return {
        "model": name,
        "version": VERSION,
        "threshold": threshold,
        "units": schema["units"],
        "horizon_hours": HORIZON,
        "warmup_hours": WARMUP,
        "frames": frames,
    }


def build_replay(directory: Path, seed: int = 42):
    return score_stays(synthetic_stays(seed), directory)
