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


def synthetic_stays(seed: int = 42):
    """Build varied synthetic trajectories; an explicit seed keeps runs reproducible."""
    rng = np.random.default_rng(seed)
    hour = np.arange(1, WARMUP + HOURS + 1)
    t = hour - WARMUP
    patterns = {
        "S01": np.zeros(len(t)),
        "S02": np.clip((t - 1) / 9, 0, 1),
        "S03": np.clip(1 - np.abs(t) / 14, 0, 1),
        "S04": ((t >= 6) & (t < 10)).astype(float),
        "S05": np.clip(t / 20, 0, 1),
        "S06": (1 + np.sin(t / 2)) / 2,
    }
    patient_ids = list(patterns)
    scenario_ids = patient_ids.copy()
    rng.shuffle(scenario_ids)
    start = np.array([80, 98, 36.8, 122, 76, 17])
    change = np.array([32, -7, 1.9, -30, -18, 12])
    missing_patient = str(rng.choice(patient_ids))
    stays = []
    for patient_id, scenario_id in zip(patient_ids, scenario_ids, strict=True):
        pattern = patterns[scenario_id]
        noise = rng.normal(size=(len(t), 6)) * [2, 0.4, 0.1, 2, 1, 1]
        severity = rng.uniform(0.75, 1.35)
        values = start + pattern[:, None] * change * severity + noise
        values[:, 1] = values[:, 1].clip(0, 100)
        stay = pd.DataFrame(values, columns=VITALS).round(1)
        stay.loc[(t < 1) & (hour % 4 != 1), "Temp"] = np.nan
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
