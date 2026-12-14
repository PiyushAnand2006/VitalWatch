"""Shared data contract for offline VitalWatch experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VERSION = "v1"
SEED = 42
HORIZON = 6
VITALS = ["HR", "O2Sat", "Temp", "SBP", "DBP", "Resp"]
UNITS = ["bpm", "%", "deg C", "mmHg", "mmHg", "breaths/min"]
KEYS = ["patient_id", "ICULOS"]
SOURCE = ROOT / "data/processed/csv/combined"
DATA = ROOT / "data/processed/temporal" / VERSION
MODELS = ROOT / "models/temporal" / VERSION


def read_cohort():
    parts = []
    for site in ("A", "B"):
        path = SOURCE / f"training_set{site}.csv"
        frame = pd.read_csv(
            path,
            usecols=KEYS + VITALS + ["SepsisLabel"],
            dtype={"patient_id": "string", **dict.fromkeys(VITALS, "float32")},
        )
        frame["site"] = site
        parts.append(frame)

    rows = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    if rows.empty or rows.patient_id.fillna("").str.strip().eq("").any():
        raise ValueError("Missing patient identifiers")
    if rows.groupby("patient_id").site.nunique().gt(1).any():
        raise ValueError("Overlapping patient identifiers between sites")
    if not rows.SepsisLabel.isin([0, 1]).all():
        raise ValueError("Expected a binary label at every hour")
    if not (rows.ICULOS.ge(1) & rows.ICULOS.mod(1).eq(0)).all():
        raise ValueError("ICULOS must contain positive whole hours")
    gaps = rows.groupby("patient_id").ICULOS.diff().dropna()
    if gaps.ne(1).any():
        raise ValueError("Duplicate or skipped hours. Inspect the source before windowing.")
    if np.isinf(rows[VITALS]).any().any() or not rows.O2Sat.dropna().between(0, 100).all():
        raise ValueError("Infinite measurement or oxygen saturation outside 0–100%")
    return rows


def risk_labels(rows):
    """Return nullable targets and the first positive hour for retrospective scoring."""
    patient = rows.patient_id
    hour = rows.ICULOS
    event = hour.where(rows.SepsisLabel.eq(1)).groupby(patient).transform("min")
    lead = event - hour
    observed = hour.groupby(patient).transform("max") - hour
    positive = lead.between(1, HORIZON)
    negative = (event.isna() | lead.gt(HORIZON)) & observed.ge(HORIZON)
    target = positive.astype("Int8").where(positive | negative)
    return pd.DataFrame({"target": target, "event_hour": event})


def make_features(rows):
    """Expects sorted, contiguous hourly histories. No labels are required."""
    patient = rows.patient_id
    values = rows[VITALS]
    groups = values.groupby(patient, sort=False)
    last = groups.ffill()
    hours = pd.DataFrame({name: rows.ICULOS for name in VITALS})
    measured_at = hours.where(values.notna()).groupby(patient).ffill()
    elapsed = hours - measured_at
    previous = last.groupby(patient).shift()
    interval = hours - measured_at.groupby(patient).shift()
    rate = (values - previous) / interval

    blocks = [
        values,
        values.isna().add_suffix("_missing"),
        elapsed.add_suffix("_elapsed"),
        (values - previous).add_suffix("_change"),
        rate.add_suffix("_rate"),
        values.isna().sum(axis=1).rename("missing_count"),
    ]
    for size in (3, 6, 12):
        window = groups.rolling(size, min_periods=1)
        for stat in ("mean", "min", "max", "std"):
            result = getattr(window, stat)().droplevel(0)
            blocks.append(result.add_suffix(f"_{stat}_{size}h").astype("float32"))
        if size == 6:
            counts = window.count().droplevel(0)
            length = (groups.cumcount() + 1).clip(upper=size)
            blocks.append((1 - counts.div(length, axis=0)).add_suffix("_missing_6h"))
            baseline = window.mean().droplevel(0).groupby(patient).shift()
            blocks.append((values - baseline).add_suffix("_deviation"))

    # Net direction over the last three hours, ignoring unobserved changes.
    trend = np.sign(rate).groupby(patient, sort=False).rolling(3, min_periods=1).sum()
    blocks.append(trend.droplevel(0).add_suffix("_direction_3h"))
    return pd.concat(blocks, axis=1).astype("float32")


def load_split(split, columns=None):
    rows = pd.read_parquet(DATA / f"{split}.parquet", columns=columns)
    return rows.loc[rows.target.notna()].reset_index(drop=True)
