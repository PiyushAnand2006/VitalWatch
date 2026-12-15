"""Six-hour numeric forecasting on matched observation pairs."""

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

if __package__:
    from .temporal import DATA, HORIZON, KEYS, VITALS
else:
    from temporal import DATA, HORIZON, KEYS, VITALS

FORECAST_COLUMNS = VITALS + [v + s for v in VITALS for s in ("_mean_6h", "_rate", "_elapsed")]


def forecast_inputs(rows):
    x = rows[FORECAST_COLUMNS].copy()
    x[VITALS] = rows.groupby("patient_id")[VITALS].ffill()
    return x


def forecast_data(split):
    rows = pd.read_parquet(DATA / f"{split}.parquet", columns=KEYS + FORECAST_COLUMNS)
    future = rows.groupby("patient_id")[VITALS].shift(-HORIZON)
    return forecast_inputs(rows), future


def forecast_metrics(vital, actual, last, predicted):
    results = []
    for name, values in (("persistence", last), ("ridge", predicted)):
        results.append(
            {
                "vital": vital,
                "model": name,
                "pairs": len(actual),
                "mae": mean_absolute_error(actual, values),
                "rmse": root_mean_squared_error(actual, values),
                "r2": r2_score(actual, values),
            }
        )
    return results
