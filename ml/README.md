# VitalWatch temporal models

These notebooks cover Part 1 of the project. They run separately from the FastAPI app and the language-model work in `finetune/`. No database or API keys are needed.

For simulation only, follow the [replay quickstart](../README.md#synthetic-replay). A standard clone includes the [v1 models and configuration](../models/temporal/v1/). Before training a new version, change `VERSION` in `temporal.py` to avoid overwriting tracked files.

## Statistical report · v1 · 14 December 2026

All five notebooks ran locally on CPU. The two PhysioNet files contained 1,552,210 hourly records across 40,336 patients. We stratified by source and ever-positive status with seed 42, assigning 28,235 patients to training, 6,050 to validation and 6,051 to test. Each patient appears in only one partition.

At each hour, the risk target was the first positive flag in the next six hours. We excluded 252,340 hours at or after the first flag or without enough follow-up to establish a negative. This left 1,299,870 eligible hours, including 14,079 positives. The separate numeric forecasts used observed six-hour pairs across the entire stay.

### Risk models

We fit preprocessing on training patients, compared models by hourly validation average precision (AP), and froze thresholds before evaluating the test patients. For the neural networks we used AdamW, a 48-unit hidden layer, batches of 128 stays and early stopping after three epochs without improvement. Best epochs were 17 for LSTM, 16 for GRU, 13 for the timing variant and 19 for the patient-baseline variant.

The test set had 5,988 eligible patients and 194,346 eligible hours. Only 2,144 hours (1.10%) were positive. Accuracy, precision and recall below are hourly. Each alert required two consecutive scores above or equal to the cutoff. Patient sensitivity counts patients with at least one alert during their positive window. The last column counts false alert-hours per 24 eligible hours, including repeats.

| Model or policy | Accuracy | AUROC | AP | Precision | Recall | Patient sensitivity | False hours/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always negative | 98.897% | 0.500 | 1.10% | — | 0% | 0% | 0 |
| Fixed rule | 96.734% | 0.547 | 1.24% | 1.37% | 2.75% | 9.55% | 0.526 |
| Current-only logistic | 97.027% | 0.600 | 1.64% | 2.29% | 4.06% | 8.22% | 0.459 |
| Temporal logistic | 96.844% | 0.650 | 2.29% | 3.39% | 6.76% | 10.88% | 0.511 |
| XGBoost | 97.025% | 0.692 | 2.62% | 4.23% | 7.84% | 12.47% | 0.470 |
| LSTM | 97.050% | 0.763 | 5.48% | 9.19% | 18.84% | 22.55% | 0.493 |
| GRU | 97.009% | 0.760 | 5.57% | 8.77% | 18.19% | 22.02% | 0.501 |
| GRU with masks and timing | 97.333% | 0.785 | 5.37% | 9.21% | 16.00% | 19.63% | 0.418 |
| **GRU with patient baselines** | **97.240%** | **0.791** | **5.59%** | **9.77%** | **18.24%** | **23.61%** | **0.446** |
| Timing GRU tuned for accuracy | 98.894% | 0.785 | 5.37% | 33.33% | 0.23% | 0.53% | 0.001 |

**Early warning.** The patient-baseline GRU led validation with 5.90% AP. At the validation-selected cutoff of 0.081324 it detected 89 of 377 positive patients (95% Wilson interval 19.60%–28.15%). It produced 391 true and 3,610 false alert-hours, missing 1,753 positive hours. Median lead time among detected patients was six hours before the dataset flag. Its Brier score was 0.01085 compared with 0.01091 for constant training prevalence.

**Accuracy search.** We searched all distinct sustained score cutoffs for each trained classifier on validation patients. Ties favored more true positives, then higher AP. The timing GRU won at 0.343330. On test it detected five positive hours and produced ten false positive hours, five more total errors than always predicting negative. Both policies are saved in `settings.json`. The early-warning model remains the default.

**Failure analysis.** Among stays with at most 24 eligible hours, the default model missed all 782 positive hours. AP fell from 5.82% with at most two missing vitals to 4.58% with three or more missing. Performance may depend on recording patterns and history length. This split does not establish generalization to a new hospital.

### Six-hour numeric forecasts

Mean absolute error on matching measured pairs decreased for every vital. Each ridge model was fit independently. Errors use the units shown.

| Vital | Pairs | Last value MAE | Ridge MAE | Ridge RMSE | Ridge R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heart rate (bpm) | 175,084 | 8.279 | 7.769 | 10.756 | 0.608 |
| Oxygen saturation (percentage points) | 168,399 | 1.862 | 1.717 | 2.603 | 0.256 |
| Temperature (°C) | 63,050 | 0.487 | 0.428 | 0.581 | 0.391 |
| Systolic pressure (mmHg) | 164,694 | 15.012 | 13.030 | 16.995 | 0.456 |
| Diastolic pressure (mmHg) | 130,760 | 8.450 | 7.342 | 10.099 | 0.462 |
| Respiratory rate (breaths/min) | 162,985 | 3.656 | 3.139 | 4.215 | 0.311 |

The archive's `reports/` directory contains the full validation and test tables, calibration plot, robustness breakdown and numeric forecast results.

## Start locally

From the repository root in PowerShell, create an isolated environment. The existing combined data files are already in the expected directory on this machine.

```powershell
py -3.12 -m venv ml/.venv
ml/.venv/Scripts/python.exe -m pip install -r ml/requirements.txt
ml/.venv/Scripts/python.exe -m jupyter lab ml
```

In VS Code, select the same Python environment as your notebook kernel. Run each notebook top to bottom in a fresh kernel. Shut down finished kernels to free memory. A CUDA-enabled PyTorch installation speeds up notebook 03. CPU works too.

| Order | Notebook | Result |
| --- | --- | --- |
| 01 | [Prepare data](01_prepare_data.ipynb) | Audit, patient split, six-hour labels and 121 causal features |
| 02 | [Tabular risk](02_tabular_risk.ipynb) | Prevalence, fixed rule, current-only and full logistic regression, XGBoost |
| 03 | [Sequence risk](03_sequence_risk.ipynb) | Optional LSTM, GRU, GRU with masks and timing, GRU with additional baseline deviations |
| 04 | [Forecast vitals](04_forecast_vitals.ipynb) | Optional six-hour persistence and ridge forecasts for each vital |
| 05 | [Evaluate and export](05_evaluate_export.ipynb) | Validation selection, held-out metrics, calibration plot and model ZIP |

For the core comparison, run **01 → 02 → 05**. For the full comparison, finish both optional notebooks before opening the test section of 05. Notebook 05 auto-detects optional outputs for the current version. Rerunning the same version replaces files. Change `VERSION` in [temporal.py](temporal.py) and restart kernels before beginning a different run to avoid mixing artifacts.

## Inputs and outputs

Supply the [PhysioNet/CinC 2019 v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) combined CSVs with one row per consecutive ICU hour. Keep the original units and the columns `patient_id, ICULOS, HR, O2Sat, Temp, SBP, DBP, Resp, SepsisLabel`. IDs must be unique across sources. The local dataset includes an ODbL license file. Follow the source terms when moving data.

```text
data/processed/csv/combined/
    training_setA.csv
    training_setB.csv
data/processed/temporal/v1/    # splits, features, predictions, audits and reports
models/temporal/v1/            # fitted pipelines, weights, scalers and settings
models/temporal/vitalwatch_v1.zip
```

Retrieve the ZIP after notebook 05. It includes the preprocessing helpers, feature schema, trained files, decision thresholds, package versions and aggregate evaluation reports. The selected risk model is recorded in `settings.json`. Keep the extracted files together. Only load trusted joblib and PyTorch files. Patient rows and split assignments stay outside the export. Clear notebook outputs before sharing source.

## Interpretation

The pitch defines the risk target as the first positive **dataset flag** in the next six hours. PhysioNet already advances the flag by six hours relative to its reference onset. Lead times are measured to that flag. They cannot be interpreted as hours of clinical warning. The separate numeric targets use observed readings exactly six hours ahead.

The 70/15/15 patient split, 0.5 false alert-hours per monitored day, two consecutive high hours and 0.005 average precision tie margin are experimental choices. Review them before training. These are retrospective benchmarks for a research demo. No clinical deployment or backend integration is included.
