# VitalWatch

VitalWatch is a research prototype for forecasting ICU vital signs, evaluating early warnings, and answering questions about patient documents. FastAPI streams synthetic patient timelines scored by locally trained models. A separate document service retrieves authorized evidence and links observations to their sources.

[Synthetic replay](#synthetic-replay) · [Benchmarks](#model-benchmarks) · [Run the notebooks](#run-the-notebooks) · [Start the API](#start-the-api) · [Backend guide](docs/backend.md)

> **Research use only.** The models have been evaluated retrospectively. They have not been validated for patient care. Use synthetic documents when testing the API.

**Frontend handoff** · [Design guide and acceptance checklist](design.md) · [Copy-ready implementation prompt](docs/frontend-prompt.md)

## How VitalWatch works

| Component | Input | Output |
| --- | --- | --- |
| [Early warning](ml/README.md) | Hourly measurements available through the prediction time | Probability of the first positive dataset flag in the next six hours |
| [Vital-sign forecasting](ml/04_forecast_vitals.ipynb) | Current and historical readings | Six independent estimates for measurements six hours ahead |
| [Document API](docs/backend.md) | Authorized PDF, DOCX, text or image files | Patient-scoped retrieval, cited observations and verification results |
| [Language-model experiment](finetune/finetuning_report.md) | Report text | Structured evidence extracted by a fine-tuned language model |

The document API accepts authorized prediction snapshots internally and can link replay vitals and sepsis risk when querying synthetic patient IDs (`S01`–`S06`). Synthetic replay uses no real patient records.

## Synthetic replay

The [trained v1 models](models/temporal/v1/) are included in a normal clone. Run the six-patient ICU simulation with Python 3.12 from PowerShell. No ZIP download, Git LFS or retraining is required.

```powershell
git clone https://github.com/PiyushAnand2006/VitalWatch.git
cd VitalWatch
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[replay]"
.\.venv\Scripts\python.exe -m app.cli replay
```

The terminal demo advances one simulated hour per second and needs no database, patient records or API credentials. It shows 24 hours after 48 hours of synthetic history. The review flag requires two consecutive scores at or above the saved cutoff.

For a dashboard client, [start the API](#start-the-api) with one worker and follow the [replay API guide](docs/backend.md#synthetic-replay). The WebSocket streams scores, vital signs, forecasts and plain-language changes. No frontend or sensor connection is required.

## Model benchmarks

### Six-hour early warning

The December 2026 run used **1,552,210 hourly records from 40,336 patients** in the [PhysioNet 2019 Challenge](https://physionet.org/content/challenge-2019/1.0.0/). We split patients into training, validation and test sets (70/15/15), keeping each patient's timeline together. We fit preprocessing on training patients and selected models and thresholds on validation patients.

The test set contained **194,346 eligible hours across 5,988 patients**. Only 2,144 hours were positive (1.10%). Predicting no events achieved the highest accuracy while missing every positive patient.

| Model or policy | Accuracy | AUROC | AP | Precision | Recall | F1 | Patients detected / 377 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant prevalence | 98.897% | 0.500 | 1.10% | — | 0.00% | 0.000 | 0 |
| Fixed vital-sign rule | 96.734% | 0.547 | 1.24% | 1.37% | 2.75% | 0.018 | 36 |
| Logistic regression, current values | 97.027% | 0.600 | 1.64% | 2.29% | 4.06% | 0.029 | 31 |
| Logistic regression, temporal features | 96.844% | 0.650 | 2.29% | 3.39% | 6.76% | 0.045 | 41 |
| XGBoost | 97.025% | 0.692 | 2.62% | 4.23% | 7.84% | 0.055 | 47 |
| LSTM | 97.050% | 0.763 | 5.48% | 9.19% | 18.84% | 0.124 | 85 |
| GRU | 97.009% | 0.760 | 5.57% | 8.77% | 18.19% | 0.118 | 83 |
| GRU with masks and elapsed time | 97.333% | 0.785 | 5.37% | 9.21% | 16.00% | 0.117 | 74 |
| **GRU with patient baselines** | 97.240% | 0.791 | 5.59% | 9.77% | 18.24% | 0.127 | 89 |
| Timing GRU, accuracy cutoff | 98.894% | 0.785 | 5.37% | 33.33% | 0.23% | 0.005 | 2 |

AUROC and average precision (AP) measure how well hourly scores rank events. The other hourly metrics use alerts that require two consecutive scores at or above the cutoff. The last column counts patients with at least one alert in their six-hour target window.

**Model selection.** The GRU with patient baselines achieved the highest validation AP (5.90%). It combines vital signs, missingness indicators, elapsed time since measurement and deviations from each patient's recent baseline. On test, it detected **89 of 377 positive patients** (23.61%, 95% Wilson interval 19.60%–28.15%) and produced 0.446 false alert-hours per monitored day.

**Accuracy trade-off.** A separate search over all validation cutoffs selected the timing-aware GRU. It detected 5 of 2,144 positive hours, compared with 391 for the default model. The two policies share the same requirement for consecutive scores.

**Limitations.** The default model missed all 782 positive hours in stays with at most 24 eligible hours. PhysioNet shifts the supplied flag six hours earlier than its reference onset. Warning times in this experiment refer to the first positive flag and cannot establish clinical lead time.

### Six-hour vital-sign forecasts

We compared the last observed value (persistence) with a separate ridge regression for each vital sign. Each pair includes a reading available at prediction time and an observed target exactly six hours later. Ridge reduced mean absolute error (MAE) and root mean squared error (RMSE) for all six signals. Both errors use the units shown.

| Vital sign | Pairs | Persistence MAE | Ridge MAE | Persistence RMSE | Ridge RMSE | Persistence R² | Ridge R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heart rate (bpm) | 175,084 | 8.279 | 7.769 | 11.883 | 10.756 | 0.522 | 0.608 |
| Oxygen saturation (percentage points) | 168,399 | 1.862 | 1.717 | 3.127 | 2.603 | -0.074 | 0.256 |
| Temperature (°C) | 63,050 | 0.487 | 0.428 | 0.686 | 0.581 | 0.151 | 0.391 |
| Systolic pressure (mmHg) | 164,694 | 15.012 | 13.030 | 19.988 | 16.995 | 0.248 | 0.456 |
| Diastolic pressure (mmHg) | 130,760 | 8.450 | 7.342 | 11.897 | 10.099 | 0.253 | 0.462 |
| Respiratory rate (breaths/min) | 162,985 | 3.656 | 3.139 | 5.101 | 4.215 | -0.009 | 0.311 |

See the [statistical report](ml/README.md) for eligibility rules, checkpoint selection, calibration and error analysis.

### Document extraction experiment

The [fine-tuning report](finetune/finetuning_report.md) compares Qwen2.5-1.5B-Instruct with its fine-tuned adapter on 95 held-out examples (50 ELMTEX and 45 synthetic). These results come from the report's 768-token evaluation. They measure document extraction separately from the ICU prediction tasks.

| Metric | Base model | Fine-tuned model |
| --- | ---: | ---: |
| Field precision | 0.007 | 0.664 |
| Field recall | 0.002 | 0.524 |
| Field F1 | 0.003 | 0.561 |
| Valid JSON | 85.3% | 97.9% |
| Schema compliance | 0.0% | 96.8% |
| Value preservation | 5.4% | 66.6% |
| Unit preservation | 70.3% | 39.4% |
| Median latency | 18.391 s | 44.167 s |

Fine-tuning improved field extraction and schema compliance. Unit preservation fell and median latency more than doubled. Extracted values and units still require source verification.

## Run the notebooks

The [training guide](ml/README.md#start-locally) describes the Python environment, input CSV format and output directories. The notebooks run without a database or provider keys.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 01 | [Prepare data](ml/01_prepare_data.ipynb) | Audit the inputs, assign patient splits and build 121 features from current and past readings |
| 02 | [Train tabular models](ml/02_tabular_risk.ipynb) | Compare reference policies, logistic regression and XGBoost |
| 03 | [Train recurrent models](ml/03_sequence_risk.ipynb) | Compare LSTM and three GRU variants |
| 04 | [Forecast vital signs](ml/04_forecast_vitals.ipynb) | Fit six ridge regressions and compare them with persistence |
| 05 | [Evaluate and export](ml/05_evaluate_export.ipynb) | Freeze thresholds, evaluate held-out patients and package the results |

For the complete benchmark, run all five notebooks in order. Notebook 05 creates a local ZIP with weights, scalers, feature definitions, thresholds and aggregate reports. The repository includes the v1 model files and excludes patient records, row-level predictions and ZIP exports. Change the run version before training to preserve the bundled models.

## Start the API

Use Python 3.11 or newer, PostgreSQL with pgvector, and Tesseract for scanned documents. From the repository root in Windows PowerShell, create a separate backend environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m spacy download en_core_web_sm
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Save the generated secret as `APP_SECRET_KEY` in `.env` and set `DATABASE_URL` to the PostgreSQL database. Apply migrations, then start the service using the Windows selector event loop.

```powershell
python -m alembic upgrade head
python -m app.run
```

Check [readiness](http://127.0.0.1:8000/api/v1/ready) and open [Swagger UI](http://127.0.0.1:8000/docs) when `API_DOCS_ENABLED=true`. The first use of the local embedding model may download its weights.

### API reference

All routes below use the `/api/v1` prefix. Patient routes require a bearer token and a server-side grant for the requested patient.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health`, `/ready`, `/providers` | Check service health, readiness and provider configuration |
| GET, POST | `/patients/{patient_id}/documents` | List or upload documents |
| GET, DELETE | `/patients/{patient_id}/documents/{document_id}` | Inspect or delete a document |
| POST | `/patients/{patient_id}/documents/{document_id}/reprocess` | Queue a document for reprocessing |
| POST | `/patients/{patient_id}/retrieve` | Retrieve local evidence without a provider call |
| POST | `/patients/{patient_id}/query` | Request a verified answer with citations or an explanation of insufficient evidence |
| DELETE | `/patients/{patient_id}/conversations/{conversation_id}` | Remove the caller's conversation context |

## Privacy and verification

External model calls are disabled by default. The service extracts and indexes documents locally, checks patient access, and records evidence provenance. If external calls are enabled, the privacy gate requires a destination-specific, single-use approval. Local document storage writes plaintext files, so restrict access and use encrypted storage.

The [backend guide](docs/backend.md) covers query filters, conversation retention, prediction snapshots, index maintenance and test commands. The [verification report](docs/part2-verification.md) documents tested behavior and remaining deployment constraints.

## Frontend

The frontend in `frontend/` uses React, TypeScript, Vite and Apache ECharts. Use Node.js 20 or newer.

### One-command launch on Windows (`start.bat`)

Once `.venv` is created with `.[dev,replay]` installed, `en_core_web_sm` downloaded, and `.env` configured (with `APP_SECRET_KEY` and any provider keys), run `start.bat` from the repository root:

```powershell
.\start.bat
```

`start.bat` installs `frontend/node_modules` if missing, starts `.\.venv\Scripts\python.exe -m app.demo --external-ai` on port `8000` and `npm --prefix frontend run dev` on port `5173`, waits for `/api/v1/health`, and opens `http://localhost:5173`. Stop each opened console window with `Ctrl+C` so the embedded PostgreSQL instance shuts down cleanly.

### Manual startup

From the repository root, start the backend in a first PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m app.run
```

In a second PowerShell window:

```powershell
Set-Location .\frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173`. Enter an HS256 JWT issued by the local operator, or select **Continue without token** for the local synthetic demo. That development-only action issues a unique replay session and freshly seeded synthetic data; reloading the page and continuing—or clicking **Reset** in live mode—starts another randomized cohort. Test and production environments do not expose this shortcut and continue to require an unexpired JWT. The browser keeps the token in React memory only. Do not put tokens in URLs, browser storage, source files or screenshots. Vite proxies `/api` and WebSocket traffic to `http://127.0.0.1:8000`.

Run frontend checks from `frontend/` with `npm.cmd run typecheck`, `npm.cmd run lint`, and `npm.cmd run build`. Run `npm.cmd test` with Google Chrome installed to check replay navigation, responsive layout, session cleanup, patient isolation, conversation controls and reconnection. The browser tests use synthetic API and WebSocket responses and need no live credentials.

Documents require completed database migrations, storage/OCR dependencies and an explicit server-side patient grant. See `design.md` for replay behavior and limitations.

### Local evidence and reasoning availability

With `PRIVACY_LOCAL_ONLY=true` and `EXTERNAL_LLM_ENABLED=false`, document upload, local extraction/OCR, embeddings, pgvector retrieval and source evidence work without a reasoning provider. The question endpoint intentionally returns `external_unavailable` when reasoning/adjudicator slots are absent; it does not invent an answer or citations. Local retrieval remains available with source document/page provenance. Verified generated explanations require an explicitly configured provider slot and a fresh destination-bound privacy approval for each dispatch. Do not change the privacy flags just to make the answer UI appear complete. Provider families and slot variables are documented in `.env.example` and `docs/backend.md`.

### Local synthetic document demo

With the development and replay dependencies installed and an application secret configured, run `python -m app.demo` from the project root instead of `python -m app.run` (or use `start.bat`, which passes `--external-ai`). Only one backend can use port 8000. This starts a separate local PostgreSQL instance with pgvector, applies migrations and grants the `local-demo` token subject access to `demo-a` as well as `S01` through `S06`. Use `demo-a` for report-only queries, or `S01`–`S06` to combine uploaded reports with that replay patient's vitals and sepsis risk. The demo stores data under `.cache/document-demo/` and disables external reasoning unless `--external-ai` is passed. Use synthetic files only on a trusted development machine. The embedded database uses local trust authentication.

Open Documents, enter `demo-a` (or `S01`–`S06`) and select **Load documents** to check previous uploads. Choose one or more files or drag them into the upload area. Upload starts immediately. Wait for **processed** and use **Retrieve evidence** to search the reports. The first run may download the embedding model. Restart with the same demo command to reopen the workspace.

#### Optional external reasoning for synthetic reports

Set provider credentials and model slots in the ignored backend `.env` using `.env.example` as a guide. Run `python -m app.demo --external-ai` (used automatically by `start.bat`) to enable external calls for this process. Without the flag the demo stays local. **Ask verified question** can send screened questions and selected evidence to configured providers and consume API quota. Use synthetic reports only. Each dispatch still requires the privacy gate. **Retrieve evidence** stays local. The dashboard shows the configured mode. A successful provider response can still fail evidence verification.
