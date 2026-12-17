# VitalWatch backend guide

[Project overview](../README.md) · [Verification report](part2-verification.md)

## Requirements

- Python 3.11 or newer
- PowerShell on Windows for the commands below

## Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -c "import secrets; print(secrets.token_urlsafe(48))"
python -m spacy download en_core_web_sm
```

Copy the generated value into `APP_SECRET_KEY` in `.env`. The application rejects the example placeholder, secrets shorter than 32 characters, production debug mode, and attempts to disable the mandatory privacy gate.

`API_DOCS_ENABLED=true` in the example enables Swagger UI during local development. Its secure default is `false` when not explicitly configured.

## Database migrations

The foundation uses PostgreSQL via SQLAlchemy 2.x and Alembic for migrations, with pgvector for vector storage:

```powershell
# Set DATABASE_URL in .env (e.g. postgresql+psycopg://user:password@localhost:5432/vitalwatch)
# Run database migrations:
alembic upgrade head
```

Migrations: `0001_enable_pgvector` enables the `vector` extension, `0002_grants_and_documents` adds patient grants and document metadata, `0003_chunk_embeddings` adds the `chunk_embeddings` table with a `vector(384)` column and a cosine HNSW index, and `0004_privacy_approvals` adds the PII-free approval audit table. Migration `0005` adds conversations and `0006` adds the patient registry and prediction snapshots. Database connection is decoupled from application startup so that health checks and local testing run cleanly without requiring a live database.

## Start on Windows

`psycopg` cannot run async work on the default Windows `ProactorEventLoop`; the default policy raises `InterfaceError`. The test suite selects `WindowsSelectorEventLoopPolicy` automatically. Start the API locally with the selector loop:

```powershell
python -m app.run
```

## Synthetic replay

Install `python -m pip install -e ".[replay]"` in the backend environment. The [v1 model directory](../models/temporal/v1/) ships with the repository. Run from the repository root. Only load serialized files from a trusted source.

The v1 replay was tested with Python 3.12, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, joblib 1.6.0, PyArrow 26.0.1 and PyTorch 2.15.0. The optional XGBoost comparison used XGBoost 3.4.1. The default simulation does not load it.

To override the default, set `REPLAY_MODEL_DIRECTORY` to the directory containing `schema.json`, `settings.json`, the selected recurrent checkpoint and scaler, `references.joblib` and `forecasts.joblib`. The terminal demo accepts `python -m app.cli replay --model-directory PATH`.

On the first authenticated request for a replay session, the service loads the model bundle and builds that session's scenario on a worker thread. Each replay session gets a fresh random seed, which varies the six synthetic stays, their deterioration patterns, severity and missing readings. The service scores each stay once using backward-looking features and a forward-only GRU; the data stays fixed within that session so replay and reconnect remain consistent. In the development UI, **Continue without token** issues a unique session token, so refreshing the page and continuing starts a fresh simulation. Pass an explicit seed to `synthetic_stays()` or `build_replay()` for reproducible runs. The first 48 hours initialize each patient's history. The clock releases hours 49–72, starting paused at 49. No sensor, database, real patient identifiers, labels, or external providers are involved. Missing or incompatible artifacts produce HTTP 503 for replay while the document service remains available.

### Controls

Use the existing bearer JWT for HTTP requests. Each authenticated subject gets one independent clock. Tabs with the same subject share controls. Use one API worker. Sessions are held in memory and expire after an hour of inactivity or when the server restarts.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/api/v1/replay/patients` | Current snapshot, sorted by descending score |
| GET | `/api/v1/replay/patients/S05/history` | Released readings for S05, oldest first. Valid IDs are S01 through S06 |
| POST | `/api/v1/replay/start` | Start or resume, initially three seconds per hour |
| POST | `/api/v1/replay/pause` | Freeze the current hour |
| POST | `/api/v1/replay/step` | Advance one hour and pause |
| POST | `/api/v1/replay/speed` | Set the interval with JSON `{"seconds_per_hour": 1.5}` from 0.25 to 60 seconds |
| POST | `/api/v1/replay/reset` | Return to hour 49 with a new session ID and the current speed |

All controls return a full snapshot. After hour 72 the status is `completed`. Start and step return HTTP 409 until reset.

### WebSocket protocol

Connect to `/api/v1/ws/replay` using WSS outside local development. Within five seconds send the raw JWT as the first text message without a Bearer prefix. Keep the token out of URLs. The socket then sends the current snapshot and subsequent changes. Send control commands over HTTP. Invalid or expired credentials close the socket with 4401, model unavailability with 1013, and additional client messages with 1008.

Each snapshot includes `session_id`, `sequence`, `status`, `hour`, `end_hour`, `seconds_per_hour`, `prediction` metadata and `patients`. Display `data_origin=synthetic` throughout the session. Use the model's units and six-hour forecast horizon. Each patient entry includes the following fields.

- `vitals` preserves missing measurements as JSON null. Show gaps in charts.
- `forecast` contains the six numeric forecasts for the current hour plus six hours.
- `score` and `score_change` are the model score and change from the previous hour. Neither is a diagnosis.
- `alert` applies the saved two-hour cutoff. `rule_alert` uses the fixed two-vital rule for two consecutive hours.
- `description` summarizes measured changes and missing readings. It makes no causal attribution.

Replace the board on every snapshot. Key chart points by patient and hour because speed and pause events can repeat the current hour. On a new session ID, clear old points. On reconnect or a gap in sequence numbers, fetch the selected patient's released history. The clock continues while disconnected. Future observations are never part of a snapshot or history response.

Run `python -m pytest tests/unit/services/test_replay.py` to check the API and replay clock. With the v1 bundle present, the suite also compares truncated patient histories with the matching outputs from full synthetic stays.

## API reference

With documentation enabled, Swagger UI is available at `http://127.0.0.1:8000/docs`.

### Service and document routes

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/api/v1/health` | Returns liveness and the request ID. |
| GET | `/api/v1/ready` | Reports configuration, storage, PostgreSQL, and local embedding readiness. |
| GET | `/api/v1/providers` | Reports configured provider slots without secrets. |
| POST | `/api/v1/patients/{patient_id}/documents` | Upload an authorized PDF, TXT, PNG/JPEG, or DOCX document. |
| GET | `/api/v1/patients/{patient_id}/documents` | List authorized document metadata with pagination. |
| GET/DELETE | `/api/v1/patients/{patient_id}/documents/{document_id}` | Read status/metadata or delete an authorized document. |
| POST | `/api/v1/patients/{patient_id}/documents/{document_id}/reprocess` | Return an authorized document to `uploaded` status. |

Readiness (`/api/v1/ready`) checks configuration, the document storage directory, a real `SELECT 1` against PostgreSQL, and the local embedding model. A failed database check returns HTTP 503. The embedding check reports `skipped` while the model is still lazy and unloaded, and `passed` once it is loaded; readiness requires that no check is `failed`, so an unloaded model does not by itself claim readiness of retrieval. OCR, Presidio availability, and external providers are not included in the readiness check.

Every response includes `X-Request-ID`. A syntactically valid incoming header is reused for correlation; an absent or invalid value is replaced with a generated UUID.

### Retrieval, queries and conversations

These routes require the existing Bearer JWT and server-side patient grant:

- `POST /api/v1/patients/{patient_id}/retrieve`: local evidence only, no provider calls.
- `POST /api/v1/patients/{patient_id}/query`: evidence plus typed orchestration result,
  citations, provider/model usage, clinician-review flag and verification summary.
- `DELETE /api/v1/patients/{patient_id}/conversations/{conversation_id}`: delete context
  owned by the authenticated user within this patient scope.

For example, send `{"question":"Interpret potassium"}` to the query route.
Omit `document_ids` to search all authorized documents. An empty list selects none.
Use timezone-aware `as_of`, `created_from` and `created_to` filters to restrict the time window.
The service limits retrieval to `RETRIEVAL_TOP_K` results. Document listing uses `page` and `page_size`.

When no observation supports an answer, the API returns `insufficient_evidence` without
calling a provider. Responses record provider failures in `provider_usage`. If the remaining
providers cannot verify an answer, the API abstains and returns the local evidence.

With the default `PRIVACY_LOCAL_ONLY=true` and `EXTERNAL_LLM_ENABLED=false`, no provider
dispatch can occur. `/retrieve` remains usable and returns locally retrieved evidence with
document/page provenance. `/query` returns the typed `external_unavailable` result when
reasoning/adjudicator slots are absent; this is an intentional abstention, not an answer.
The supported provider families are `nvidia`, `google`, and OpenAI-compatible `llama`.
Slots use `LLM_REASONER_A/B/C_PROVIDER` plus matching `_MODEL`, and
`LLM_ADJUDICATOR_PROVIDER` plus `_MODEL`. A Llama-compatible server also needs
`LLAMA_BASE_URL`; NVIDIA and Google need their respective API keys. Every external dispatch
still requires `EXTERNAL_LLM_ENABLED=true`, `PRIVACY_LOCAL_ONLY=false`, and a fresh privacy
approval bound to its exact destination. A local OpenAI-compatible server is supported
through the `llama` adapter, but it must be installed and run by the operator; it is not
bundled with VitalWatch.

A query returns a `conversation_id`. Supply it on a subsequent query to reuse the
most recent explicit lab topics for an otherwise ambiguous follow-up. Only canonical lab names
are stored, never questions, answers, measurements or prompts. Context is scoped to
both user and patient, expires after 24 hours, and expired rows are physically purged
when new context is created. For idle installations, schedule
`DELETE FROM conversations WHERE expires_at <= now()` using the database operator's
maintenance tooling. Follow-ups always retrieve evidence again; context never supplies
medical facts. Explicitly name a new topic or begin a new conversation when changing subjects.

### Internal prediction snapshots

Migration `0006_prediction_context` adds a local patient registry and immutable
prediction snapshots. It seeds patient IDs from existing grants and documents without
changing authorization. A trusted ingestion job must register new patient IDs before
writing snapshots. Registering an ID does not grant access. The repository filters
reads by snapshot ID, authorized patient ID, and a timezone-aware `as_of` cutoff.
Downgrading this migration removes the new registry and snapshots. Export snapshots
before downgrading if they must be retained.

An internal caller can supply a `PredictionContext` to `OrchestrationService.run`
after authorizing the patient. Version `1.0` requires model identity, generation time,
and an immutable tuple of predictions. Each prediction preserves exact decimal values,
unit, horizon, optional threshold and uncertainty, and its source observation IDs.
The default context builder checks those IDs against the authorized evidence and rejects
observations or source documents available only after prediction generation.

Prediction values remain local and appear separately from verified document facts.
The graph rejects an adjudication that introduces or alters structured prediction context.
The document API operates without prediction input. It does not load the offline
models or expose a public prediction ingestion endpoint.

## Local embeddings and vector index

Embeddings are computed on this host with `sentence-transformers/all-MiniLM-L6-v2`; there is no embedding API, key, or remote endpoint. The first use downloads the model into the Hugging Face cache or `EMBEDDING_MODEL_DIRECTORY`; set `EMBEDDING_LOCAL_FILES_ONLY=true` afterwards to forbid any further download attempt. `EMBEDDING_DEVICE`, `EMBEDDING_BATCH_SIZE`, and `EMBEDDING_MODEL_REVISION` are configurable.

Every stored vector records `model_name`, `model_revision`, and `dimension`. The index accepts only 384-dimensional vectors, and a second model identity is rejected with `embedding_model_mismatch` so different embedding models are never mixed in the same table. The recorded revision is the resolved local snapshot commit when available; pin `EMBEDDING_MODEL_REVISION` to a commit to keep that identity stable. Changing the model or revision requires rebuilding the index rather than mixing identities.

Vector reads and writes always require a server-supplied `patient_id`; a route or caller cannot widen that scope. Each document's vectors are replaced within one transaction, so re-indexing never leaves a partial document, and deleting a document removes its vectors in the same transaction as its metadata.

To deliberately rebuild the whole index after changing the model or revision, run the local operator command in a maintenance window:

```powershell
python -m app.cli rebuild-index --yes
```

It clears every stored chunk vector first, then re-embeds each `processed` document from its private extraction output and prints a JSON report with counts and any failed document IDs. The command exits non-zero when any document fails, so a partial rebuild is visible. `--yes` is mandatory because the operation is destructive; nothing is exposed over HTTP.

## Retrieval and deterministic evidence

`RetrievalService` embeds the query locally, searches only the authorized patient's chunks with pgvector cosine distance, forwards server-built document/date filters to SQL, applies a configurable relevance threshold (`RETRIEVAL_MIN_SCORE`, default `0.25`), and drops overlapping chunks from the same document and page. It returns a typed result: either `retrieved` with ranked items, or `no_evidence` with a reason (`no_matching_documents` or `below_relevance_threshold`). Retrieval never widens patient scope. Both retrieval and query routes use this service.

`as_of` filters use `documents.created_at` as the server-controlled availability boundary. This is conservative: a note containing facts from an earlier date but ingested later is hidden before its ingestion time, and observations whose explicit in-text date is after `as_of` are excluded from the evidence package and listed in `excluded_after_as_of`.

`EvidenceCompiler` parses a small allow-listed set of common labs from retrieved chunks without inferring anything:

- numbers are kept as exact lexemes (`4.10` and `-0.50` do not become `4.1`/`-0.5`) and units are preserved, never converted;
- a line without a unit is marked `uncertain` and flagged `missing_unit`;
- OCR-derived text of uncertain quality is marked `uncertain`;
- reference ranges are only compared when the range carries the same explicit unit; otherwise the comparison is left unknown with a flag;
- two different values or units for the same lab are reported as a conflict, not resolved;
- pending labs become `missing_information`;
- ISO (`2026-01-05`) and `2026/01/05` dates are parsed; ambiguous or invalid dates are flagged and never guessed.

Each observation carries a stable evidence ID derived from its source chunk, line, lab, and last value, and every package resolves those IDs back to `document_id`, `chunk_id`, page, content hash, extraction method, quality, and score. Retrieved text is marked `untrusted_retrieved_text`; it is data for later validation, never instructions.

Configuration: `RETRIEVAL_TOP_K` (default `5`), `RETRIEVAL_MIN_SCORE` (default `0.25`), and `RETRIEVAL_MAX_QUERY_CHARS` (default `2000`).

## Privacy gate and approvals

`PrivacyGate.prepare` is the mandatory boundary before any external model call. It verifies evidence provenance, classifies the question (`lab_value`, `trend`, `medication`, `diagnosis`, or `general`), and builds a payload from a question-specific field allow-list. Irrelevant labs are excluded, requested labs that are absent become `missing_information`, and no patient ID, document/chunk ID, filename, checksum, storage key, score, or raw retrieved text is included.

The question and evidence are processed locally:

- Presidio plus custom recognizers detect names, contact details, addresses, government and medical identifiers, internal IDs, dates of birth, facilities, and ages;
- detected values are replaced with stable per-request tokens (for example `[PERSON_1]`, `[EMAIL_1]`, `[MEDICAL_ID_1]`); the token vault exists only in memory;
- dates of birth become age bands (`[AGE_BAND_70_79]`, `[AGE_BAND_90_plus]`), observation dates are reduced to `YYYY-MM`, and malformed or ambiguous dates fail closed;
- prompt-injection text and risky identifier combinations (person plus context, facility plus date, age 90+, residual PII) are flagged for review;
- the payload digest is a canonical JSON SHA-256, and the destination digest binds provider, endpoint, model, and purpose.

Every decision is one of `approved`, `rejected`, or `needs_review`. Only an approved decision exposes a payload. Rejections cover local-only mode, empty/oversized questions, provenance failures, Presidio unavailability or failure, unexpected gate errors, and audit-store failure. An approved payload expires after `PRIVACY_APPROVAL_TTL_SECONDS` (default 300) and can be dispatched once; `ApprovedDispatcher` rechecks status, payload digest, destination digest, and expiry, then atomically consumes the approval before calling the transport. Mutation, a wrong destination, reuse, or a fallback route without a fresh approval is blocked. The PostgreSQL `privacy_approvals` row stores hashes, counts, status, and reason/review codes only, never the question, payload, raw patient/actor ID, or PII values.

The HTTP adapter serializes the complete provider body once. Before each HTTP attempt, the dispatcher scans the decoded body strings and issues a separate single-use approval bound to the exact bytes, local request ID, and destination. The adapter sends those same bytes with redirects disabled. Retries repeat the scan and approval, and fallback requires evidence approval for its own destination before its body can be approved. HTTP approvals expire no later than the evidence approval. Request IDs stay out of provider prompts, and audit rows store hashes and metadata.

Presidio uses the local spaCy model from `PRIVACY_NLP_MODEL` (default `en_core_web_sm`). If Presidio or that model is missing, the gate rejects with `presidio_unavailable` instead of sending data. Keep `PRIVACY_LOCAL_ONLY=true` for local evidence retrieval. External provider dispatch additionally requires `PRIVACY_LOCAL_ONLY=false`, `EXTERNAL_LLM_ENABLED=true`, and configured model slots. The final verification report describes the approval boundary and its current limitations.

## Deployment limitations

The HNSW index serves cosine ranking, while patient, document, and date filters are applied in SQL. pgvector versions before 0.8 scan and filter after the graph walk, so recall under very selective filters can fall below exact search. Integration checks on a small synthetic index compare filtered rankings with exact cosine scores, but this is not a production-scale recall benchmark: measure recall and tune `hnsw.ef_search` on realistic corpus sizes before relying on filtered retrieval.

VitalWatch is a research prototype and does not provide autonomous diagnosis or treatment advice. No clinical validity, anonymity, regulatory compliance, or production readiness is claimed. Use synthetic records only until the required privacy, authorization, and security controls are implemented and tested.

## Configuration

Settings are loaded from environment variables and `.env` using Pydantic v2 settings. See `.env.example` for all configuration variables, including the local embedding settings. Runtime documents, `.env`, virtual environments, logs, caches, and build artifacts are excluded by `.gitignore`.

Logging redaction covers common secret, bearer-token, email, and identifier patterns, including rendered exception tracebacks. It is defense in depth, not proof of anonymization: application code must still avoid logging PHI, raw prompts, completions, document contents, or credentials.

The application audit interface accepts only structured metadata and emits allow-listed fields to the log. Durable patient-scoped audit persistence is not implemented. The existing `privacy_approvals` table is separate and stores dispatch-approval metadata only; it is not a general access audit log. Adding a durable access log requires an explicit retention policy, access controls, and a decision about pseudonymizing actor/resource references. Do not treat console logs or privacy approval rows as a complete durable audit trail.

## Operations and retention

- Run Alembic through `0006_prediction_context` after configuring `DATABASE_URL`.
  Provision the pgvector extension and a dedicated PostgreSQL role. Use encrypted
  volumes for database files, WAL, originals, extraction files, and backups. The
  filesystem backend writes plaintext. Restrict the storage root and database to
  the service account and authorized operators. Do not point it at a shared folder.
- Use a stable embedding revision. Reprocess a single document via its authorized
  `/reprocess` route and poll its status. For a model revision change, back up the
  old index and pause query/write traffic before `python -m app.cli rebuild-index --yes`.
  Inspect the printed failure list before restoring traffic.
- Delete documents via the authorized API. This removes metadata and vectors in
  PostgreSQL, then attempts to unlink the original and extraction output. Filesystem
  failures after database commit need an operator to reconcile orphan files against
  a protected inventory. Apply a separate retention policy to replicas and backups.
- Delete conversations via the scoped API or purge expired rows as described above.
  Approval rows contain audit metadata. Define their retention separately from the
  short dispatch expiry before scheduling a database purge. Prediction snapshots and
  document binaries require a separate retention schedule.
- Use HTTPS at the service boundary. Keep secrets outside version control and turn
  off Swagger, debug mode, request body tracing, and access logs that retain patient
  IDs or query strings in shared environments. Uvicorn supports `--no-access-log`.

For exact validation results and remaining deployment constraints, see the
[Part 2 verification report](part2-verification.md).

## Tests and static checks

```powershell
python -m pytest tests/unit
python -m pytest -m "not integration"
python -m pytest -m integration
python -m pytest
python -m ruff check app tests alembic
python -m ruff format --check app tests alembic
python -m mypy app
```

Test code lives in `tests/unit`, `tests/integration`, and `tests/security`.
Pytest scratch files go to the ignored `tests/.pytest_tmp` directory. Previous run artifacts are grouped in `tests/.artifacts/`.

Tests use only synthetic values and temporary directories. Paid provider keys and live external calls are not required.

Unit and security tests load real Presidio and `en_core_web_sm`; install the model with `python -m spacy download en_core_web_sm`. Integration tests start a temporary embedded PostgreSQL 16 with pgvector through the `pgserver` development dependency, run the real Alembic migrations against it (including conversation and prediction storage), and load the real `all-MiniLM-L6-v2` model. The first integration run needs network access to download the models; later runs work from the local cache. If `pgserver`, Presidio, or a model is unavailable the tests report an error rather than passing, so a skipped privacy or embedding check is not evidence of success.
