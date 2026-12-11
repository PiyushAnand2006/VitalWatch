# VitalWatch Part 2 verification report

Stage 11 covers the document-only research prototype and the optional local
prediction contract. It covers setup and operations, regression tests, and a
source review of the storage, logging, error, and external dispatch boundaries.

## Implementation and evidence

| Behavior | Verification |
| --- | --- |
| Patient-scoped upload, extraction, indexing, reprocessing, and deletion | Synthetic uploads; real filesystem, PyMuPDF, Tesseract, PostgreSQL and pgvector. |
| Local retrieval, evidence compilation, and cited API result | Real cached all-MiniLM-L6-v2 embeddings and PostgreSQL retrieval; synthetic sources; real LangGraph with mocked providers. |
| Privacy minimization and dispatch | Real Presidio and local spaCy in privacy tests; mocked outbound transports. Tests cover expiry, reuse, scope, destination changes, local-only behavior, and analyzer failure. |
| Follow-up context | Real PostgreSQL; tests cover user and patient isolation, expiry, deletion, and fresh retrieval. |
| Prediction handoff | Real PostgreSQL; tests cover the patient foreign key, version, unchanged values, scope, time, source IDs, and rejection of a modified model response. |

## Review findings

| Area | Finding and remaining work |
| --- | --- |
| External dispatch | The Stage 11 gap was addressed in the follow-up. The HTTP adapter now scans and approves the final serialized body for each attempt, including retries and fallback. Live provider connectivity and operational controls remain unverified. |
| Storage | `LocalDocumentStorage` confines generated paths and writes plaintext. The sample configuration no longer implies that an application key encrypts those files. Verify service-account ACLs and encrypted volumes, PostgreSQL data and WAL, and backup encryption for each deployment. A filesystem error after database deletion can leave an orphan file. |
| Logging and errors | Unexpected errors log the exception class and return the safe error envelope. Provider and approval logs use operational metadata. Access logs and external tracing can still record request paths or other sensitive metadata. Configure these at deployment and avoid identifiers in caller-supplied request IDs. |
| Dependencies | `pip check` found no broken installed requirements. No CVE database scan or reproducible dependency lock was verified. The test run emits dependency deprecation warnings for Starlette/AnyIO, `fitz`, and Sentence Transformers. |
| Secrets and fixture data | Reviewed changed source/configuration and synthetic fixtures. A pattern scan found no recognizable credential formats in changed text at the time of the scan. No `.env`, private keys, or runtime `data/` files were tracked in the checked paths. This was a working-tree check, not a scan of Git history or binary presentation content. |

## Limits and deferred work

Live provider connectivity, production identity provisioning, storage ACLs and
backup encryption, clinical validity, and regulatory compliance were outside the
verification run. Provider behavior was tested using mocks. The Stage 10 handoff
stores future prediction outputs. Part 1 model inference, an SLM, and a frontend
were outside the Part 2 scope.

## Final commands and results

Run from the repository root in PowerShell using the project virtual environment.
The regression environment used Python 3.12, temporary PostgreSQL 16 with
pgvector, Tesseract, a cached MiniLM snapshot, and `en_core_web_sm`.

```powershell
$env:HF_HUB_OFFLINE='1'
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=.stage11-full
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=.stage11-focused tests/security tests/integration/test_query_api.py tests/integration/test_prediction_context.py
.venv/Scripts/python.exe -m ruff check app tests alembic
.venv/Scripts/python.exe -m ruff format --check app tests alembic
.venv/Scripts/python.exe -m mypy --cache-dir=.stage10-mypy
.venv/Scripts/python.exe -m pip check
git -c core.safecrlf=false diff --check
```

| Check | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Full suite | 359 | 0 | 0 |
| Focused end-to-end, privacy and contract suite (subset of full suite) | 41 | 0 | 0 |

Ruff lint, formatting on 142 files, Mypy on 91 source files, `pip check`, and
`git diff --check` passed. Ruff initially found 46 files to format. Those were
formatted and the full suite was rerun. These passing checks establish the local
prototype baseline. The follow-up below records verification of exact outbound request approval.

## Exact outbound request approval follow-up

Built-in HTTP adapters now serialize a request once and send the exact approved
bytes. Each attempt gets its own approval and consumes it before transmission.
The approval binds the body, local request ID, provider, endpoint, model and
purpose, and inherits the evidence approval's deadline. Correlation IDs stay
out of provider prompts. No new database migration is required.

The focused checks used Presidio and mocked HTTP to verify normal prompt types,
change detection after approval, replay rejection, scanning and storage failures,
retries, and fallback with a separately approved destination.

```powershell
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/unit/llm tests/unit/privacy/test_dispatch.py
$env:HF_HUB_OFFLINE='1'
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=.stage11-wire-final
```

The focused command passed 76 tests. The full suite passed 370 tests with zero failures or skips. Provider calls were mocked. Live provider
configuration, storage encryption and deployment access controls were outside
this follow-up.
