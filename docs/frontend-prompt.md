# VitalWatch frontend implementation prompt

Copy the entire block into your coding assistant with the VitalWatch repository open.

```text
You are the frontend engineer responsible for finishing VitalWatch, a research prototype for ICU timeline replay and patient-scoped document evidence. Implement, integrate, test and document the working frontend in this checkout. Deliver runnable code and a repeatable demonstration.

Read design.md at the repository root first. Use its acceptance walkthrough as the definition of done. Then inspect README.md, docs/backend.md, ml/README.md, app/api/v1/replay.py, app/schemas/replay.py, app/services/replay.py, app/core/auth.py, the document and query routes and their schemas. Check git status and preserve unrelated work. Follow actual API contracts if documentation differs and report the discrepancy.

Use React, TypeScript, Vite and Apache ECharts in frontend/ unless a compatible client already exists. Reuse existing conventions. Keep dependencies small, commit a lockfile, document the Node version and add scripts for development, type checking, linting, tests and production builds. Use Vite's same-origin /api proxy including WebSocket upgrades. Never put signing secrets, provider keys, model weights or patient datasets in the frontend.

Use the trained files already tracked in models/temporal/v1/ for the backend replay. Verify the checkout with python -m app.cli replay after installing the replay extra. No model ZIP or training dataset is needed.

Build in this order.

1. Establish typed HTTP and WebSocket clients. Support masked, in-memory entry of a short-lived development JWT, logout and expiry. Send the Bearer header for REST. Send the raw JWT as the first text frame within five seconds of opening /api/v1/ws/replay. Do not put a token in the URL. The server validates tokens and has no login route. Keep authentication and privacy checks intact.

2. Implement the responsive Replay workspace from design.md. Open directly to the working priority board after authentication. Keep the synthetic research label visible. Support the server clock, play, pause, step, speed, reset, completion and local inspection of released history. Display the selected patient's six measurements, missing data, forecast horizon, model version, score, change in percentage points, learned alert, rule comparison and server description.

3. Use one connection per active replay view. Treat the server as authoritative. Reconcile REST and WebSocket snapshots by session and sequence. Store one point per patient per released hour. Handle rank changes, stale requests, reconnects, backfill, reset and errors. Keep chart cursors synchronized and forecasts visually distinct. Never generate scores, alerts, extra sensor readings or future observations in the browser.

4. Build the separate Documents workspace. Require an explicitly selected authorized synthetic patient. Support upload, paginated status, reprocess, confirmed deletion, local evidence retrieval, verified queries, citations, uncertainties, abstentions and conversation management. Do not equate simulation IDs with document patients. Keep replay usable when document infrastructure or LLM providers are offline.

5. Test against the real FastAPI service where available. Run the acceptance walkthrough in design.md. Include automated tests for duplicate/out-of-order snapshots, resets, stale history, missing readings, authentication failure, reconnects and patient isolation. Verify the production build, keyboard accessibility and mobile layouts. Capture synthetic-only desktop and mobile screenshots without credentials.

6. Update README.md and frontend/README.md with exact installation, proxy, authentication, test and demo steps. Document private prerequisites. If the model bundle, test token, database or grants are unavailable, finish the UI and automated tests with contract-accurate test fixtures. Explicitly identify blocked live checks and never present fixture results as live integration.

Keep changes focused on the frontend and its documentation. Do not retrain models, change clinical thresholds, bypass authentication, enable external dispatch, implement a second replay clock or rewrite the backend. If a backend contract prevents a required feature, identify the specific gap and the smallest proposed fix.

Finish with a concise summary of changed files, exact commands to run the app, tests and checks actually completed, evidence from the live demo, and remaining blockers. Do not claim clinical readiness.
```
