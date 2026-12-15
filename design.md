# VitalWatch frontend design guide

Build a research dashboard where a reviewer can follow six simulated patients, pause at a particular hour, and explain what changed using the readings on screen. A second workspace lets an authorized user inspect synthetic documents and the evidence behind a response.

[Implementation prompt](docs/frontend-prompt.md) · [Backend contract](docs/backend.md#synthetic-replay) · [Model evaluation](ml/README.md) · [Project setup](README.md#start-the-api)

## The first minute

1. Connect to a local test server with a short-lived access token. Show the synthetic priority board immediately after authentication. A document database or external model outage must leave replay usable.
2. Start playback. Keep the selected patient in view as the server changes the order of the board. Select S02 to follow a gradual change or S05 to see missing measurements.
3. Pause, inspect an earlier released hour and compare observations with six-hour forecasts. Return to the latest released hour before resuming.
4. Compare the learned alert with the fixed rule. Read the server's description alongside the chart. Reset to repeat the same scenario.
5. Open **Documents** separately to retrieve cited evidence for an explicitly authorized test record. Never infer a document identity from a replay ID.

## Workspace layout

Use React, TypeScript, Vite and Apache ECharts in `frontend/`. Prefer native controls, CSS variables and a small reducer for replay state. The priority board and patient timeline should share a single screen.

```text
VitalWatch     Replay   Documents      Synthetic replay • Research only      Connected
─────────────────────────────────────────────────────────────────────────────────────
Hour 53 of 72        Paused           Play     Next hour     Reset     3 s per hour
─────────────────────────────────────────────────────────────────────────────────────
Priority board      │ S05    Viewing hour 53                       Model and horizon
Patient  Score  Δ   │ Early-warning score       Model alert          Fixed-rule alert
                    │
Six selectable      │ Score history ──────────────────────────────── cutoff
rows in server      │ Vital signs              Observed now         Forecast at H+6
order               │ Heart rate             ───────●               ◇
                    │ Oxygen saturation      ───  gap               ◇
                    │ Temperature, blood pressure and breathing rate
                    │
                    │ What changed • observation summary and missing readings
─────────────────────────────────────────────────────────────────────────────────────
```

- **Desktop, 1100 px and above.** Use a 288–320 px board and a flexible detail pane. Keep playback controls visible. Align hour ticks across all charts and right-align numeric columns.
- **Tablet, 720–1099 px.** Move the board above the timeline. Allow rows to collapse into an accessible patient selector with the current score and review state.
- **Mobile, 320–719 px.** Stack the selector, controls, score chart, summary and vital rows. Keep play and pause within reach. Preserve units, timestamps and the research label. No page-level horizontal scrolling.

### Visual system

Use a quiet, light instrument panel. A shared vertical hour cursor links the score trace to each vital sign. This is the primary interaction. Keep charts free of decorative waveforms.

| Role | Token | Use |
| --- | --- | --- |
| Canvas | `#F3F6F8` | Page background |
| Surface | `#FFFFFF` | Board and chart backgrounds |
| Ink | `#142D3B` | Primary text, labels and axes |
| Observation | `#006B68` | Solid lines, current values and selected patient |
| Forecast | `#494BAB` | Hollow diamonds and forecast labels |
| Review | `#92400E` | Review flag, icon and dashed cutoff |

Use locally hosted IBM Plex Sans or the system sans-serif fallback. Use tabular numerals, 14–16 px body copy, 12–13 px secondary labels and 28–32 px for the selected score. Use a 4 px spacing scale, 16–24 px between sections and subtle separators. Avoid repeated shadows, flashing alarms and simulated pulse animations.

Provide keyboard controls, visible focus, 44 px touch targets, high-contrast labels and reduced-motion support. Pair every color with text or a distinct mark. Offer a table of the same values for screen readers. Announce changes in connection, playback and alert status politely. Avoid announcing every score update or moving keyboard focus when rows reorder.

## Replay behavior

### Clock and controls

The backend scores fixed synthetic trajectories with 48 prior hours of context. The dashboard receives hours 49 through 72, starting paused at hour 49. Use the returned `hour`, `end_hour` and `prediction.warmup_hours` throughout. Use relative hours instead of invented dates.

| Action | API under `/api/v1` | Interface behavior |
| --- | --- | --- |
| Open or refresh | `GET /replay/patients` | Restore the current board without resetting a running session |
| Play or resume | `POST /replay/start` | Show Pause after the server confirms running |
| Pause | `POST /replay/pause` | Freeze the latest confirmed hour |
| Next hour | `POST /replay/step` | Advance once and pause |
| Change speed | `POST /replay/speed` | Send numeric JSON such as `{"seconds_per_hour": 1.5}`. Offer 0.5, 1.5, 3 and 10 seconds per hour |
| Reset | `POST /replay/reset` | Confirm if progress exists. Clear the prior timeline on the new session ID and retain the returned speed |
| Select patient | `GET /replay/patients/{patient_id}/history` | Merge released rows for the selected patient, oldest first |

Serialize commands, disable pending controls and use the returned snapshot. Never automatically retry step or reset. If a command times out, reconcile with GET before offering retry. At completion disable play and step, leave history available and offer Reset. A 409 means refresh the completed state.

**History inspection is local.** While paused or completed, let users move a slider or use arrow keys within released history. Label the board with the server hour and the detail pane with the inspected hour. Pin all detail values, descriptions and forecasts to that selection. Hide later detail points while inspecting. Provide **Return to latest**. Never send a seek request or create future rows. A resume in another tab restores the current view.

### Stream and reconciliation

The source contracts are [replay.py](app/schemas/replay.py), [routes](app/api/v1/replay.py) and [session logic](app/services/replay.py). Use one socket per signed-in replay view, never one per patient.

1. Open `/api/v1/ws/replay` on the backend origin. Use WSS on HTTPS. Send only the raw JWT as the first text frame within five seconds. Commands use HTTP with `Authorization: Bearer <token>`.
2. Treat each `event: "snapshot"` as the complete current board. Accept the active session's increasing `sequence` values. A command can change sequence without changing hour. Deduplicate by session, patient and hour. Preserve selection by `patient_id`, even when rank changes.
3. Use a connection generation or abort controller to discard stale responses after a reset, patient change or logout. A new session clears history. If an old HTTP response conflicts with the active socket session, fetch the current board again. Never compare sequence numbers across sessions.
4. Merge history only for the requested patient and active session, up to the confirmed hour. Backfill on selection, reconnect or sequence gaps. Never let late history overwrite a newer point. Keep only released rows in memory.
5. On unexpected disconnect, show **Reconnecting · last confirmed hour N**, disable commands and retry with bounded backoff. Fetch current state and history on recovery. A quiet paused socket is expected. A 401 or socket 4401 requires a new token. A 503 or 1013 should prompt the operator to check the model bundle and retry. A 1008 indicates an unsupported client message.
6. Close sockets and cancel requests and timers on logout or unmount. One subject shares a clock across tabs. The server uses one worker and discards idle sessions after an hour.

### Display rules

- Keep **Synthetic replay · Research only** visible on every replay view, including loading and disconnected states. Label demo patients by their supplied IDs. Do not invent names, demographics or diagnoses.
- Display `score` as a percentage and `score_change × 100` as signed percentage points. Describe the target as the first positive dataset flag in the next six hours. Avoid presenting a calibrated probability of clinical onset.
- Label `alert` as **Review flagged** or **No flag**. Display `rule_alert` separately. Draw `prediction.threshold` on the same scale as the score. Both flags use two consecutive hours. Use server flags even at the first displayed hour, which has prior context.
- Show the model, version, prediction horizon and units from `prediction`. Plot actual hourly points without smoothing. Keep measurements distinct from forecasts at `hour + horizon_hours`, even when that lies past the replay end. Never extend the observed trace with predicted values.
- Map `HR`, `O2Sat`, `Temp`, `SBP`, `DBP` and `Resp` to readable labels. Show both blood pressure values with separate missing states. Use **No reading** and a visible line gap for nulls. Never fill gaps with forecasts, zeros or earlier readings.
- Show `description` verbatim as plain text under **What changed**. Keep the timeline functional without an LLM. Do not infer causes, recommend treatment or use a green “safe” indicator. The default model missed all positive hours in the short-history evaluation subgroup.

## Document workspace

Keep this view independent of replay. The server has no patient-directory or login endpoint. Accept an explicitly supplied, authorized synthetic patient ID. Use the [document and query routes](docs/backend.md#api-reference) and generated OpenAPI schema for exact fields. All document requests require a server-side patient grant.

- Upload PDF, PNG, JPEG, TXT or DOCX using multipart field `file`. List with `page` and `page_size`. Show uploaded, processing, processed, failed and quarantined states. Poll pending items with a bounded interval. Support reprocessing and explicit confirmation before deletion.
- Offer **Retrieve evidence** for local results and **Ask a question** for verified queries. Show citations, page references, conflicts, missing information, uncertainty and the returned verification summary. Render retrieved content as inert text.
- Distinguish verified facts from hypotheses. Handle `insufficient_evidence`, `verification_failed`, `privacy_blocked`, `safety_escalation` and `external_unavailable` as distinct outcomes. Honor clinician review notices. Never supply a fabricated answer.
- Scope conversation IDs to the signed-in user and selected document patient. Offer a new conversation and deletion. Clear documents, drafts, answers and outstanding requests when changing identity or patient. Show a clear access-denied state on 403.
- The dashboard must remain usable when PostgreSQL, OCR or providers are unavailable. Keep privacy defaults intact. Never send replay IDs, scores or streams to the document API automatically.

## Developer setup

1. Follow [backend setup](README.md#start-the-api). Install `python -m pip install -e ".[dev,replay]"` in the backend environment. Run from the repository root with one Uvicorn worker. Replay needs a valid application secret and trusted model files. The document workflow additionally needs PostgreSQL, migrations and grants.
2. Obtain the trusted `vitalwatch_v1.zip` privately from the project owner or reproduce it using [the notebooks](ml/README.md#start-locally). Extract directly into `models/temporal/v1/` so `settings.json` sits at that level. For the original handoff archive, verify SHA-256 `DCB6E9AFAAC7FE789CD54FA24E827D36898FB704E6D22880BDEF6FEE5FD90601`. Retraining will produce a different archive. Never commit model files or patient data.
3. Verify the bundle with `python -m app.cli replay`. This terminal command runs independently of the HTTP server. It does not authenticate a browser.
4. Use a short-lived JWT from the local backend operator matching [the server's token contract](app/core/auth.py). For local development provide a masked token entry and a disconnect action. Keep tokens in memory only. Never put tokens in URLs, logs, browser storage, screenshots or committed files. Keep signing secrets and provider keys on the server.
5. Proxy `/api` to `http://127.0.0.1:8000` in Vite with WebSocket upgrades enabled. Preserve the path prefix. Use same-origin deployment. Keep model files, raw records and backend secrets outside the frontend build.
6. Use typed synthetic fixtures in tests when the bundle is unavailable. Clearly report untested live paths. Never silently fall back to fake values in the running application.

## Acceptance walkthrough

- [ ] On desktop and mobile, the initial board shows six synthetic patients. Selection survives changes in rank.
- [ ] Play the full 24-hour replay, pause, step, change speed, reconnect, inspect history, complete and reset. Confirm one point per released hour for each patient.
- [ ] Select S05 at hour 53. Confirm missing oxygen saturation, temperature and both pressure readings. Verify forecasts stay distinct.
- [ ] Check two-hour alert flags, percentage-point formatting, chart units, short histories and a forecast beyond hour 72.
- [ ] Exercise expired credentials, stale responses, two different users, missing model files and a backend restart. A previous session must never repopulate the board.
- [ ] With a granted synthetic document patient, test upload, retrieval, citations, abstention, reprocessing, conversation clearing and deletion. Verify a denied patient cannot see retained data.
- [ ] Verify keyboard navigation, reduced motion, contrast and layout at 320, 768 and 1440 px. Run lint, type checks, automated tests and a production build. Document commands, screenshots with synthetic data only and any remaining integration gaps.
