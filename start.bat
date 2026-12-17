@echo off
rem Start VitalWatch locally: embedded PostgreSQL + API (port 8000) and the dashboard (port 5173).
rem Stop each window with Ctrl+C so the embedded database shuts down cleanly.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Python environment .venv not found. Create it and install the project first.
  pause
  exit /b 1
)
if not exist "frontend\node_modules" (
  echo Installing frontend dependencies...
  call npm --prefix frontend install
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

start "VitalWatch API - Ctrl+C to stop" cmd /k ".venv\Scripts\python.exe -m app.demo --external-ai"
start "VitalWatch dashboard - Ctrl+C to stop" cmd /k "npm --prefix frontend run dev"

echo Waiting for the database and API on http://127.0.0.1:8000 ...
set tries=0
:wait
curl -sf -o nul http://127.0.0.1:8000/api/v1/health && goto ready
set /a tries+=1
if %tries% geq 90 (
  echo The API did not start. Check the "VitalWatch API" window for the error.
  pause
  exit /b 1
)
timeout /t 2 /nobreak >nul
goto wait

:ready
start "" http://localhost:5173
echo VitalWatch is running: dashboard http://localhost:5173, API http://127.0.0.1:8000
