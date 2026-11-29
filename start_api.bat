@echo off
rem Starts the FraudShield REST API on http://127.0.0.1:8000 (interactive docs at /docs).
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist ".venv\Scripts\python.exe" (
    echo Run start.bat once first to create the virtual environment.
    pause
    exit /b 1
)
echo FraudShield API: http://127.0.0.1:8000/docs   (Ctrl+C to stop)
".venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port 8000
