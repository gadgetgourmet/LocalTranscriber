@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m local_transcribe
) else (
    uv run python -m local_transcribe
)
if errorlevel 1 pause
