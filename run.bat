@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m local_transcriber
) else (
    uv run python -m local_transcriber
)
if errorlevel 1 pause
