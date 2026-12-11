@echo off
REM Starts OmniSearch on http://127.0.0.1:8000 (Ctrl+C to stop).
cd /d "%~dp0backend"
if not exist ..\.venv\Scripts\python.exe (echo Run setup.bat first. & exit /b 1)
start "" http://127.0.0.1:8000
..\.venv\Scripts\python -m uvicorn omnisearch.api:app --host 127.0.0.1 --port 8000
