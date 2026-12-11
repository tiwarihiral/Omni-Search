@echo off
REM One-time setup for OmniSearch. Needs Python 3.11+ (python.org installer, "Add to PATH" ticked).
setlocal
cd /d "%~dp0"

set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY (
  echo Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  exit /b 1
)

echo [1/4] Creating virtual environment...
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || exit /b 1

echo [2/4] Installing Python packages (a few minutes)...
.venv\Scripts\python -m pip install --upgrade pip >nul
.venv\Scripts\python -m pip install -r backend\requirements.txt || exit /b 1

if not exist frontend\dist\index.html (
  echo [3/4] Building the web UI...
  where npm >nul 2>nul || (echo frontend\dist is missing and Node.js is not installed. Copy frontend\dist from the original PC or install Node.js. & exit /b 1)
  pushd frontend
  call npm install || exit /b 1
  call npx vite build || exit /b 1
  popd
) else (
  echo [3/4] Web UI already built.
)

echo [4/4] Downloading models (~750 MB, first time only) and indexing the sample data...
cd backend
..\.venv\Scripts\python scripts\make_sample_corpus.py || exit /b 1
..\.venv\Scripts\python scripts\evaluate.py --reindex || exit /b 1
cd ..

echo.
echo Setup finished. Start the app with run.bat
endlocal
