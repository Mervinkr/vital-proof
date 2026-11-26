@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
    echo uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)
if not exist ".venv-vitalproof\Scripts\python.exe" (
    uv venv --python 3.12 .venv-vitalproof
    if errorlevel 1 goto failed
)
set "VITAL_PY=.venv-vitalproof\Scripts\python.exe"
uv pip sync --python "%VITAL_PY%" requirements-lock.txt
if errorlevel 1 goto failed
echo Open http://127.0.0.1:8765/ in your browser.
uv run --python "%VITAL_PY%" python vitalproof_ui.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo VitalProof could not start. Check the error above.
pause
exit /b 1
