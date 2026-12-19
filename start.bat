@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
set RUN=runs
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless=false --server.address=127.0.0.1
if errorlevel 1 goto failed
exit /b
:failed
echo Check your internet connection and Python 3.12 installation.
pause
