@echo off
rem Double-click to start. The first run installs the packages (needs internet and Python 3.11+).
cd /d "%~dp0"
set "ENVDIR=%LOCALAPPDATA%\soil-model-lab"
if exist "%ENVDIR%\Scripts\streamlit.exe" goto start
where py >nul 2>nul && (py -3 -m venv "%ENVDIR%") || (python -m venv "%ENVDIR%")
if not exist "%ENVDIR%\Scripts\python.exe" (
  echo Python was not found. Install it from https://www.python.org/downloads/ and try again.
  pause
  exit /b 1
)
"%ENVDIR%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo The packages could not be installed. Check the internet connection and try again.
  pause
  exit /b 1
)
:start
"%ENVDIR%\Scripts\python.exe" -m streamlit run app.py --server.address localhost
pause