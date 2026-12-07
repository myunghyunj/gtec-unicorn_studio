@echo off
setlocal
set "ROOT_DIR=%~dp0"
set "PY_EXE=%ROOT_DIR%.venv\Scripts\python.exe"
set "REQ_FILE=%ROOT_DIR%requirements.txt"
set "STAMP_FILE=%ROOT_DIR%.venv\.unicorn_setup_complete"

set "NEEDS_SETUP=1"
if exist "%PY_EXE%" if exist "%STAMP_FILE%" if exist "%REQ_FILE%" (
    "%PY_EXE%" -c "import hashlib, pathlib, sys; req = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest().lower(); stamp = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8').strip().lower(); sys.exit(0 if req == stamp else 1)" "%REQ_FILE%" "%STAMP_FILE%" >nul 2>&1
    if not errorlevel 1 set "NEEDS_SETUP=0"
)

if not "%NEEDS_SETUP%"=="1" goto launch_app
echo Python environment ^(.venv^) is missing or out of date. Running setup...
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT_DIR%scripts\setup_windows.ps1"
if errorlevel 1 exit /b %ERRORLEVEL%

:launch_app
if not exist "%PY_EXE%" (
    echo ERROR: Python virtual environment not found at "%PY_EXE%". 1>&2
    exit /b 1
)
"%PY_EXE%" -B "%ROOT_DIR%view_eeg.py" %*
exit /b %ERRORLEVEL%
