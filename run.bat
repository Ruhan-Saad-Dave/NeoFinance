@echo off
setlocal

cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.9+ is required but was not found on PATH.
    echo Download Python from https://www.python.org/downloads/ and re-run this script.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [NeoFinance] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

if not exist ".venv\.installed" (
    echo [NeoFinance] Installing dependencies ^(first run only^)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -e .
    if errorlevel 1 exit /b 1
    echo ok > ".venv\.installed"
)

if not exist ".env" (
    if exist ".env.example" (
        echo [NeoFinance] Tip: You can enter API keys in the Settings UI or copy .env.example to .env.
    )
)

echo [NeoFinance] Launching local web interface...
".venv\Scripts\neofinance.exe" %*
