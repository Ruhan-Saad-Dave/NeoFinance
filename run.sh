#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "[ERROR] Python 3.9+ is required but was not found on PATH." >&2
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[NeoFinance] Creating virtual environment in .venv ..."
    "$PYTHON_BIN" -m venv .venv
fi

if [ ! -f ".venv/.installed" ]; then
    echo "[NeoFinance] Installing dependencies (first run only)..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/pip install -e .
    touch .venv/.installed
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    echo "[NeoFinance] Tip: You can enter API keys in the Settings UI or copy .env.example to .env."
fi

echo "[NeoFinance] Launching local web interface..."
exec .venv/bin/neofinance "$@"
