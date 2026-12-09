#!/usr/bin/env bash
# VisionID live demo launcher for Git Bash. Usage: bash run_demo.sh ["Display Name"]
# Uses the project's own venv python directly, so the venv does not have to be activated.
cd "$(dirname "$0")" || exit 1
PY="venv/Scripts/python.exe"
if [ ! -x "$PY" ]; then
    echo "venv python not found: $PY"
    echo "Create it once:  python -m venv venv  then  venv/Scripts/python.exe -m pip install -r requirements.txt"
    exit 1
fi
if [ -n "$1" ]; then
    exec "$PY" scripts/webcam_demo.py --name "$1"
fi
exec "$PY" scripts/webcam_demo.py
