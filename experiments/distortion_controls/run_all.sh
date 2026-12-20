#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$HOME/Documents/turbulence_research"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then echo "ERROR: Python environment not found: $PY" >&2; exit 1; fi
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$PWD/ultralytics_settings"
export MPLCONFIGDIR="$PWD/matplotlib_settings"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
"$PY" self_test.py
"$PY" extension.py --root "$ROOT" --previous "$HOME/Downloads/spl_revision_batch"
