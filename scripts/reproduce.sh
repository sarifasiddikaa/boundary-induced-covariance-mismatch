#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; fi
export PYTHONDONTWRITEBYTECODE=1
"$PY" scripts/verify_bundle.py
case "${1:-quick}" in
 quick)
   "$PY" experiments/distortion_controls/self_test.py
   "$PY" experiments/covariance_calibration/self_test.py
   ;;
 archive)
   "$PY" experiments/covariance_calibration/audit.py --archive "$ROOT/data/archives/spl_revision_results.zip" --history "$ROOT/data/archives/final_audit_results.zip" --out "$ROOT/reproduced/covariance_calibration"
   ;;
 controls)
   "$PY" scripts/reproduce_controls.py
   ;;
 masks)
   ANN="${COCO_ANNOTATIONS:-$HOME/Documents/turbulence_research/data/coco_val/annotations/instances_val2017.json}"
   if [[ ! -f "$ANN" ]]; then echo "Set COCO_ANNOTATIONS to the original instances_val2017.json" >&2; exit 1; fi
   "$PY" experiments/covariance_calibration/oracle.py --archive "$ROOT/data/archives/spl_revision_results.zip" --annotations "$ANN" --out "$ROOT/reproduced/warped_mask_reference"
   ;;
 *) echo "Usage: bash scripts/reproduce.sh {quick|archive|controls|masks}" >&2; exit 2;;
esac
