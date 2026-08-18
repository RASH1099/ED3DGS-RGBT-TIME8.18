#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: validate_short_run.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: validate_short_run.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: validate_short_run.sh GPU DATASET WORK_ROOT}
PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
DYNAMIC="$WORK_ROOT/dynamic_selection"
MODEL="$WORK_ROOT/outputs/short_run_64"
EVAL="$WORK_ROOT/evaluation/short_run"
AUDIT="$WORK_ROOT/reports/short_run_audit.json"
CONFIG="$CODE/configs/covers_geoflowsync.py"
SUPPORT="$CODE/assets/covers_eval_support.json"

[[ -f "$MODEL/RUN_COMPLETE" ]] || { echo "Gate64 training is incomplete" >&2; exit 4; }
[[ ! -e "$EVAL" && ! -e "$AUDIT" ]] || {
  echo "Refusing existing Gate64 phase artifact" >&2; exit 4; }

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ED3DGS_ITERATIONS=64 ED3DGS_R25_FOURARM=full
export ED3DGS_STAGE2_TEACHER="$TEACHER"
export ED3DGS_GEOFLOW_DYNAMIC_SELECTION="$DYNAMIC"
export ED3DGS_EVAL_THERMAL_FRAME_SHIFT=8 ED3DGS_STRICT_COMMON_SUPPORT_V33=1
export ED3DGS_GEOFLOW_SOFTVOLUME_V1=1 ED3DGS_V34_AFFINE_CLOCK=0
unset ED3DGS_THERMAL_FRAME_SHIFT ED3DGS_INTERNAL_CLOCK_V30 \
  ED3DGS_INTERNAL_CLOCK_V34 ED3DGS_BLOCK_CALIBRATION_V34 PYTHONOPTIMIZE

"$PYTHON" "$CODE/geoflowsync/evaluation/render.py" -s "$DATASET" -m "$MODEL" -r 2 \
  --configs "$CONFIG" --iteration 64 --output-root "$EVAL" --arm full \
  --support-contract "$SUPPORT" --expected-test-shift 8
"$PYTHON" "$CODE/geoflowsync/audit/short_run.py" --eval-root "$EVAL" --output "$AUDIT"
touch "$WORK_ROOT/SHORT_RUN_COMPLETE"
echo "SHORT_RUN_COMPLETE $AUDIT"
