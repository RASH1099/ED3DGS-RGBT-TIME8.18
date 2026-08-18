#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: prepare_dynamic_selection.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: prepare_dynamic_selection.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: prepare_dynamic_selection.sh GPU DATASET WORK_ROOT}
PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
DYNAMIC="$WORK_ROOT/dynamic_selection"
REPORTS="$WORK_ROOT/reports"
LOG="$REPORTS/dynamic_selection.log"
CONFIG="$CODE/arguments/202608_FCTC/covers_fctc_rgbteacher_s6666_v2.py"

[[ -f "$TEACHER/RUN_COMPLETE" && -f "$TEACHER/RGB_TEACHER_COMPLETE" ]] || {
  echo "RGB Teacher is incomplete" >&2; exit 4; }
[[ ! -e "$DYNAMIC" && ! -e "$LOG" ]] || {
  echo "Refusing existing dynamic-selection artifact" >&2; exit 4; }
mkdir -p "$REPORTS"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset ED3DGS_THERMAL_FRAME_SHIFT ED3DGS_EVAL_THERMAL_FRAME_SHIFT \
  ED3DGS_R25_FOURARM ED3DGS_R25_MATCHED_ARM ED3DGS_V33_ARM \
  ED3DGS_INTERNAL_CLOCK_V30 ED3DGS_INTERNAL_CLOCK_V34 \
  ED3DGS_GEOFLOW_SOFTVOLUME_V1 PYTHONOPTIMIZE

"$PYTHON" "$CODE/select_geoflowsync_dynamic_v1.py" \
  -s "$DATASET" -m "$TEACHER" -r 2 --configs "$CONFIG" \
  --output "$DYNAMIC" --report "$DYNAMIC/dynamic_selection_v1.json" \
  --seed 6666 2>&1 | tee "$LOG"
echo "DYNAMIC_SELECTION_COMPLETE $DYNAMIC"
