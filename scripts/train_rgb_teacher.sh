#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: train_rgb_teacher.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: train_rgb_teacher.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: train_rgb_teacher.sh GPU DATASET WORK_ROOT}
PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
REPORTS="$WORK_ROOT/reports"
LOG="$REPORTS/rgb_teacher.log"
CONFIG="$CODE/arguments/202608_FCTC/covers_fctc_rgbteacher_s6666_v2.py"

[[ -d "$DATASET" ]] || { echo "Missing dataset: $DATASET" >&2; exit 3; }
[[ ! -e "$TEACHER" && ! -e "$LOG" ]] || {
  echo "Refusing existing RGB Teacher artifact" >&2; exit 4; }
mkdir -p "$REPORTS"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ED3DGS_ITERATIONS=30000
unset ED3DGS_R25_FOURARM ED3DGS_R25_MATCHED_ARM ED3DGS_V33_ARM \
  ED3DGS_INTERNAL_CLOCK_V30 ED3DGS_INTERNAL_CLOCK_V34 \
  ED3DGS_GEOFLOW_SOFTVOLUME_V1 ED3DGS_THERMAL_FRAME_SHIFT \
  ED3DGS_EVAL_THERMAL_FRAME_SHIFT ED3DGS_STAGE2_TEACHER \
  ED3DGS_GEOFLOW_DYNAMIC_SELECTION PYTHONOPTIMIZE

"$PYTHON" "$CODE/train.py" -s "$DATASET" -m "$TEACHER" -r 2 \
  --configs "$CONFIG" --seed 6666 --save_iterations 30000 \
  --checkpoint_iterations 30000 2>&1 | tee "$LOG"
"$PYTHON" "$CODE/audit_rgb_teacher.py" --output "$TEACHER" --log "$LOG"
touch "$TEACHER/RGB_TEACHER_COMPLETE" "$TEACHER/RUN_COMPLETE"
echo "RGB_TEACHER_COMPLETE $TEACHER"
