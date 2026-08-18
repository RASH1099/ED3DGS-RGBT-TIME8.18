#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: train_scene.sh GPU DATASET WORK_ROOT ITERATIONS}
DATASET=${2:?usage: train_scene.sh GPU DATASET WORK_ROOT ITERATIONS}
WORK_ROOT=${3:?usage: train_scene.sh GPU DATASET WORK_ROOT ITERATIONS}
ITERATIONS=${4:?usage: train_scene.sh GPU DATASET WORK_ROOT ITERATIONS}
[[ "$ITERATIONS" == 64 || "$ITERATIONS" == 30000 ]] || {
  echo "ITERATIONS must be 64 or 30000" >&2; exit 3; }

PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
DYNAMIC="$WORK_ROOT/dynamic_selection"
REPORTS="$WORK_ROOT/reports"
CONFIG="$CODE/configs/covers_geoflowsync.py"
if [[ "$ITERATIONS" == 64 ]]; then TAG=short_run_64; else TAG=full_run_30000; fi
OUTPUT="$WORK_ROOT/outputs/$TAG"
LOG="$REPORTS/$TAG.log"

[[ -f "$TEACHER/RUN_COMPLETE" && -f "$TEACHER/RGB_TEACHER_COMPLETE" ]] || {
  echo "RGB Teacher is incomplete" >&2; exit 4; }
[[ -f "$DYNAMIC/dynamic_selection.json" && -f "$DYNAMIC/dynamic_gaussian_ids.pt" ]] || {
  echo "Dynamic selection is incomplete" >&2; exit 4; }
if [[ "$ITERATIONS" == 30000 ]]; then
  "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"] == "PASS" and r["best_shift_frames"] == 0' \
    "$REPORTS/short_run_audit.json"
fi
[[ ! -e "$OUTPUT" && ! -e "$LOG" ]] || {
  echo "Refusing existing Stage2 artifact: $TAG" >&2; exit 4; }
mkdir -p "$WORK_ROOT/outputs" "$REPORTS"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ED3DGS_ITERATIONS="$ITERATIONS" ED3DGS_R25_FOURARM=full
export ED3DGS_STAGE2_TEACHER="$TEACHER"
export ED3DGS_GEOFLOW_DYNAMIC_SELECTION="$DYNAMIC"
export ED3DGS_THERMAL_FRAME_SHIFT=8 ED3DGS_STRICT_COMMON_SUPPORT_V33=1
export ED3DGS_R25_DUAL_SUPPORT=1 ED3DGS_GEOFLOW_SOFTVOLUME_V1=1
export ED3DGS_V34_AFFINE_CLOCK=0 ED3DGS_BLOCK_CALIBRATION_V34=1
unset ED3DGS_R25_MATCHED_ARM ED3DGS_V33_ARM ED3DGS_INTERNAL_CLOCK_V30 \
  ED3DGS_INTERNAL_CLOCK_V34 ED3DGS_THERMAL_ENDPOINT_DRIFT_V34 \
  ED3DGS_EVAL_THERMAL_FRAME_SHIFT PYTHONOPTIMIZE

"$PYTHON" "$CODE/train.py" -s "$DATASET" -m "$OUTPUT" -r 2 \
  --configs "$CONFIG" --seed 6666 --save_iterations "$ITERATIONS" \
  --checkpoint_iterations "$ITERATIONS" 2>&1 | tee "$LOG"
"$PYTHON" "$CODE/geoflowsync/audit/training.py" --arm full \
  --output "$OUTPUT" --log "$LOG" --teacher "$TEACHER" \
  --iterations "$ITERATIONS"
touch "$OUTPUT/RUN_COMPLETE"

if [[ "$ITERATIONS" == 64 ]]; then
  "$CODE/scripts/validate_short_run.sh" "$GPU" "$DATASET" "$WORK_ROOT"
fi
echo "GEOFLOWSYNC_STAGE2_COMPLETE $OUTPUT"
