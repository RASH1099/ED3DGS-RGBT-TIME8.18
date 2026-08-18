#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: run_gate64_phase.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: run_gate64_phase.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: run_gate64_phase.sh GPU DATASET WORK_ROOT}
PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
DYNAMIC="$WORK_ROOT/dynamic_selection"
MODEL="$WORK_ROOT/outputs/full_gate64"
EVAL="$WORK_ROOT/evaluation/gate64_phase"
AUDIT="$WORK_ROOT/reports/gate64_phase_audit_v1.json"
CONFIG="$CODE/arguments/time_pose/covers_r25_fourarm_fullscene_v1.py"
SUPPORT="$CODE/fixed_support_contract_v1.json"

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

"$PYTHON" "$CODE/render_fourarm_eval_v1.py" -s "$DATASET" -m "$MODEL" -r 2 \
  --configs "$CONFIG" --iteration 64 --output-root "$EVAL" --arm full \
  --support-contract "$SUPPORT" --expected-test-shift 8
"$PYTHON" "$CODE/audit_gate64_phase_v1.py" --eval-root "$EVAL" --output "$AUDIT"
touch "$WORK_ROOT/GATE64_PHASE_COMPLETE"
echo "GATE64_PHASE_COMPLETE $AUDIT"
