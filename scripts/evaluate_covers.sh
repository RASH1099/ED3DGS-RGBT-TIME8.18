#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: evaluate_covers.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: evaluate_covers.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: evaluate_covers.sh GPU DATASET WORK_ROOT}
PYTHON=${PYTHON:-python}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TEACHER="$WORK_ROOT/rgb_teacher"
DYNAMIC="$WORK_ROOT/dynamic_selection"
MODEL="$WORK_ROOT/outputs/full_full30000"
GATE="$WORK_ROOT/evaluation/formal_clock_gate"
EVAL="$WORK_ROOT/evaluation/formal"
REPORT="$WORK_ROOT/reports/formal_eval"
RENDER_LOG="$REPORT/render.log.pending"
MODEL_MANIFEST="$REPORT/model_inputs.sha256.pending"
CONFIG="$CODE/arguments/time_pose/covers_r25_fourarm_fullscene_v1.py"
SUPPORT="$CODE/fixed_support_contract_v1.json"

[[ -f "$MODEL/RUN_COMPLETE" ]] || { echo "30k training is incomplete" >&2; exit 4; }
"$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"] == "PASS"' \
  "$MODEL/r25_fourarm_dualsupport_audit_v1.json"
"$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"] == "PASS" and r["best_shift_frames"] == 0' \
  "$WORK_ROOT/reports/gate64_phase_audit_v1.json"
[[ ! -e "$GATE" && ! -e "$EVAL" && ! -e "$RENDER_LOG" && ! -e "$MODEL_MANIFEST" ]] || {
  echo "Refusing existing formal-evaluation artifact" >&2; exit 4; }
mkdir -p "$REPORT"
sha256sum \
  "$MODEL/point_cloud/iteration_30000/point_cloud.ply" \
  "$MODEL/point_cloud/iteration_30000/deformation.pth" \
  "$MODEL/point_cloud/iteration_30000/thermal_camera_state.pth" \
  "$MODEL/chkpnt30000.pth" > "$MODEL_MANIFEST"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ED3DGS_ITERATIONS=30000 ED3DGS_R25_FOURARM=full
export ED3DGS_STAGE2_TEACHER="$TEACHER"
export ED3DGS_GEOFLOW_DYNAMIC_SELECTION="$DYNAMIC"
export ED3DGS_EVAL_THERMAL_FRAME_SHIFT=8 ED3DGS_STRICT_COMMON_SUPPORT_V33=1
export ED3DGS_GEOFLOW_SOFTVOLUME_V1=1 ED3DGS_V34_AFFINE_CLOCK=0
unset ED3DGS_THERMAL_FRAME_SHIFT ED3DGS_R25_MATCHED_ARM ED3DGS_V33_ARM \
  ED3DGS_INTERNAL_CLOCK_V30 ED3DGS_INTERNAL_CLOCK_V34 \
  ED3DGS_BLOCK_CALIBRATION_V34 PYTHONOPTIMIZE

"$PYTHON" "$CODE/render_fourarm_eval_v1.py" -s "$DATASET" -m "$MODEL" -r 2 \
  --configs "$CONFIG" --iteration 30000 --output-root "$GATE" --arm full \
  --support-contract "$SUPPORT" --expected-test-shift 8 --trace-gate-views 1
"$PYTHON" "$CODE/verify_renderer_clock_gate.py" \
  --contract "$GATE/render_contract.json" --expected-count 1

"$PYTHON" "$CODE/render_fourarm_eval_v1.py" -s "$DATASET" -m "$MODEL" -r 2 \
  --configs "$CONFIG" --iteration 30000 --output-root "$EVAL" --arm full \
  --support-contract "$SUPPORT" --expected-test-shift 8 2>&1 | tee "$RENDER_LOG"
mv "$MODEL_MANIFEST" "$EVAL/model_inputs.sha256"
mv "$RENDER_LOG" "$EVAL/render.log"

"$PYTHON" "$CODE/verify_locked_eval_gt_r6.py" \
  --eval-root "$EVAL" --render-log "$EVAL/render.log" --expected-shift 8
"$PYTHON" "$CODE/metrics_new.py" --model_paths "$EVAL" \
  --rgb --thermal --batch_size 16 2>&1 | tee "$EVAL/metrics.log"
"$PYTHON" "$CODE/verify_fourarm_eval_v1.py" --arm full \
  --eval-root "$EVAL" --model-manifest "$EVAL/model_inputs.sha256"
"$PYTHON" -c 'import json,sys; a=json.load(open(sys.argv[1])); g=json.load(open(sys.argv[2])); assert a["status"] == "PASS" and g["status"] == "PASS"' \
  "$EVAL/fourarm_eval_audit_v1.json" "$EVAL/locked_gt_manifest_audit_r6.json"
touch "$EVAL/EVAL_COMPLETE"
echo "GEOFLOWSYNC_FORMAL_EVAL_COMPLETE $EVAL"
