#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?usage: run_covers_pipeline.sh GPU DATASET WORK_ROOT}
DATASET=${2:?usage: run_covers_pipeline.sh GPU DATASET WORK_ROOT}
WORK_ROOT=${3:?usage: run_covers_pipeline.sh GPU DATASET WORK_ROOT}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
export PYTHON

"$PYTHON" "$CODE/audit_release.py" --root "$CODE"
mkdir -p "$WORK_ROOT"

if [[ ! -f "$WORK_ROOT/rgb_teacher/RUN_COMPLETE" ]]; then
  "$CODE/scripts/train_rgb_teacher.sh" "$GPU" "$DATASET" "$WORK_ROOT"
fi
if [[ ! -f "$WORK_ROOT/dynamic_selection/dynamic_selection_v1.json" ]]; then
  "$CODE/scripts/prepare_dynamic_selection.sh" "$GPU" "$DATASET" "$WORK_ROOT"
fi
if [[ ! -f "$WORK_ROOT/GATE64_PHASE_COMPLETE" ]]; then
  "$CODE/scripts/train_main.sh" "$GPU" "$DATASET" "$WORK_ROOT" 64
fi
if [[ ! -f "$WORK_ROOT/outputs/full_full30000/RUN_COMPLETE" ]]; then
  "$CODE/scripts/train_main.sh" "$GPU" "$DATASET" "$WORK_ROOT" 30000
fi
if [[ ! -f "$WORK_ROOT/evaluation/formal/EVAL_COMPLETE" ]]; then
  "$CODE/scripts/evaluate_covers.sh" "$GPU" "$DATASET" "$WORK_ROOT"
fi

echo "COVERS_GEOFLOWSYNC_PIPELINE_COMPLETE $WORK_ROOT"
