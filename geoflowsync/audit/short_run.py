#!/usr/bin/env python3
"""Pure-forward phase diagnostic for the r20-r4 Gate64 model."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def image_psnr(render_path, gt_path):
    render = load_image(render_path)
    gt = load_image(gt_path)
    if render.shape != gt.shape:
        raise RuntimeError(f"Image shape mismatch: {render.shape} vs {gt.shape}")
    mse = float(np.mean((render - gt) ** 2))
    if not math.isfinite(mse) or mse <= 0.0:
        raise RuntimeError(f"Invalid image MSE: {mse}")
    return -10.0 * math.log10(mse)


parser = argparse.ArgumentParser()
parser.add_argument("--eval-root", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()

if args.output.exists():
    raise RuntimeError(f"Refusing existing phase audit: {args.output}")
contract = json.loads((args.eval_root / "render_contract.json").read_text())
if (contract.get("schema") != "covers_r25_fourarm_eval_v2"
        or contract.get("status") != "PASS"
        or contract.get("rendered_support_count") != 256
        or contract.get("test_time_pose_or_fov_optimization") is not False
        or contract.get("renderer_temporal_branch_applied_all") is not True):
    raise RuntimeError("Input render contract is not a full pure-forward PASS")

method = contract["method"]
thermal_root = args.eval_root / "test" / method / "test_thermal"
renders = sorted((thermal_root / "renders").glob("*.png"))
gts = sorted((thermal_root / "gt").glob("*.png"))
names = contract["support_names"]
if len(renders) != len(gts) or len(renders) != len(names) or len(names) != 256:
    raise RuntimeError("Phase audit requires exactly 256 aligned render/GT/name rows")

side_indices = {"left": [], "right": []}
for index, name in enumerate(names):
    side = "left" if "_left_" in name else "right" if "_right_" in name else None
    if side is None:
        raise RuntimeError(f"Unknown camera side: {name}")
    side_indices[side].append(index)
if {side: len(rows) for side, rows in side_indices.items()} != {
        "left": 128, "right": 128}:
    raise RuntimeError("Unexpected per-side phase support")

phase_psnr = {}
phase_counts = {}
for shift_frames in (-8, 0, 8):
    ordinal_shift = shift_frames // 2
    values = []
    for rows in side_indices.values():
        for position, render_index in enumerate(rows):
            gt_position = position + ordinal_shift
            if 0 <= gt_position < len(rows):
                gt_index = rows[gt_position]
                values.append(image_psnr(renders[render_index], gts[gt_index]))
    phase_psnr[str(shift_frames)] = float(np.mean(values))
    phase_counts[str(shift_frames)] = len(values)

best_shift = max((-8, 0, 8), key=lambda value: phase_psnr[str(value)])
passed = (best_shift == 0
          and phase_psnr["0"] > phase_psnr["-8"]
          and phase_psnr["0"] > phase_psnr["8"])
report = {
    "schema": "covers_geoflowsync_gate64_phase_audit_v1",
    "status": "PASS" if passed else "FAIL",
    "model_iteration": 64,
    "loaded_offset_frames": contract["loaded_offset_frames"],
    "phase_shift_definition":
        "compare render(t) with locked GT(t + shift_frames) within each side",
    "phase_mean_psnr": phase_psnr,
    "phase_pair_counts": phase_counts,
    "best_shift_frames": best_shift,
    "renderer_actual_delta_min_frames":
        contract["renderer_actual_delta_min_frames"],
    "renderer_actual_delta_max_frames":
        contract["renderer_actual_delta_max_frames"],
    "test_time_optimization": False,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print("GATE64_PHASE_" + report["status"] + " " + json.dumps(
    report, sort_keys=True))
if not passed:
    raise SystemExit(9)
