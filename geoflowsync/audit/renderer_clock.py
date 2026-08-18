#!/usr/bin/env python3
"""Verify that a pure-forward renderer consumed the saved temporal clock."""

import argparse
import json
import math
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--contract", required=True, type=Path)
parser.add_argument("--expected-count", required=True, type=int)
args = parser.parse_args()

contract = json.loads(args.contract.read_text())
offset = float(contract["loaded_offset_frames"])
checks = {
    "status": contract.get("status") == "PASS",
    "rendered_count": contract.get("rendered_support_count") == args.expected_count,
    "renderer_clock_applied": contract.get("renderer_temporal_branch_applied_all") is True,
    "truth_cleared": contract.get("truth_metadata_cleared_before_forward") is True,
    "renderer_does_not_read_truth": contract.get("renderer_reads_shift_truth") is False,
    "no_tto": contract.get("test_time_pose_or_fov_optimization") is False,
    "finite_offset": math.isfinite(offset),
    "actual_min_matches": abs(float(
        contract["renderer_actual_delta_min_frames"]) - offset) <= 5e-4,
    "actual_max_matches": abs(float(
        contract["renderer_actual_delta_max_frames"]) - offset) <= 5e-4,
}
if not all(checks.values()):
    raise RuntimeError("Renderer clock Gate failed: " + json.dumps(checks, sort_keys=True))
print("RENDERER_CLOCK_GATE_PASS " + json.dumps(checks, sort_keys=True))
