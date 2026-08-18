#!/usr/bin/env python3
"""Fail-closed audit for the 30k Covers RGB-only Teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--log", required=True, type=Path)
args = parser.parse_args()

report_path = args.output / "rgb_teacher_training_result.json"
report = json.loads(report_path.read_text())
iteration = args.output / "point_cloud" / "iteration_30000"
state_path = iteration / "thermal_camera_state.pth"
state = torch.load(state_path, map_location="cpu")
counts = report.get("optimizer_update_counts") or {}
log = args.log.read_text(errors="replace")
files = ("point_cloud.ply", "deformation.pth", "thermal_camera_state.pth")
checks = {
    "schema": report.get("schema") == "covers_rgb_teacher_training_result_v1",
    "covers_only": report.get("scene") == "Covers" and report.get("per_scene") is True,
    "rgb_only": report.get("rgb_only_teacher") is True,
    "iterations_30000": report.get("iterations") == 30000,
    "gaussian_steps_30000": counts.get("gaussian_optimizer_steps") == 30000,
    "formal_cameras_false": report.get("formal_test_cameras_constructed") is False,
    "time_off": report.get("temporal_alignment_enabled") is False,
    "pose_off": report.get("thermal_pose_enabled") is False,
    "files_present": all((iteration / name).is_file() for name in files),
    "thermal_camera_state_empty": state.get("num_cameras") == 0
        and state.get("cameras") == [],
    "clean_log": not any(token in log for token in (
        "Traceback", "RuntimeError", "CUDA error", "out of memory", "Killed",
        "Non-finite")),
}
audit = {
    "schema": "covers_rgb_teacher_audit_v1",
    "status": "PASS" if all(checks.values()) else "FAIL",
    "checks": checks,
    "file_sha256": {
        name: sha256(iteration / name) for name in files
        if (iteration / name).is_file()
    },
    "report_sha256": sha256(report_path),
    "log_sha256": sha256(args.log),
}
audit_path = args.output / "rgb_teacher_audit_v1.json"
if audit_path.exists():
    raise RuntimeError(f"Refusing existing audit: {audit_path}")
audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print("RGB_TEACHER_" + audit["status"] + " " + json.dumps(audit, sort_keys=True))
if audit["status"] != "PASS":
    raise SystemExit(9)
