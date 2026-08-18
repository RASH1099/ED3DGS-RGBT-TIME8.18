#!/usr/bin/env python3
"""Fail-closed audit for the Covers R25 four-arm exact-budget panel."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


ARMS = {
    "baseline": (False, False),
    "time_only": (True, False),
    "pose_only": (False, True),
    "full": (True, True),
}
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


parser = argparse.ArgumentParser()
parser.add_argument("--arm", required=True, choices=tuple(ARMS))
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--log", required=True, type=Path)
parser.add_argument("--teacher", required=True, type=Path)
parser.add_argument("--iterations", required=True, type=int, choices=(64, 30000))
args = parser.parse_args()

if args.arm != "full":
    raise RuntimeError("R25 dual-support experiment is released only for full")

time_enabled, pose_enabled = ARMS[args.arm]
report_path = args.output / "stage2_training_result.json"
report = json.loads(report_path.read_text())
teacher = args.teacher / "point_cloud" / "iteration_30000"
teacher_hashes_before = report.get("teacher_hashes_before") or {}
if not teacher_hashes_before:
    raise RuntimeError("Training report has no RGB Teacher hashes")
log = args.log.read_text(errors="replace")
counts = report.get("optimizer_update_counts") or {}
phase_counts = counts.get("optimizer_phase_iterations") or {}
trained = args.output / "point_cloud" / f"iteration_{args.iterations}"
scene_files = ("point_cloud.ply", "deformation.pth")
scene_changed = all((trained / name).is_file() for name in scene_files) and any(
    sha256(trained / name) != sha256(teacher / name) for name in scene_files)
teacher_on_disk = {name: sha256(teacher / name)
                   for name in teacher_hashes_before}

internal = report.get("in_process_internal_clock") or {}
stage1_path = args.output / "geoflow_stage1_report.json"
stage1 = json.loads(stage1_path.read_text()) if stage1_path.is_file() else {}
renderer_gate_path = args.output / "training_renderer_clock_gate_v1.json"
renderer_gate = json.loads(renderer_gate_path.read_text()) \
    if renderer_gate_path.is_file() else {}
renderer_rows = renderer_gate.get("renderer_forward_rows") or []
dual_support = report.get("dual_support") or {}
fixed_support = json.loads(
    (Path(__file__).resolve().parent / "fixed_support_contract_v1.json").read_text())
fixed_names = fixed_support.get("support_names") or []
reconstruction_names = set(dual_support.get("selected_names") or [])
expected_train_names = set()
for name in fixed_names:
    match = re.fullmatch(r"(.+_)(\d{4})(\.png)", name)
    if match is None or int(match.group(2)) < 1:
        raise RuntimeError(f"Invalid fixed test-camera name: {name}")
    expected_train_names.add(
        f"{match.group(1)}{int(match.group(2)) - 1:04d}{match.group(3)}")
final_offset = report.get("final_offset_frames")
pose_rows = report.get("thermal_pose_by_side") or {}
pose_values_finite = all(
    finite(row.get(key))
    for row in pose_rows.values()
    for key in ("rotation_degrees", "translation_fraction_of_extent"))
pose_changed = any(
    abs(float(row.get("rotation_degrees", 0.0))) > 0.0
    or abs(float(row.get("translation_fraction_of_extent", 0.0))) > 0.0
    for row in pose_rows.values())
pose_bounded = all(
    float(row["rotation_degrees"]) <= 5.0001
    and float(row["translation_fraction_of_extent"]) <= 0.10001
    for row in pose_rows.values()) if pose_rows else not pose_enabled
expected_clock_updates = 0
expected_phases = ({"calibration": args.iterations // 2,
                    "reconstruction": args.iterations // 2,
                    "warmup": 0, "joint": 0}
                   if (time_enabled or pose_enabled) else
                   {"calibration": 0, "reconstruction": 0,
                    "warmup": 0, "joint": args.iterations})

checks = {
    "schema": report.get("schema") == "covers_geoflowsync_matched_result_v1",
    "arm": report.get("arm") == args.arm,
    "covers_per_scene": report.get("scene") == "Covers"
        and report.get("per_scene") is True,
    "iterations_exact": report.get("iterations") == args.iterations,
    "shift_plus8": report.get("observed_dataset_frame_shift") == 8,
    "support_218": report.get("train_camera_count") == 218,
    "dual_support_schema": dual_support.get("schema") ==
        "covers_r25_blind_dual_support_v1",
    "dual_support_blind": dual_support.get("selection_inputs") ==
        ["learned_offset_frames", "trajectory_bounds"]
        and dual_support.get("shift_truth_used_for_selection") is False,
    "reconstruction_support_expanded":
        report.get("reconstruction_camera_count") ==
        dual_support.get("reconstruction_camera_count")
        and int(report.get("reconstruction_camera_count", 0)) >= 256,
    "formal_support_covered": len(fixed_names) == 256
        and expected_train_names == reconstruction_names,
    "selected_observations_valid":
        dual_support.get("selected_observation_shifts_audit_only") == [8],
    "formal_false": report.get("formal_test_cameras_constructed") is False,
    "teacher_immutable": report.get("teacher_hashes_before") ==
        report.get("teacher_hashes_after"),
    "teacher_exact": teacher_on_disk == teacher_hashes_before,
    "scene_changed": scene_changed,
    "time_flag": report.get("temporal_alignment_enabled") is time_enabled,
    "pose_flag": report.get("thermal_pose_enabled") is pose_enabled,
    "intrinsics_frozen": float(report.get("thermal_intrinsic_lr", -1)) == 0.0,
    "no_candidates": report.get("candidate_enumeration") is False,
    "scene_every_iteration": report.get("scene_optimizer_every_iteration") is True,
    "gaussian_steps_exact": counts.get("gaussian_optimizer_steps") == args.iterations,
    "gaussian_target_exact": counts.get("target_gaussian_optimizer_steps") == args.iterations,
    "last_gaussian_step_exact": counts.get("last_gaussian_step_iteration") == args.iterations,
    "saved_after_final_step": counts.get("scene_save_step_counts", {}).get(
        str(args.iterations)) == args.iterations,
    "checkpoint_after_final_step": counts.get("checkpoint_step_counts", {}).get(
        str(args.iterations)) == args.iterations,
    "phase_partition_exact": all(phase_counts.get(key) == value
                                  for key, value in expected_phases.items()),
    "clock_cadence": counts.get("clock_stage2_updates") == expected_clock_updates,
    "training_renderer_clock_gate": (
        renderer_gate.get("schema") ==
        "covers_geoflowsync_training_renderer_clock_gate_v1"
        and renderer_gate.get("status") == "PASS"
        and renderer_gate.get("formal_camera_count") == 0
        and renderer_gate.get("all_train_camera_count") == 266
        and renderer_gate.get("reconstruction_camera_count") == 256
        and renderer_gate.get("raw_override_leak_count") == 0
        and renderer_gate.get("category_counts") == {
            "left_touched": 109,
            "right_touched": 109,
            "left_untouched": 19,
            "right_untouched": 19,
        }
        and len(renderer_rows) == 4
        and {row.get("category") for row in renderer_rows} == {
            "left_touched", "right_touched",
            "left_untouched", "right_untouched"}
        and all(finite(row.get("renderer_delta_frames"))
                and finite(final_offset)
                and abs(float(row["renderer_delta_frames"])
                        - float(final_offset)) <= 5.0e-4
                for row in renderer_rows)
        and renderer_gate.get("test_time_optimization") is False
    ),
    "clock_contract": (
        report.get("initial_temporal_bootstrap") is None
        and report.get("clock_module") == "geoflow_softvolume_v1"
        and report.get("clock_frozen_during_reconstruction") is True
        and internal.get("schema") == "geoflowsync_matched_inprocess_clock_v1"
        and internal.get("status") == "PASS"
        and internal.get("initial_raw") == 0.0
        and internal.get("external_bootstrap_or_report_loaded") is False
        and internal.get("shift_truth_input") is False
        and internal.get("hard_argmin_selection") is False
        and internal.get("topk_selection") is False
        and internal.get("fixed_dense_cost_volume") is True
        and internal.get("candidate_enumeration_in_optimizer") is False
        and internal.get("scene_frame_step_per_side_frame") == 2.0
        and internal.get("selected_camera_count") == 218
        and internal.get("optimizer_steps") == 0
        and internal.get("scene_steps") == 0
        and internal.get("pose_steps") == 0
        and internal.get("raw_requires_grad_after_stage1") is False
        and internal.get("clock_frozen_in_reconstruction") is True
        and stage1 == internal
        and report.get("temporal_raw_same_object_end_to_end") is True
        and finite(final_offset)
        and abs(float(final_offset) - 8.0) <= 2.0
    ) if time_enabled else final_offset is None,
    "geoflow_only_log": "GEOFLOW_MATCHED_STAGE1_COMPLETE" in log
        and "V34_STAGE2_CLOCK_STEP" not in log
        and "V34_BLIND_CLOCK_BEGIN" not in log,
    "pose_contract": (
        set(pose_rows) == {"left", "right"}
        and report.get("thermal_pose_unique_rotation_parameters") == 2
        and report.get("thermal_pose_unique_translation_parameters") == 2
        and pose_values_finite and pose_changed and pose_bounded
    ) if pose_enabled else (
        pose_rows == {}
        and report.get("thermal_pose_unique_rotation_parameters") == 0
        and report.get("thermal_pose_unique_translation_parameters") == 0),
    "clean_log": not any(token in log for token in (
        "Traceback", "RuntimeError", "CUDA error", "out of memory", "Killed",
        "Non-finite")),
}

passed = all(checks.values())
audit = {
    "schema": "covers_geoflowsync_matched_audit_v1",
    "status": "PASS" if passed else "FAIL",
    "arm": args.arm,
    "iterations": args.iterations,
    "final_offset_frames": final_offset,
    "thermal_pose_by_side": pose_rows,
    "checks": checks,
    "report_sha256": sha256(report_path),
    "training_renderer_clock_gate_sha256": (
        sha256(renderer_gate_path) if renderer_gate_path.is_file() else None),
    "log_sha256": sha256(args.log),
}
audit_path = args.output / "r25_fourarm_dualsupport_audit_v1.json"
if audit_path.exists():
    raise RuntimeError("Refusing existing four-arm audit")
audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print("R25_FOURARM_V1_" + audit["status"] + " " +
      json.dumps(audit, sort_keys=True))
if not passed:
    raise SystemExit(9)
