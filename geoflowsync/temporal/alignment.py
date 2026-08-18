#!/usr/bin/env python3
"""In-process GeoFlow temporal cost volume for matched Covers training.

The module consumes only the RGB teacher and the Thermal images already loaded
by the training Scene.  It never receives the injected shift or a temporal
bootstrap report.  Its side-sequence estimate is converted to the Scene frame
unit using the measured spacing of the RGB trajectory.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import torch

import geoflowsync.temporal.geometry as core
import geoflowsync.temporal.flow as gate
import geoflowsync.temporal.cost_volume as softvolume
import geoflowsync.temporal.runtime as base


SCHEMA = "geoflowsync_matched_inprocess_clock_v1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _full_support_items(side, first, last):
    items = [
        (side, center, stride)
        for center in range(first, last - max(core.STRIDES) + 1)
        for stride in core.STRIDES
    ]
    require(items, f"Empty GeoFlow support: {side}")
    require(all(first <= center and center + stride <= last
                for _, center, stride in items),
            f"GeoFlow pair left observed support: {side}")
    return items


def _thermal_observations(selected_by_side, selected_ordinals):
    raw_groups = []
    for side in ("left", "right"):
        for ordinal in selected_ordinals[side]:
            view = selected_by_side[side][ordinal]
            require(view.thermal_image is not None and view.has_thermal,
                    f"Missing loaded Thermal image: {side} {ordinal}")
            raw_groups.append(core.raw_feature_groups(view.thermal_image))
    stats = core.feature_statistics(raw_groups)
    observations = {"left": {}, "right": {}}
    for side in ("left", "right"):
        for ordinal in selected_ordinals[side]:
            groups = core.standardize_groups(
                core.raw_feature_groups(
                    selected_by_side[side][ordinal].thermal_image), stats)
            observations[side][ordinal] = {
                name: value.detach().cpu().to(torch.float32)
                for name, value in groups.items()
            }
    del raw_groups
    torch.cuda.empty_cache()
    return observations


def learn_in_process(scene, gaussians, dataset, pipe, hyper,
                     iteration=gate.TEACHER_ITERATION):
    require(scene.temporal_alignment_enabled,
            "GeoFlow requires temporal alignment")
    require(not scene.temporal_affine_clock_enabled,
            "GeoFlow matched release is scalar-clock only")
    require(len(scene.getTestCameras()) == 0,
            "Formal cameras were constructed before Stage-A")
    require(float(scene.temporal_offset_raw.detach().item()) == 0.0,
            "GeoFlow clock must start from raw zero")
    require(float(scene.temporal_offset_frames().detach().item()) == 0.0,
            "GeoFlow physical clock must start from zero")

    views_by_side = {"left": {}, "right": {}}
    for view in scene.getTrainCameras():
        side, frame = base.side_frame(view)
        require(frame not in views_by_side[side],
                f"Duplicate trajectory frame: {side} {frame}")
        views_by_side[side][frame] = view
    ordinal_frames = {}
    ordinal_by_frame = {}
    frame_steps = {}
    for side in ("left", "right"):
        frames = sorted(views_by_side[side])
        require(len(frames) == 133, f"Unexpected trajectory length: {side}")
        steps = {b - a for a, b in zip(frames, frames[1:])}
        require(len(steps) == 1, f"Non-uniform trajectory spacing: {side}")
        frame_steps[side] = steps.pop()
        require(frame_steps[side] > 0, f"Invalid trajectory spacing: {side}")
        ordinal_frames[side] = frames
        ordinal_by_frame[side] = {
            frame: ordinal for ordinal, frame in enumerate(frames)}
    require(frame_steps["left"] == frame_steps["right"] == 2,
            f"Unexpected Covers frame spacing: {frame_steps}")

    selected_by_side = {"left": {}, "right": {}}
    for view in scene.stage2_training_cameras:
        side, frame = base.side_frame(view)
        ordinal = ordinal_by_frame[side][frame]
        require(ordinal not in selected_by_side[side],
                f"Duplicate selected ordinal: {side} {ordinal}")
        selected_by_side[side][ordinal] = view
    selected_ordinals = {
        side: sorted(selected_by_side[side]) for side in ("left", "right")}
    for side in ("left", "right"):
        ordinals = selected_ordinals[side]
        require(len(ordinals) == 109,
                f"Unexpected blind support count: {side} {len(ordinals)}")
        require(ordinals == list(range(ordinals[0], ordinals[-1] + 1)),
                f"Non-contiguous blind support: {side}")
    require(selected_ordinals["left"] == selected_ordinals["right"],
            "Left/right blind support differs")

    side_length = len(selected_ordinals["left"])
    bound = core.data_bound([side_length, side_length])
    require(bound == 23, f"Unexpected data-derived bound: {bound}")
    first = selected_ordinals["left"][0]
    last = selected_ordinals["left"][-1]
    full_last = len(ordinal_frames["left"]) - 1
    track_margin = min(first, full_last - last)
    grid_endpoint = (track_margin // softvolume.GRID_STEP) * softvolume.GRID_STEP
    require(grid_endpoint > 0 and grid_endpoint < bound,
            f"Invalid trajectory-margin volume endpoint: {grid_endpoint}")
    grid = tuple(float(value) for value in range(
        -grid_endpoint, grid_endpoint + 1, softvolume.GRID_STEP))
    require(grid == tuple(float(value) for value in range(-12, 13, 4)),
            f"Unexpected data-derived cost-volume grid: {grid}")

    dynamic_root_value = os.environ.get(
        "ED3DGS_GEOFLOW_DYNAMIC_SELECTION", "")
    require(dynamic_root_value,
            "ED3DGS_GEOFLOW_DYNAMIC_SELECTION is required")
    dynamic_root = Path(dynamic_root_value).expanduser().resolve()
    dynamic_report_path = dynamic_root / "dynamic_selection.json"
    dynamic_ids_path = dynamic_root / "dynamic_gaussian_ids.pt"
    require(dynamic_report_path.is_file() and dynamic_ids_path.is_file(),
            "Missing RGB-only dynamic selection")
    dynamic_report_sha256 = sha256(dynamic_report_path)
    dynamic_ids_sha256 = sha256(dynamic_ids_path)
    dynamic_report = json.loads(dynamic_report_path.read_text())
    require(dynamic_report.get("schema") == "geoflowsync_dynamic_selection_v1"
            and dynamic_report.get("status") == "PASS"
            and dynamic_report.get("thermal_opened") is False,
            "Dynamic selection is not RGB-only PASS")
    require(dynamic_report.get("formal_camera_count") == 0,
            "Dynamic selection constructed formal cameras")
    require(dynamic_report.get("dynamic_ids_sha256") == dynamic_ids_sha256,
            "Dynamic Gaussian ID hash disagrees with its report")
    teacher_root = Path(dataset.stage2_teacher_model_path).resolve()
    teacher_iteration = int(dataset.stage2_teacher_iteration)
    teacher_dir = teacher_root / "point_cloud" / f"iteration_{teacher_iteration}"
    teacher_hashes = dynamic_report.get("teacher_hashes") or {}
    require(teacher_iteration == dynamic_report.get("teacher_iteration")
            and teacher_hashes,
            "Dynamic selection and Stage2 Teacher metadata differ")
    teacher_hashes_on_disk = {
        name: sha256(teacher_dir / name) for name in teacher_hashes
    }
    require(teacher_hashes_on_disk == teacher_hashes,
            "Dynamic selection was produced from a different RGB Teacher")
    selected = torch.load(dynamic_ids_path, map_location="cpu").to(
        device="cuda", dtype=torch.long)
    require(selected.numel() == dynamic_report["selected_count"],
            "Dynamic Gaussian count mismatch")

    observations = _thermal_observations(
        selected_by_side, selected_ordinals)
    frozen_tensors = base.full_forward_state_tensors(
        gaussians, scene.getTrainCameras())
    frozen_before, frozen_count = base.stable_tensor_hash(frozen_tensors)
    gate.configure_pose_tracks(views_by_side, hyper.total_num_frames)

    side_energies = {}
    volumes = {}
    pair_counts = {}
    for side in ("left", "right"):
        items = _full_support_items(side, first, last)
        pair_counts[side] = len(items)
        energies = []
        for delta in grid:
            energy = softvolume.evaluate_energy(
                items, delta, observations, ordinal_frames, views_by_side,
                gaussians, selected, hyper, pipe, bound)
            energies.append(energy)
            print("GEOFLOW_MATCHED_VOLUME_CELL " + json.dumps({
                "side": side,
                "delta_side_frames": delta,
                "energy": energy,
                "pairs": len(items),
            }, sort_keys=True), flush=True)
        side_energies[side] = energies
        volumes[side] = softvolume.soft_volume(grid, energies)
    joint_energies = [0.5 * (left + right) for left, right in zip(
        side_energies["left"], side_energies["right"])]
    volumes["joint"] = softvolume.soft_volume(grid, joint_energies)

    side_delta = float(volumes["joint"]["delta_final_side_frames"])
    scene_frame_step = float(frame_steps["left"])
    scene_delta = side_delta * scene_frame_step
    require(math.isfinite(scene_delta)
            and abs(scene_delta) < float(scene.temporal_offset_max_frames),
            f"Invalid GeoFlow Scene clock: {scene_delta}")
    raw_id = id(scene.temporal_offset_raw)
    optimizer_id = id(scene.optimizer_temporal_offset)
    with torch.no_grad():
        normalized = torch.as_tensor(
            scene_delta / float(scene.temporal_offset_max_frames),
            device=scene.temporal_offset_raw.device,
            dtype=scene.temporal_offset_raw.dtype)
        scene.temporal_offset_raw.copy_(torch.atanh(normalized))
    scene.temporal_offset_raw.requires_grad_(False)

    frozen_after, frozen_after_count = base.stable_tensor_hash(frozen_tensors)
    require(frozen_after_count == frozen_count
            and frozen_after == frozen_before,
            "GeoFlow Stage-A changed frozen Teacher/Scene/camera tensors")
    require(id(scene.temporal_offset_raw) == raw_id
            and id(scene.optimizer_temporal_offset) == optimizer_id,
            "GeoFlow Stage-A replaced the Scene clock state")
    require(abs(float(scene.temporal_offset_frames().detach().item())
                - scene_delta) <= 1.0e-5,
            "GeoFlow Scene clock assignment mismatch")

    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "initial_raw": 0.0,
        "initial_offset_frames": 0.0,
        "final_raw": float(scene.temporal_offset_raw.detach().item()),
        "learned_offset_frames": scene_delta,
        "learned_offset_side_frames": side_delta,
        "side_estimates_side_frames": {
            side: float(volumes[side]["delta_final_side_frames"])
            for side in ("left", "right")},
        "scene_frame_step_per_side_frame": scene_frame_step,
        "data_bound_side_frames": bound,
        "grid_side_frames": list(grid),
        "grid_endpoint_derivation":
            "4*floor(min(first_observation_margin,last_observation_margin)/4)",
        "trajectory_margin_side_frames": track_margin,
        "temperatures": list(softvolume.TEMPERATURES),
        "normalization": "median/MAD",
        "strides_side_frames": list(core.STRIDES),
        "selected_camera_count": 2 * side_length,
        "selected_cameras_per_side": side_length,
        "selected_ordinal_support": [first, last],
        "pairs_per_side": pair_counts,
        "energy": {
            "left": side_energies["left"],
            "right": side_energies["right"],
            "joint": joint_energies,
        },
        "volumes": volumes,
        "raw_object_id": raw_id,
        "optimizer_object_id": optimizer_id,
        "optimizer_steps": 0,
        "scene_steps": 0,
        "pose_steps": 0,
        "raw_requires_grad_after_stage1": False,
        "clock_frozen_in_reconstruction": True,
        "optimizer_state_continues_into_stage2": False,
        "external_bootstrap_or_report_loaded": False,
        "shift_truth_input": False,
        "hard_argmin_selection": False,
        "topk_selection": False,
        "fixed_dense_cost_volume": True,
        "candidate_enumeration_in_optimizer": False,
        "formal_camera_count": 0,
        "test_time_optimization": False,
        "dynamic_selection_rgb_only": True,
        "dynamic_selection_root": str(dynamic_root),
        "dynamic_ids_sha256": dynamic_ids_sha256,
        "dynamic_report_sha256": dynamic_report_sha256,
        "dynamic_teacher_hashes": teacher_hashes,
        "frozen_state_hash_before": frozen_before,
        "frozen_state_hash_after": frozen_after,
    }
    report_path = Path(dataset.model_path) / "geoflow_stage1_report.json"
    require(not report_path.exists(),
            f"Refusing existing GeoFlow Stage-A report: {report_path}")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("GEOFLOW_MATCHED_STAGE1_COMPLETE " + json.dumps({
        "left_side_frames": report["side_estimates_side_frames"]["left"],
        "right_side_frames": report["side_estimates_side_frames"]["right"],
        "joint_side_frames": side_delta,
        "scene_frames": scene_delta,
        "pairs_per_side": pair_counts,
    }, sort_keys=True), flush=True)
    return report
