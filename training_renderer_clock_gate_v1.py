#!/usr/bin/env python3
"""Fail-closed audit of the clock actually consumed by Stage-B renderers."""

import json
import math
from pathlib import Path

import torch


SCHEMA = "covers_geoflowsync_training_renderer_clock_gate_v1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(scene, gaussians, dataset, pipe, hyper, learned_clock_report,
        render_fn):
    output = Path(dataset.model_path) / "training_renderer_clock_gate_v1.json"
    require(not output.exists(), f"Refusing existing renderer clock Gate: {output}")
    require(len(scene.getTestCameras()) == 0,
            "Training renderer clock Gate forbids formal cameras")

    expected = float(learned_clock_report["learned_offset_frames"])
    scene_offset = float(scene.temporal_offset_frames().detach().item())
    require(math.isfinite(expected) and abs(scene_offset - expected) <= 1.0e-5,
            "Scene clock does not match Stage-A report")

    all_cameras = list(scene.getTrainCameras())
    reconstruction = list(scene.stage2_reconstruction_cameras)
    calibration_ids = {id(camera) for camera in scene.stage2_training_cameras}
    require(len(all_cameras) == 266, "Unexpected Covers trajectory size")
    require(len(reconstruction) == 256, "Unexpected reconstruction support size")

    leaked = [camera.image_name for camera in all_cameras if hasattr(
        camera, "nctc_temporal_offset_raw_override")]
    require(not leaked,
            "Stage-A leaked a per-camera raw override: " + ", ".join(leaked[:4]))

    effective_rows = []
    for camera in all_cameras:
        offset = float(camera.effective_temporal_offset_frames().detach().item())
        require(math.isfinite(offset) and abs(offset - expected) <= 5.0e-4,
                f"Effective clock mismatch for {camera.image_name}: {offset}")
        side, frame = scene._camera_state_side_frame(camera)
        effective_rows.append({
            "image_name": camera.image_name,
            "side": side,
            "frame": int(frame),
            "stage_a_touched": id(camera) in calibration_ids,
            "effective_offset_frames": offset,
        })

    categories = {}
    query_deltas = []
    for camera in reconstruction:
        side, _ = scene._camera_state_side_frame(camera)
        category = f"{side}_{'touched' if id(camera) in calibration_ids else 'untouched'}"
        categories.setdefault(category, []).append(camera)
        query_frame = float(
            (camera.get_temporal_time().detach() * camera.temporal_duration).item())
        rgb_frame = float(camera.time) * float(camera.temporal_duration)
        delta = query_frame - rgb_frame
        require(math.isfinite(delta) and abs(delta - expected) <= 5.0e-4,
                f"Camera query clock mismatch for {camera.image_name}: {delta}")
        query_deltas.append(delta)

    expected_category_counts = {
        "left_touched": 109,
        "right_touched": 109,
        "left_untouched": 19,
        "right_untouched": 19,
    }
    actual_category_counts = {
        name: len(cameras) for name, cameras in categories.items()}
    require(actual_category_counts == expected_category_counts,
            f"Unexpected touched/untouched support: {actual_category_counts}")

    background_value = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(background_value, dtype=torch.float32, device="cuda")
    background_thermal = background.clone()
    routing = torch.zeros(
        (gaussians.get_xyz.shape[0], 3), device=gaussians.get_xyz.device,
        dtype=gaussians.get_xyz.dtype)
    routing[:, 0] = 1.0

    renderer_rows = []
    for category in sorted(expected_category_counts):
        camera = sorted(categories[category], key=lambda item: (
            float(item.frame_no), item.image_name))[len(categories[category]) // 2]
        with torch.no_grad():
            package = render_fn(
                camera, gaussians, pipe, background, background_thermal,
                cam_no=camera.cam_no, iter=0,
                num_down_emb_c=hyper.min_embeddings,
                num_down_emb_f=hyper.min_embeddings,
                modality_routing=routing, modality_tau=1.0,
                modality_stage="A", thermal_only=False,
                rgb_only_teacher=False)
        require(package.get("renderer_temporal_branch_applied") is True,
                f"Renderer bypassed temporal branch for {camera.image_name}")
        rgb_time = float(package["renderer_rgb_time"].detach().item())
        thermal_time = float(package["renderer_thermal_time"].detach().item())
        delta = (thermal_time - rgb_time) * float(camera.temporal_duration)
        require(math.isfinite(delta) and abs(delta - expected) <= 5.0e-4,
                f"Renderer consumed wrong clock for {camera.image_name}: {delta}")
        renderer_rows.append({
            "category": category,
            "image_name": camera.image_name,
            "renderer_rgb_time": rgb_time,
            "renderer_thermal_time": thermal_time,
            "renderer_delta_frames": delta,
        })
        del package
    del routing, background, background_thermal
    torch.cuda.empty_cache()

    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "scene": "Covers",
        "formal_camera_count": 0,
        "learned_offset_frames": expected,
        "scene_offset_frames": scene_offset,
        "all_train_camera_count": len(all_cameras),
        "reconstruction_camera_count": len(reconstruction),
        "raw_override_leak_count": len(leaked),
        "effective_offset_min_frames": min(
            row["effective_offset_frames"] for row in effective_rows),
        "effective_offset_max_frames": max(
            row["effective_offset_frames"] for row in effective_rows),
        "query_delta_min_frames": min(query_deltas),
        "query_delta_max_frames": max(query_deltas),
        "category_counts": actual_category_counts,
        "renderer_forward_rows": renderer_rows,
        "test_time_optimization": False,
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("TRAINING_RENDERER_CLOCK_GATE_PASS " + json.dumps(
        report, sort_keys=True), flush=True)
    return report
