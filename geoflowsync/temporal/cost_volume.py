#!/usr/bin/env python3
"""Blind differentiable temporal cost-volume Gate for GeoFlowSync-GS."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import diff_gaussian_rasterization
import mmengine
import torch

import geoflowsync.temporal.geometry as core
import geoflowsync.temporal.flow as gate
import geoflowsync.temporal.runtime as base
import geoflowsync.temporal.teacher as rgb_fidelity


SCHEMA = "geoflowsync_fullsupport_softvolume_gate_v1"
GRID_STEP = 4
TEMPERATURES = (2.0, 1.0, 0.5, 0.25)
PAIRS_PER_SIDE = 213
OBSERVATION_FIRST = 29
OBSERVATION_LAST = 103
MAD_MINIMUM = 1.0e-6


def full_support_items(side):
    last_center = OBSERVATION_LAST - max(core.STRIDES)
    items = [(side, center, stride)
             for center in range(OBSERVATION_FIRST, last_center + 1)
             for stride in core.STRIDES]
    core.require(len(items) == PAIRS_PER_SIDE,
                 "Full-support pair count changed")
    core.require(all(center + stride <= OBSERVATION_LAST
                     for _, center, stride in items),
                 "Cost-volume pair left observation support")
    return items


def physical_grid(bound):
    usable = int(bound) - max(core.STRIDES)
    endpoint = (usable // GRID_STEP) * GRID_STEP
    core.require(endpoint > 0 and endpoint < int(bound),
                 "Invalid data-derived volume endpoint")
    return tuple(float(value)
                 for value in range(-endpoint, endpoint + 1, GRID_STEP))


def raw_from_physical(delta, bound):
    core.require(abs(float(delta)) < float(bound),
                 "Cost-volume cell outside bound")
    value = torch.tensor(float(delta) / float(bound), device="cuda")
    return float(bound) * torch.atanh(value)


def evaluate_energy(items, delta, observations, ordinal_frames,
                    views_by_side, teacher, selected, hyper, pipe, bound):
    raw = raw_from_physical(delta, bound)
    total = 0.0
    for item in items:
        with torch.no_grad():
            loss, _, _, _ = gate.pair_loss(
                *item, raw, observations, ordinal_frames, views_by_side,
                teacher, selected, hyper, pipe, bound)
        core.require(bool(torch.isfinite(loss)), "Non-finite volume energy")
        total += float(loss.item())
    return total / float(len(items))


def soft_volume(grid, energies, device="cuda"):
    core.require(len(grid) == len(energies) and len(grid) >= 3,
                 "Invalid cost volume")
    cells = torch.tensor(energies, device=device, dtype=torch.float64,
                         requires_grad=True)
    coordinates = torch.tensor(grid, device=device, dtype=torch.float64)
    median = cells.detach().median()
    mad = (cells.detach() - median).abs().median()
    core.require(bool(torch.isfinite(cells).all())
                 and bool(torch.isfinite(mad))
                 and float(mad.item()) > MAD_MINIMUM,
                 "Degenerate cost-volume scale")
    stages = []
    previous_entropy = None
    final_delta = None
    final_probability = None
    for temperature in TEMPERATURES:
        logits = -(cells - median) / (mad * float(temperature))
        probability = torch.softmax(logits, dim=0)
        estimate = torch.sum(probability * coordinates)
        entropy = -torch.sum(probability * torch.log(probability.clamp_min(
            1.0e-300))) / math.log(len(grid))
        core.require(bool(torch.isfinite(probability).all())
                     and bool(torch.isfinite(estimate))
                     and abs(float(probability.sum().item()) - 1.0) <= 1.0e-10,
                     "Invalid cost-volume probability")
        if previous_entropy is not None:
            core.require(float(entropy.item())
                         <= previous_entropy + 1.0e-12,
                         "Cost-volume entropy did not anneal")
        previous_entropy = float(entropy.item())
        stages.append({
            "temperature": float(temperature),
            "delta_expectation_side_frames": float(estimate.item()),
            "normalized_entropy": previous_entropy,
            "peak_probability": float(probability.max().item()),
            "probability": [float(value) for value in probability.detach().cpu()],
        })
        final_delta = estimate
        final_probability = probability
    (energy_gradient,) = torch.autograd.grad(
        final_delta, (cells,), retain_graph=False, create_graph=False)
    core.require(bool(torch.isfinite(energy_gradient).all())
                 and int((energy_gradient.abs() > 1.0e-12).sum().item()) >= 2,
                 "Cost-volume expectation is not differentiable")
    return {
        "median_energy": float(median.item()),
        "mad_energy": float(mad.item()),
        "uniform_initial_probability": 1.0 / len(grid),
        "uniform_initial_normalized_entropy": 1.0,
        "stages": stages,
        "delta_final_side_frames": float(final_delta.detach().item()),
        "final_probability": [
            float(value) for value in final_probability.detach().cpu()],
        "energy_gradient": [
            float(value) for value in energy_gradient.detach().cpu()],
        "differentiable_cells": int(
            (energy_gradient.abs() > 1.0e-12).sum().item()),
    }


def camera_manifest(views_by_side):
    rows = []
    for side in ("left", "right"):
        for frame, view in sorted(views_by_side[side].items()):
            rows.append({
                "side": side, "frame": frame,
                "frame_no": float(view.frame_no),
                "rgb_fov": [float(view.FoVx), float(view.FoVy)],
                "thermal_fov": [float(view.TFoVx), float(view.TFoVy)],
                "has_thermal": bool(view.has_thermal),
                "temporal_enabled": bool(view.temporal_alignment_enabled),
            })
    encoded = json.dumps(rows, sort_keys=True,
                         separators=(",", ":")).encode()
    return rows, hashlib.sha256(encoded).hexdigest()


def main():
    started = time.time()
    core.require(sys.flags.optimize == 0, "Optimized Python is forbidden")
    parser = argparse.ArgumentParser()
    model_group = base.ModelParams(parser, sentinel=True)
    opt_group = base.OptimizationParams(parser)
    pipe_group = base.PipelineParams(parser)
    hyper_group = base.ModelHiddenParams(parser)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--dynamic_selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6666)
    args = base.get_combined_args(parser)
    core.require(not args.output.exists(), "Refusing existing output")
    core.require(not args.report.exists(), "Refusing existing report")

    manifest_path = args.package / "public_manifest.json"
    observations_path = args.package / "observations.pt"
    dynamic_report_path = args.dynamic_selection / "dynamic_selection.json"
    dynamic_ids_path = args.dynamic_selection / "dynamic_gaussian_ids.pt"
    for path in (manifest_path, observations_path, dynamic_report_path,
                 dynamic_ids_path):
        core.require(path.is_file(), f"Missing cost-volume input: {path}")
    public_manifest = json.loads(manifest_path.read_text())
    dynamic_report = json.loads(dynamic_report_path.read_text())
    core.require(public_manifest["observations_sha256"]
                 == gate.sha256(observations_path), "Observation hash mismatch")
    core.require(public_manifest["dynamic_ids_sha256"]
                 == gate.sha256(dynamic_ids_path), "Dynamic ID hash mismatch")
    core.require(dynamic_report["status"] == "PASS"
                 and dynamic_report["thermal_opened"] is False,
                 "Dynamic selection contract failed")

    args = base.merge_hparams(args, mmengine.Config.fromfile(args.configs))
    args.rgb_only_teacher = True
    args.no_thermal_pose_opt = True
    args.temporal_alignment_enabled = False
    args.change_thermal_geo = False
    args.shuffle = False
    base.safe_state(False, seed=args.seed)
    dataset = model_group.extract(args)
    hyper = hyper_group.extract(args)
    opt = opt_group.extract(args)
    pipe = pipe_group.extract(args)
    teacher = base.GaussianModel(dataset.sh_degree, hyper)
    scene = base.Scene(
        dataset, teacher, load_iteration=gate.TEACHER_ITERATION, shuffle=False,
        duration=hyper.total_num_frames, loader=dataset.loader, opt=opt,
        load_test_cameras=False)
    core.require(scene.loaded_iter == gate.TEACHER_ITERATION,
                 "Teacher iteration mismatch")
    core.require(len(scene.getTestCameras()) == 0, "Formal cameras constructed")
    core.require(getattr(teacher, "optimizer", None) is None,
                 "Teacher optimizer exists")

    teacher_dir = Path(args.model_path) / "point_cloud" / "iteration_30000"
    teacher_hashes = {name: gate.sha256(teacher_dir / name)
                      for name in gate.EXPECTED_TEACHER}
    core.require(teacher_hashes == gate.EXPECTED_TEACHER,
                 "Teacher hash mismatch")
    rasterizer_path = Path(diff_gaussian_rasterization._C.__file__).resolve()
    core.require(gate.sha256(rasterizer_path)
                 == base.EXPECTED_RASTERIZER_SHA256,
                 "Rasterizer hash mismatch")

    views = scene.getTrainCameras()
    core.require(len(views) == 266, "Unexpected RGB camera count")
    views_by_side = {"left": {}, "right": {}}
    for view in views:
        side, frame = base.side_frame(view)
        core.require(view.thermal_image is None and not view.has_thermal,
                     "Runner opened native Thermal")
        views_by_side[side][frame] = view
    ordinal_frames = {}
    for side, by_frame in views_by_side.items():
        frames = sorted(by_frame)
        core.require(len(frames) == 133
                     and all(b - a == 2 for a, b in zip(frames, frames[1:])),
                     f"Invalid ordinal frame map: {side}")
        ordinal_frames[side] = frames
    gate.configure_pose_tracks(views_by_side, hyper.total_num_frames)
    frozen_tensors = rgb_fidelity.freeze_rgb_state(teacher, views)
    frozen_before, frozen_count = base.stable_tensor_hash(frozen_tensors)
    camera_rows_before, camera_hash_before = camera_manifest(views_by_side)

    observations = torch.load(observations_path, map_location="cpu")
    core.require(all(sorted(observations[side])
                     == list(range(OBSERVATION_FIRST, OBSERVATION_LAST + 1))
                     for side in ("left", "right")),
                 "Observation support changed")
    bound = int(public_manifest["data_bound_side_frames"])
    core.require(bound == core.data_bound([133, 133]) == 29,
                 "Data-derived bound changed")
    selected = torch.load(dynamic_ids_path, map_location="cpu").to(
        device="cuda", dtype=torch.long)
    core.require(selected.numel() == dynamic_report["selected_count"],
                 "Dynamic ID count mismatch")

    grid = physical_grid(bound)
    side_energies = {}
    volumes = {}
    for side in ("left", "right"):
        items = full_support_items(side)
        energies = []
        for delta in grid:
            energy = evaluate_energy(
                items, delta, observations, ordinal_frames, views_by_side,
                teacher, selected, hyper, pipe, bound)
            energies.append(energy)
            print("FULLSUPPORT_SOFTVOLUME_CELL " + json.dumps({
                "package": public_manifest["package_id"], "side": side,
                "delta": delta, "energy": energy,
                "pairs": len(items)}, sort_keys=True), flush=True)
        side_energies[side] = energies
        volumes[side] = soft_volume(grid, energies)
    joint_energies = [0.5 * (left + right) for left, right in zip(
        side_energies["left"], side_energies["right"])]
    volumes["joint"] = soft_volume(grid, joint_energies)

    frozen_after, frozen_after_count = base.stable_tensor_hash(frozen_tensors)
    camera_rows_after, camera_hash_after = camera_manifest(views_by_side)
    core.require(frozen_after_count == frozen_count
                 and frozen_after == frozen_before,
                 "Frozen Teacher/Scene/camera tensors changed")
    core.require(camera_hash_after == camera_hash_before
                 and camera_rows_after == camera_rows_before,
                 "Camera scalar state changed")
    core.require(all(value.grad is None for _, value in frozen_tensors),
                 "Frozen state retained a gradient")

    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "package_id": public_manifest["package_id"],
        "formal_camera_count": 0,
        "native_thermal_opened": False,
        "optimizer_steps": 0,
        "scene_steps": 0,
        "pose_steps": 0,
        "seed": args.seed,
        "grid_step_side_frames": GRID_STEP,
        "grid_side_frames": list(grid),
        "grid_endpoint_derivation": "4*floor((B-max_stride)/4)",
        "temperatures": list(TEMPERATURES),
        "normalization": "median/MAD",
        "strides_side_frames": list(core.STRIDES),
        "pairs_per_side": PAIRS_PER_SIDE,
        "observation_support": [OBSERVATION_FIRST, OBSERVATION_LAST],
        "data_bound_side_frames": bound,
        "energy": {"left": side_energies["left"],
                   "right": side_energies["right"],
                   "joint": joint_energies},
        "volumes": volumes,
        "teacher_hashes": teacher_hashes,
        "rasterizer_sha256": gate.sha256(rasterizer_path),
        "observations_sha256": gate.sha256(observations_path),
        "dynamic_ids_sha256": gate.sha256(dynamic_ids_path),
        "frozen_state_hash_before": frozen_before,
        "frozen_state_hash_after": frozen_after,
        "camera_manifest_hash_before": camera_hash_before,
        "camera_manifest_hash_after": camera_hash_after,
        "elapsed_seconds": time.time() - started,
        "absent_paths": {
            "truth_input": True,
            "external_bootstrap": True,
            "hard_argmin_selection": True,
            "topk_selection": True,
            "formal_cameras": True,
            "test_time_optimization": True,
            "scene_updates": True,
            "pose_updates": True,
            "thermal_reconstruction_loss": True,
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output / "RUN_COMPLETE").write_text("PASS\n")
    print("GEOFLOWSYNC_SOFTVOLUME_COMPLETE " + json.dumps({
        "package": report["package_id"],
        "left": volumes["left"]["delta_final_side_frames"],
        "right": volumes["right"]["delta_final_side_frames"],
        "joint": volumes["joint"]["delta_final_side_frames"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
