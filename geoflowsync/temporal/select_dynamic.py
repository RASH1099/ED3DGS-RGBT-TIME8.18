#!/usr/bin/env python3
"""Select frozen dynamic Teacher Gaussians before any Thermal image is read."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import diff_gaussian_rasterization
import mmengine
import torch

import geoflowsync.temporal.geometry as core
import geoflowsync.temporal.runtime as base
import geoflowsync.temporal.teacher as rgb_fidelity


SCHEMA = "geoflowsync_dynamic_selection_v1"
TEACHER_ITERATION = 30000
TRAJECTORY_KNOT_COUNT = 17
TEACHER_FILES = (
    "point_cloud.ply", "deformation.pth", "thermal_camera_state.pth")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_teacher(teacher, views):
    return rgb_fidelity.freeze_rgb_state(teacher, views)


def populate_pose_tracks(views_by_side, duration):
    for by_frame in views_by_side.values():
        frames = sorted(by_frame)
        matrices = torch.stack([
            by_frame[frame].world_view_transform.detach().clone()
            for frame in frames], dim=0)
        frame_tensor = torch.tensor(
            frames, device=matrices.device, dtype=matrices.dtype)
        for view in by_frame.values():
            view.temporal_duration = float(duration)
            view.temporal_pose_frames = frame_tensor
            view.temporal_pose_track = matrices
            view.temporal_strict_common_support = True


def deform_means(teacher, hyper, normalized_time):
    means = teacher.get_xyz
    time_tensor = torch.full(
        (means.shape[0], 1), float(normalized_time), device=means.device,
        dtype=means.dtype)
    routing = torch.zeros((means.shape[0], 3), device=means.device,
                          dtype=means.dtype)
    routing[:, 0] = 1.0
    output = teacher._deformation(
        means, teacher._scaling, teacher._rotation, teacher._opacity,
        teacher._thermal_opacity, time_tensor, None, teacher, None, None,
        teacher.get_features, teacher.get_thermal_features,
        iter=TEACHER_ITERATION, num_down_emb_c=hyper.min_embeddings,
        num_down_emb_f=hyper.min_embeddings, modality_routing=routing,
        thermal_only=False, rgb_only_teacher=True)
    result = output[0]
    core.require(bool(torch.isfinite(result).all()),
                 "Non-finite frozen Teacher trajectory")
    return result


def main():
    core.require(sys.flags.optimize == 0, "Optimized Python is forbidden")
    parser = argparse.ArgumentParser()
    model_group = base.ModelParams(parser, sentinel=True)
    opt_group = base.OptimizationParams(parser)
    pipe_group = base.PipelineParams(parser)
    hyper_group = base.ModelHiddenParams(parser)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6666)
    args = base.get_combined_args(parser)
    core.require(not args.output.exists(), f"Refusing existing output: {args.output}")
    core.require(not args.report.exists(), f"Refusing existing report: {args.report}")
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
    teacher = base.GaussianModel(dataset.sh_degree, hyper)
    scene = base.Scene(
        dataset, teacher, load_iteration=TEACHER_ITERATION, shuffle=False,
        duration=hyper.total_num_frames, loader=dataset.loader, opt=opt,
        load_test_cameras=False)
    core.require(scene.loaded_iter == TEACHER_ITERATION,
                 "Teacher iteration mismatch")
    core.require(len(scene.getTestCameras()) == 0,
                 "Formal cameras were constructed")
    core.require(getattr(teacher, "optimizer", None) is None,
                 "Teacher optimizer exists")
    core.require(all(value is None for name, value in vars(scene).items()
                     if name.startswith("optimizer")),
                 "Scene optimizer exists")

    teacher_dir = Path(args.model_path) / "point_cloud" / "iteration_30000"
    for marker in ("RUN_COMPLETE", "RGB_TEACHER_COMPLETE"):
        core.require((Path(args.model_path) / marker).is_file(),
                     f"Missing RGB Teacher marker: {marker}")
    teacher_hashes = {name: sha256(teacher_dir / name)
                      for name in TEACHER_FILES}
    rasterizer_path = Path(diff_gaussian_rasterization._C.__file__).resolve()
    rasterizer_hash = sha256(rasterizer_path)
    camera_state = torch.load(
        teacher_dir / "thermal_camera_state.pth", map_location="cpu")
    core.require(camera_state.get("num_cameras") == 0
                 and camera_state.get("cameras") == [],
                 "RGB Teacher contains fitted Thermal cameras")

    views = scene.getTrainCameras()
    core.require(len(views) == 266, "Unexpected train camera count")
    views_by_side = {"left": {}, "right": {}}
    for view in views:
        side, frame = base.side_frame(view)
        core.require(view.thermal_image is None and not view.has_thermal,
                     "Thermal observation was opened before dynamic selection")
        views_by_side[side][frame] = view
    for side, by_frame in views_by_side.items():
        frames = sorted(by_frame)
        core.require(len(frames) == 133, f"Unexpected {side} count")
        core.require(all(b - a == 2 for a, b in zip(frames, frames[1:])),
                     f"Non-uniform per-side frame spacing: {side}")

    populate_pose_tracks(views_by_side, hyper.total_num_frames)
    frozen = freeze_teacher(teacher, views)
    state_before, state_count = base.stable_tensor_hash(frozen)
    duration = int(hyper.total_num_frames)
    core.require(duration == 266, f"Unexpected duration: {duration}")
    knot_frames = [round(index * (duration - 1) / (TRAJECTORY_KNOT_COUNT - 1))
                   for index in range(TRAJECTORY_KNOT_COUNT)]
    core.require(len(set(knot_frames)) == TRAJECTORY_KNOT_COUNT,
                 "Duplicate trajectory knots")
    energy = torch.zeros(teacher.get_xyz.shape[0], device="cuda",
                         dtype=torch.float64)
    with torch.no_grad():
        previous = deform_means(teacher, hyper, knot_frames[0] / duration)
        for frame in knot_frames[1:]:
            current = deform_means(teacher, hyper, frame / duration)
            energy += (current - previous).square().sum(dim=1).to(torch.float64)
            previous = current
    core.require(bool(torch.isfinite(energy).all()), "Non-finite trajectory energy")
    selected_count = math.ceil(core.DYNAMIC_FRACTION * energy.numel())
    order = torch.argsort(energy, descending=True, stable=True)
    selected = order[:selected_count].sort().values.detach().cpu().to(torch.int64)
    core.require(selected.numel() == selected_count, "Dynamic selection count mismatch")
    core.require(int(torch.unique(selected).numel()) == selected_count,
                 "Duplicate dynamic Gaussian IDs")
    state_after, state_after_count = base.stable_tensor_hash(frozen)
    core.require(state_after_count == state_count and state_after == state_before,
                 "Teacher state changed during dynamic selection")
    teacher_hashes_after = {name: sha256(teacher_dir / name)
                            for name in TEACHER_FILES}
    core.require(teacher_hashes_after == teacher_hashes,
                 "RGB Teacher files changed during dynamic selection")

    args.output.mkdir(parents=True, exist_ok=False)
    ids_path = args.output / "dynamic_gaussian_ids.pt"
    torch.save(selected, ids_path)
    bound = core.data_bound([len(views_by_side["left"]),
                             len(views_by_side["right"])])
    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "thermal_opened": False,
        "formal_camera_count": 0,
        "teacher_iteration": TEACHER_ITERATION,
        "teacher_hashes": teacher_hashes,
        "teacher_state_hash_before": state_before,
        "teacher_state_hash_after": state_after,
        "teacher_state_tensor_count": state_count,
        "rasterizer_path": str(rasterizer_path),
        "rasterizer_sha256": rasterizer_hash,
        "trajectory_knot_frames": knot_frames,
        "trajectory_knot_count": TRAJECTORY_KNOT_COUNT,
        "trajectory_energy_rule": "sum consecutive squared 3D displacement",
        "dynamic_fraction": core.DYNAMIC_FRACTION,
        "gaussian_count": int(energy.numel()),
        "selected_count": selected_count,
        "selected_energy_min": float(energy[selected.to("cuda")].min().item()),
        "all_energy_max": float(energy.max().item()),
        "all_energy_median": float(energy.median().item()),
        "dynamic_ids_sha256": sha256(ids_path),
        "side_lengths": {side: len(values) for side, values in views_by_side.items()},
        "scene_frame_step_per_side_frame": 2,
        "data_bound_side_frames": bound,
        "common_center_ordinals": core.common_center_ordinals(133, bound),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("GEOFLOWSYNC_DYNAMIC_SELECTION_PASS " + json.dumps({
        "selected": selected_count, "bound": bound,
        "ids_sha256": report["dynamic_ids_sha256"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
