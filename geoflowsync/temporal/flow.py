#!/usr/bin/env python3
"""Blind zero-Scene scale-space GeoFlowSync-GS clock Gate."""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import diff_gaussian_rasterization
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
import mmengine
import torch

import geoflowsync.temporal.geometry as core
import geoflowsync.temporal.runtime as base
import geoflowsync.temporal.teacher as rgb_fidelity
from utils.graphics_utils import getProjectionMatrix


SCHEMA = "geoflowsync_scale_space_clock_gate_v2"
TEACHER_ITERATION = 30000
OPTIMIZER_STEPS = 256
OPTIMIZER_BATCH_SIZE = 16
CLOCK_LR = 0.10
TEMPORAL_SIGMAS = (8.0, 4.0, 2.0, 0.0)
STEPS_PER_SCALE = 64
GAUSSIAN_KERNEL_POSITIONS = (-2.0, -1.0, 0.0, 1.0, 2.0)
GAUSSIAN_KERNEL_WEIGHTS = (1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0,
                           4.0 / 16.0, 1.0 / 16.0)
FD_EPSILONS = (0.0625, 0.03125, 0.015625)
EXPECTED_TEACHER = {
    "point_cloud.ply": "cbc0fe6ff116325a6d4e80507d81e35d52e9b1553b5d26be716c62ae5e6077e2",
    "deformation.pth": "20346dd8e4b734142e5af0d37d481377e3ae83e25c16195e0c53400b2158fc7f",
    "thermal_camera_state.pth": "8c0fbf4efdecee170035806b16e58e7ea3981020d26705ccd517f684dfe4fe53",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_pose_tracks(views_by_side, duration):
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
            view.nctc_coarse_offset = 0.0


def camera_manifest(views_by_side):
    rows = []
    for side in ("left", "right"):
        for frame, view in sorted(views_by_side[side].items()):
            rows.append({
                "side": side,
                "frame": frame,
                "frame_no": float(view.frame_no),
                "rgb_fov": [float(view.FoVx), float(view.FoVy)],
                "thermal_fov": [float(view.TFoVx), float(view.TFoVy)],
                "has_thermal": bool(view.has_thermal),
                "temporal_enabled": bool(view.temporal_alignment_enabled),
                "observation_correction": bool(
                    view.temporal_observation_correction_enabled),
                "strict_support": bool(view.temporal_strict_common_support),
                "duration": float(view.temporal_duration),
            })
    encoded = json.dumps(rows, sort_keys=True,
                         separators=(",", ":")).encode()
    return rows, hashlib.sha256(encoded).hexdigest()


@contextmanager
def clocked_camera(view, scene_frame, raw_side_frames, bound_side_frames):
    raw_override_existed = hasattr(
        view, "nctc_temporal_offset_raw_override")
    old = {
        "frame_no": view.frame_no,
        "temporal_alignment_enabled": view.temporal_alignment_enabled,
        "temporal_observation_correction_enabled": (
            view.temporal_observation_correction_enabled),
        "temporal_offset_max_frames": view.temporal_offset_max_frames,
        "temporal_strict_common_support": view.temporal_strict_common_support,
        "raw": getattr(view, "nctc_temporal_offset_raw_override", None),
    }
    view.frame_no = float(scene_frame)
    view.temporal_alignment_enabled = True
    view.temporal_observation_correction_enabled = True
    view.temporal_offset_max_frames = 2.0 * float(bound_side_frames)
    view.temporal_strict_common_support = True
    object.__setattr__(view, "nctc_temporal_offset_raw_override",
                       raw_side_frames / float(bound_side_frames))
    try:
        viewmatrix = view.get_temporal_rgb_world_view_transform()
        intrinsic = getProjectionMatrix(
            znear=view.znear, zfar=view.zfar,
            fovX=view.TFoVx, fovY=view.TFoVy).transpose(0, 1).to(
                device=viewmatrix.device, dtype=viewmatrix.dtype)
        full_projection = viewmatrix @ intrinsic
        normalized_time = view.get_temporal_time().to(
            device=viewmatrix.device, dtype=viewmatrix.dtype)
        campos = viewmatrix.inverse()[3, :3]
        yield {
            "viewmatrix": viewmatrix,
            "intrinsic": intrinsic,
            "full_projection": full_projection,
            "normalized_time": normalized_time,
            "campos": campos,
            "tanfovx": math.tan(float(view.TFoVx) * 0.5),
            "tanfovy": math.tan(float(view.TFoVy) * 0.5),
        }
    finally:
        view.frame_no = old["frame_no"]
        view.temporal_alignment_enabled = old["temporal_alignment_enabled"]
        view.temporal_observation_correction_enabled = old[
            "temporal_observation_correction_enabled"]
        view.temporal_offset_max_frames = old["temporal_offset_max_frames"]
        view.temporal_strict_common_support = old[
            "temporal_strict_common_support"]
        if raw_override_existed:
            object.__setattr__(
                view, "nctc_temporal_offset_raw_override", old["raw"])
        elif hasattr(view, "nctc_temporal_offset_raw_override"):
            delattr(view, "nctc_temporal_offset_raw_override")


def deform_selected(teacher, selected, normalized_time, hyper):
    means0 = teacher.get_xyz[selected]
    time_tensor = normalized_time.reshape(1, 1).repeat(means0.shape[0], 1)
    routing = torch.zeros((means0.shape[0], 3), device=means0.device,
                          dtype=means0.dtype)
    routing[:, 0] = 1.0
    output = teacher._deformation(
        means0, teacher._scaling[selected], teacher._rotation[selected],
        teacher._opacity[selected], teacher._thermal_opacity[selected],
        time_tensor, None, None, teacher.get_embedding[selected],
        teacher.get_thermal_embedding[selected], teacher.get_features[selected],
        teacher.get_thermal_features[selected], iter=TEACHER_ITERATION,
        num_down_emb_c=hyper.min_embeddings,
        num_down_emb_f=hyper.min_embeddings, modality_routing=routing,
        thermal_only=False, rgb_only_teacher=True)
    means = output[0]
    scales = teacher.scaling_activation(output[1])
    rotations = teacher.rotation_activation(output[2])
    opacity = teacher.opacity_activation(output[3])
    for name, value in (("means", means), ("scales", scales),
                        ("rotations", rotations), ("opacity", opacity),
                        ("time", time_tensor)):
        core.require(bool(torch.isfinite(value).all()),
                     f"Non-finite selected Teacher {name}")
    core.require(float(scales.min().detach().item()) > 0.0,
                 "Non-positive selected Teacher scale")
    core.require(float(opacity.min().detach().item()) >= 0.0
                 and float(opacity.max().detach().item()) <= 1.0,
                 "Selected Teacher opacity outside [0,1]")
    return {"means": means, "scales": scales, "rotations": rotations,
            "opacity": opacity, "time_tensor": time_tensor}


def frame_state(view, scene_frame, raw_side_frames, bound_side_frames,
                teacher, selected, hyper):
    with clocked_camera(
            view, scene_frame, raw_side_frames, bound_side_frames) as camera:
        geometry = deform_selected(
            teacher, selected, camera["normalized_time"], hyper)
        return {**camera, **geometry, "scene_frame": int(scene_frame)}


def camera_depth(means, viewmatrix):
    homogeneous = torch.cat((means, torch.ones_like(means[:, :1])), dim=1)
    return (homogeneous @ viewmatrix)[:, 2:3]


def rasterize_source_colors(source, colors, opacity, pipe):
    core.require(colors.shape == (source["means"].shape[0], 3),
                 "Raster color shape mismatch")
    core.require(opacity.shape == (source["means"].shape[0], 1),
                 "Raster opacity shape mismatch")
    raster_settings = GaussianRasterizationSettings(
        image_height=core.FEATURE_HEIGHT,
        image_width=core.FEATURE_WIDTH,
        tanfovx=source["tanfovx"], tanfovy=source["tanfovy"],
        bg=torch.zeros(3, device="cuda", dtype=source["means"].dtype),
        scale_modifier=1.0, viewmatrix=source["viewmatrix"],
        projmatrix=source["full_projection"],
        projmatrix_intrinsic=source["full_projection"].detach(),
        intrinsic=source["intrinsic"], sh_degree=0,
        campos=source["campos"], prefiltered=False, debug=pipe.debug,
        debug_iter=TEACHER_ITERATION)
    zeros = torch.zeros_like(source["means"], requires_grad=True)
    zeros_densify = torch.zeros_like(source["means"], requires_grad=True)
    rendered, radii, depth_accumulated, alpha, _ = GaussianRasterizer(
        raster_settings=raster_settings)(
            means3D=source["means"], means2D=zeros,
            means2D_densify=zeros_densify,
            shift_factors=torch.zeros(3, device="cuda"), shs=None,
            colors_precomp=colors, opacities=opacity,
            scales=source["scales"], rotations=source["rotations"],
            cov3D_precomp=None)
    if alpha.ndim == 2:
        alpha = alpha.unsqueeze(0)
    if depth_accumulated.ndim == 2:
        depth_accumulated = depth_accumulated.unsqueeze(0)
    alpha_safe = alpha.clamp_min(1.0e-6)
    return rendered / alpha_safe, alpha, depth_accumulated / alpha_safe, radii


def rasterize_direction(source, target, pipe):
    source_pixels, _, source_valid = core.exact_project(
        source["means"], source["full_projection"],
        core.FEATURE_HEIGHT, core.FEATURE_WIDTH)
    target_pixels, _, target_valid = core.exact_project(
        target["means"], target["full_projection"],
        core.FEATURE_HEIGHT, core.FEATURE_WIDTH)
    flow_per_gaussian = target_pixels - source_pixels
    target_depth_per_gaussian = camera_depth(
        target["means"], target["viewmatrix"])
    valid = source_valid & target_valid
    opacity = source["opacity"] * valid.to(source["opacity"].dtype)[:, None]
    colors = torch.cat((flow_per_gaussian, target_depth_per_gaussian), dim=1)
    dense, alpha, source_depth, radii = rasterize_source_colors(
        source, colors, opacity, pipe)
    result = {
        "flow": dense[:2],
        "predicted_target_depth": dense[2:3],
        "source_depth": source_depth,
        "alpha": alpha,
        "radii": radii,
        "source_pixels": source_pixels,
        "per_gaussian_flow": flow_per_gaussian,
        "valid_gaussians": valid,
    }
    for name in ("flow", "predicted_target_depth", "source_depth", "alpha"):
        core.require(bool(torch.isfinite(result[name]).all()),
                     f"Non-finite dense {name}")
    core.require(int((radii > 0).sum().item()) > 0,
                 "No selected dynamic Gaussian is visible")
    return result


def staged_groups(observations, side, ordinal):
    result = {
        name: value.to(device="cuda", dtype=torch.float32, non_blocking=False)
        for name, value in observations[side][ordinal].items()}
    core.require(all(torch.isfinite(value).all() for value in result.values()),
                 "Non-finite anonymous Thermal feature")
    return result


def pair_loss(side, center, stride, raw, observations, ordinal_frames,
              views_by_side, teacher, selected, hyper, pipe, bound,
              fixed_masks=None):
    source_ordinal = center
    target_ordinal = center + stride
    source_frame = ordinal_frames[side][source_ordinal]
    target_frame = ordinal_frames[side][target_ordinal]
    source_state = frame_state(
        views_by_side[side][source_frame], source_frame, raw, bound,
        teacher, selected, hyper)
    target_state = frame_state(
        views_by_side[side][target_frame], target_frame, raw, bound,
        teacher, selected, hyper)
    forward = rasterize_direction(source_state, target_state, pipe)
    backward = rasterize_direction(target_state, source_state, pipe)
    forward_mask, forward_diag = core.confidence_mask(
        forward["alpha"], backward["alpha"], forward["flow"],
        backward["flow"], forward["predicted_target_depth"],
        backward["source_depth"])
    backward_mask, backward_diag = core.confidence_mask(
        backward["alpha"], forward["alpha"], backward["flow"],
        forward["flow"], backward["predicted_target_depth"],
        forward["source_depth"])
    current_masks = (forward_mask, backward_mask)
    masks = current_masks if fixed_masks is None else fixed_masks
    source_features = staged_groups(observations, side, source_ordinal)
    target_features = staged_groups(observations, side, target_ordinal)
    source_loss, source_groups = core.transport_group_losses(
        target_features, source_features, forward["flow"], masks[0])
    target_loss, target_groups = core.transport_group_losses(
        source_features, target_features, backward["flow"], masks[1])
    total = 0.5 * (source_loss + target_loss)
    core.require(bool(torch.isfinite(total)), "Non-finite pair loss")
    return total, {
        "side": side, "center": center, "stride": stride,
        "source_scene_frame": source_frame,
        "target_scene_frame": target_frame,
        "source_time_minmax": [
            float(source_state["time_tensor"].detach().min().item()),
            float(source_state["time_tensor"].detach().max().item())],
        "target_time_minmax": [
            float(target_state["time_tensor"].detach().min().item()),
            float(target_state["time_tensor"].detach().max().item())],
        "forward": forward_diag, "backward": backward_diag,
        "source_group_losses": {
            name: float(value.detach().item()) for name, value in source_groups.items()},
        "target_group_losses": {
            name: float(value.detach().item()) for name, value in target_groups.items()},
        "visible_source_gaussians": int((forward["radii"] > 0).sum().item()),
        "visible_target_gaussians": int((backward["radii"] > 0).sum().item()),
        "flow_absmax": float(torch.maximum(
            forward["flow"].detach().abs().max(),
            backward["flow"].detach().abs().max()).item()),
    }, current_masks, (source_state, target_state, forward, backward)


def deterministic_schedule(items, steps, seed):
    core.require(items and steps > 0, "Invalid optimizer schedule")
    rng = random.Random(seed)
    result = []
    while len(result) < steps:
        epoch = list(items)
        rng.shuffle(epoch)
        result.extend(epoch)
    return result[:steps]


def scale_space_raw(raw, offset_side_frames, bound):
    """Return the raw value whose physical clock is delta(raw)+offset."""
    delta = core.physical_delta(raw, bound)
    shifted = delta + float(offset_side_frames)
    core.require(bool(torch.isfinite(shifted)), "Non-finite scale-space clock")
    core.require(bool(shifted.abs() < float(bound)),
                 "Scale-space support left the data-derived clock bound")
    return float(bound) * torch.atanh(shifted / float(bound))


def scale_space_kernel(sigma):
    if sigma == 0.0:
        return ((0.0, 1.0),)
    core.require(sigma > 0.0, "Invalid temporal scale")
    return tuple((sigma * position, weight) for position, weight in zip(
        GAUSSIAN_KERNEL_POSITIONS, GAUSSIAN_KERNEL_WEIGHTS))


def accumulated_raw_gradient(items, raw, observations, ordinal_frames,
                             views_by_side, teacher, selected, hyper, pipe,
                             bound, temporal_sigma=0.0):
    core.require(items, "Empty gradient-accumulation batch")
    loss_sum = torch.zeros((), device="cuda")
    gradient_sum = torch.zeros((), device="cuda")
    last_diagnostics = None
    kernel = scale_space_kernel(temporal_sigma)
    for item in items:
        for offset, weight in kernel:
            shifted_raw = raw if offset == 0.0 else scale_space_raw(
                raw, offset, bound)
            loss, diagnostics, _, _ = pair_loss(
                *item, shifted_raw, observations, ordinal_frames,
                views_by_side, teacher, selected, hyper, pipe, bound)
            (gradient,) = torch.autograd.grad(
                loss, (raw,), retain_graph=False, create_graph=False)
            core.require(bool(torch.isfinite(loss))
                         and bool(torch.isfinite(gradient)),
                         "Non-finite accumulated scale-space objective")
            loss_sum = loss_sum + float(weight) * loss.detach()
            gradient_sum = gradient_sum + float(weight) * gradient.detach()
            last_diagnostics = diagnostics
    scale = 1.0 / float(len(items))
    return loss_sum * scale, gradient_sum * scale, last_diagnostics


def scale_space_contract(bound):
    raw = torch.nn.Parameter(torch.tensor(0.75, device="cuda"))
    base_delta = core.physical_delta(raw, bound)
    rows = []
    for sigma in TEMPORAL_SIGMAS:
        for offset, weight in scale_space_kernel(sigma):
            shifted_raw = scale_space_raw(raw, offset, bound)
            recovered = core.physical_delta(shifted_raw, bound)
            error = float((recovered - (base_delta + offset)).abs().item())
            (gradient,) = torch.autograd.grad(
                recovered, (raw,), retain_graph=False, create_graph=False)
            core.require(error <= 2.0e-5 and bool(torch.isfinite(gradient)),
                         "Scale-space physical-clock composition failed")
            rows.append({"sigma": sigma, "offset": offset, "weight": weight,
                         "composition_error": error,
                         "gradient": float(gradient.item())})
    return {"pass": True, "rows": rows}


def finite_difference_contract(probe, observations, ordinal_frames,
                               views_by_side, teacher, selected, hyper, pipe,
                               bound):
    # The FD comparison uses one mask that is valid at raw0 and at every
    # registered +/-epsilon.  It therefore compares the same pixels without
    # letting active image boundaries create a false derivative mismatch.
    mask_sets = []
    prepass = [0.0]
    for epsilon in FD_EPSILONS:
        prepass.extend((epsilon, -epsilon))
    for value in prepass:
        probe_raw = torch.tensor(value, device="cuda")
        _, _, masks, _ = pair_loss(
            *probe, probe_raw, observations, ordinal_frames, views_by_side,
            teacher, selected, hyper, pipe, bound)
        mask_sets.append(masks)
    fixed_masks = tuple(torch.stack([
        masks[direction] for masks in mask_sets], dim=0).all(dim=0).detach()
        for direction in range(2))
    minimum = max(core.MIN_DYNAMIC_PIXELS, math.ceil(
        core.MIN_DYNAMIC_FRACTION * core.FEATURE_HEIGHT * core.FEATURE_WIDTH))
    core.require(all(int(mask.sum().item()) >= minimum for mask in fixed_masks),
                 "FD common mask has insufficient support")

    raw = torch.nn.Parameter(torch.zeros((), device="cuda"))
    center_loss, center_diag, _, _ = pair_loss(
        *probe, raw, observations, ordinal_frames, views_by_side, teacher,
        selected, hyper, pipe, bound, fixed_masks=fixed_masks)
    (autograd_value,) = torch.autograd.grad(
        center_loss, (raw,), retain_graph=False, create_graph=False)
    core.require(bool(torch.isfinite(autograd_value)),
                 "Non-finite autograd clock derivative")
    rows = []
    for epsilon in FD_EPSILONS:
        plus = torch.tensor(epsilon, device="cuda")
        minus = torch.tensor(-epsilon, device="cuda")
        plus_loss, plus_diag, _, _ = pair_loss(
            *probe, plus, observations, ordinal_frames, views_by_side,
            teacher, selected, hyper, pipe, bound, fixed_masks=fixed_masks)
        minus_loss, minus_diag, _, _ = pair_loss(
            *probe, minus, observations, ordinal_frames, views_by_side,
            teacher, selected, hyper, pipe, bound, fixed_masks=fixed_masks)
        # raw=0 is an exact camera-trajectory knot.  The camera interpolator
        # deliberately selects the interval on the positive side with
        # searchsorted(..., right=True), so autograd represents that branch's
        # derivative.  A central difference averages the two branches and is
        # not the matching derivative contract at the knot.
        forward_difference = (plus_loss - center_loss.detach()) / epsilon
        backward_difference = (center_loss.detach() - minus_loss) / epsilon
        central_difference = (plus_loss - minus_loss) / (2.0 * epsilon)
        absolute_error = abs(float(forward_difference.item())
                             - float(autograd_value.item()))
        scale = max(abs(float(forward_difference.item())),
                    abs(float(autograd_value.item())), 1.0e-6)
        rows.append({
            "epsilon_side_frames": epsilon,
            "finite_difference_branch": "positive_right_interval",
            "finite_difference": float(forward_difference.item()),
            "forward_difference": float(forward_difference.item()),
            "backward_difference": float(backward_difference.item()),
            "central_difference": float(central_difference.item()),
            "autograd": float(autograd_value.item()),
            "absolute_error": absolute_error,
            "relative_error": absolute_error / scale,
            "plus_loss": float(plus_loss.item()),
            "minus_loss": float(minus_loss.item()),
            "plus_valid": [plus_diag["forward"]["valid_pixels"],
                           plus_diag["backward"]["valid_pixels"]],
            "minus_valid": [minus_diag["forward"]["valid_pixels"],
                            minus_diag["backward"]["valid_pixels"]],
        })
    signs = [math.copysign(1.0, row["forward_difference"])
             for row in rows if abs(row["finite_difference"]) > 1.0e-8]
    core.require(not signs or all(value == signs[0] for value in signs),
                 "Finite-difference signs disagree across epsilons")
    core.require(all(row["relative_error"] <= 0.35
                     or row["absolute_error"] <= 2.0e-4 for row in rows[-2:]),
                 f"Autograd/finite-difference mismatch: {rows}")
    return {
        "probe": {"side": probe[0], "center": probe[1], "stride": probe[2]},
        "center_loss": float(center_loss.detach().item()),
        "center_diagnostics": center_diag,
        "autograd": float(autograd_value.detach().item()),
        "rows": rows,
        "fixed_mask_pixels": [int(mask.sum().item()) for mask in fixed_masks],
        "pass": True,
    }


def mechanical_contract(states, pipe):
    source, _, forward, _ = states
    visible = (forward["radii"] > 0) & forward["valid_gaussians"]
    pixels = forward["source_pixels"].detach()
    interior = (visible & (pixels[:, 0] >= 12.0)
                & (pixels[:, 0] <= core.FEATURE_WIDTH - 13.0)
                & (pixels[:, 1] >= 12.0)
                & (pixels[:, 1] <= core.FEATURE_HEIGHT - 13.0))
    candidates = torch.nonzero(interior, as_tuple=False).flatten()
    core.require(candidates.numel() >= 4,
                 "Insufficient interior Gaussians for projection audit")
    projection_rows = []
    for local_index in candidates[:4].tolist():
        settings = GaussianRasterizationSettings(
            image_height=core.FEATURE_HEIGHT,
            image_width=core.FEATURE_WIDTH,
            tanfovx=source["tanfovx"], tanfovy=source["tanfovy"],
            bg=torch.zeros(3, device="cuda"), scale_modifier=1.0,
            viewmatrix=source["viewmatrix"],
            projmatrix=source["full_projection"],
            projmatrix_intrinsic=source["full_projection"].detach(),
            intrinsic=source["intrinsic"], sh_degree=0,
            campos=source["campos"], prefiltered=False, debug=pipe.debug,
            debug_iter=TEACHER_ITERATION)
        means = source["means"][local_index:local_index + 1]
        zeros = torch.zeros_like(means, requires_grad=True)
        _, radii, _, alpha, _ = GaussianRasterizer(settings)(
            means3D=means, means2D=zeros,
            means2D_densify=torch.zeros_like(means, requires_grad=True),
            shift_factors=torch.zeros(3, device="cuda"), shs=None,
            colors_precomp=torch.ones(1, 3, device="cuda"),
            opacities=source["opacity"][local_index:local_index + 1],
            scales=source["scales"][local_index:local_index + 1],
            rotations=source["rotations"][local_index:local_index + 1],
            cov3D_precomp=None)
        if alpha.ndim == 2:
            alpha = alpha.unsqueeze(0)
        grid = core.pixel_grid(
            core.FEATURE_HEIGHT, core.FEATURE_WIDTH, alpha.device,
            alpha.dtype)
        denominator = alpha.sum()
        core.require(float(denominator.item()) > 0.0 and int(radii[0].item()) > 0,
                     "Isolated projection Gaussian did not rasterize")
        centroid = (grid * alpha[0, :, :, None]).sum(dim=(0, 1)) / denominator
        manual = pixels[local_index]
        error = torch.linalg.vector_norm(centroid - manual)
        projection_rows.append({
            "selected_local_index": local_index,
            "manual_pixel": manual.tolist(), "alpha_centroid": centroid.tolist(),
            "error_pixels": float(error.item())})
    core.require(max(row["error_pixels"] for row in projection_rows) <= 0.75,
                 f"Manual/CUDA projection mismatch: {projection_rows}")

    source_depth_per_gaussian = camera_depth(
        source["means"], source["viewmatrix"])
    zero_colors = torch.cat((
        torch.zeros_like(source["means"][:, :2]),
        source_depth_per_gaussian), dim=1)
    zero_dense, zero_alpha, _, _ = rasterize_source_colors(
        source, zero_colors, source["opacity"], pipe)
    zero_mask = zero_alpha >= core.ALPHA_MIN
    core.require(int(zero_mask.sum().item()) >= core.MIN_DYNAMIC_PIXELS,
                 "h=0 raster support is too small")
    zero_flow_max = float(zero_dense[:2][zero_mask.expand_as(
        zero_dense[:2])].abs().max().item())
    core.require(zero_flow_max <= 1.0e-7,
                 f"h=0 dense flow is not zero: {zero_flow_max}")

    constant = source["means"].new_tensor([1.25, -0.75])
    constant_colors = torch.cat((
        constant[None, :].repeat(source["means"].shape[0], 1),
        source_depth_per_gaussian), dim=1)
    constant_dense, constant_alpha, _, _ = rasterize_source_colors(
        source, constant_colors, source["opacity"], pipe)
    constant_mask = constant_alpha >= core.ALPHA_MIN
    constant_error = (constant_dense[:2]
                      - constant[:, None, None]).abs()
    constant_error_max = float(constant_error[
        constant_mask.expand_as(constant_error)].max().item())
    core.require(constant_error_max <= 2.0e-5,
                 f"Constant-flow raster recovery failed: {constant_error_max}")
    return {"projection_rows": projection_rows,
            "h0_per_gaussian_flow_absmax": zero_flow_max,
            "constant_flow": constant.tolist(),
            "constant_flow_recovery_absmax": constant_error_max,
            "pass": True}


def main():
    core.require(sys.flags.optimize == 0, "Optimized Python is forbidden")
    parser = argparse.ArgumentParser()
    model_group = base.ModelParams(parser, sentinel=True)
    opt_group = base.OptimizationParams(parser)
    pipe_group = base.PipelineParams(parser)
    hyper_group = base.ModelHiddenParams(parser)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--dynamic_selection", type=Path, required=True)
    parser.add_argument("--side_mode", choices=("joint", "left", "right"),
                        required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mechanical", action="store_true")
    parser.add_argument("--seed", type=int, default=6666)
    args = base.get_combined_args(parser)
    core.require(not args.output.exists(), f"Refusing existing output: {args.output}")
    core.require(not args.report.exists(), f"Refusing existing report: {args.report}")
    public_manifest_path = args.package / "public_manifest.json"
    observations_path = args.package / "observations.pt"
    dynamic_report_path = args.dynamic_selection / "dynamic_selection.json"
    dynamic_ids_path = args.dynamic_selection / "dynamic_gaussian_ids.pt"
    for path in (public_manifest_path, observations_path,
                 dynamic_report_path, dynamic_ids_path):
        core.require(path.is_file(), f"Missing Gate input: {path}")
    public_manifest = json.loads(public_manifest_path.read_text())
    dynamic_report = json.loads(dynamic_report_path.read_text())
    core.require(public_manifest["observations_sha256"] == sha256(observations_path),
                 "Anonymous observations hash mismatch")
    core.require(public_manifest["dynamic_ids_sha256"] == sha256(dynamic_ids_path),
                 "Dynamic ID hash mismatch")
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
        dataset, teacher, load_iteration=TEACHER_ITERATION, shuffle=False,
        duration=hyper.total_num_frames, loader=dataset.loader, opt=opt,
        load_test_cameras=False)
    core.require(scene.loaded_iter == TEACHER_ITERATION, "Teacher iteration mismatch")
    core.require(len(scene.getTestCameras()) == 0, "Formal cameras were constructed")
    core.require(getattr(teacher, "optimizer", None) is None,
                 "Teacher optimizer exists")
    core.require(all(value is None for name, value in vars(scene).items()
                     if name.startswith("optimizer")), "Scene optimizer exists")

    teacher_dir = Path(args.model_path) / "point_cloud" / "iteration_30000"
    teacher_hashes = {name: sha256(teacher_dir / name)
                      for name in EXPECTED_TEACHER}
    core.require(teacher_hashes == EXPECTED_TEACHER, "Teacher hash mismatch")
    rasterizer_path = Path(diff_gaussian_rasterization._C.__file__).resolve()
    core.require(sha256(rasterizer_path) == base.EXPECTED_RASTERIZER_SHA256,
                 "Rasterizer hash mismatch")

    views = scene.getTrainCameras()
    core.require(len(views) == 266, "Unexpected RGB train-camera count")
    views_by_side = {"left": {}, "right": {}}
    for view in views:
        side, frame = base.side_frame(view)
        core.require(view.thermal_image is None and not view.has_thermal,
                     "Gate trainer opened a native Thermal image")
        views_by_side[side][frame] = view
    ordinal_frames = {}
    for side, by_frame in views_by_side.items():
        frames = sorted(by_frame)
        core.require(len(frames) == 133
                     and all(b - a == 2 for a, b in zip(frames, frames[1:])),
                     f"Invalid ordinal frame map: {side}")
        ordinal_frames[side] = frames
    configure_pose_tracks(views_by_side, hyper.total_num_frames)
    frozen_tensors = rgb_fidelity.freeze_rgb_state(teacher, views)
    frozen_before, frozen_count = base.stable_tensor_hash(frozen_tensors)
    camera_rows_before, camera_hash_before = camera_manifest(views_by_side)

    observations = torch.load(observations_path, map_location="cpu")
    centers = list(public_manifest["common_center_ordinals"])
    core.require(centers == core.common_center_ordinals(133, 29),
                 "Anonymous package common centers changed")
    bound = int(public_manifest["data_bound_side_frames"])
    core.require(bound == core.data_bound([133, 133]) == 29,
                 "Data-derived bound mismatch")
    core.require(OPTIMIZER_STEPS == len(TEMPORAL_SIGMAS) * STEPS_PER_SCALE,
                 "Scale-space optimizer budget mismatch")
    selected = torch.load(dynamic_ids_path, map_location="cpu").to(
        device="cuda", dtype=torch.long)
    core.require(selected.numel() == dynamic_report["selected_count"],
                 "Dynamic ID count mismatch")

    allowed_sides = ("left", "right") if args.side_mode == "joint" else (
        args.side_mode,)
    items = [(side, center, stride) for side in allowed_sides
             for center in centers for stride in core.STRIDES]
    probe = (allowed_sides[0], centers[len(centers) // 2], core.STRIDES[1])
    fd_contract = finite_difference_contract(
        probe, observations, ordinal_frames, views_by_side, teacher, selected,
        hyper, pipe, bound)
    raw = torch.nn.Parameter(torch.zeros((), device="cuda"))
    core.require(raw.is_leaf and raw.numel() == 1 and float(raw.item()) == 0.0,
                 "Clock raw is not one fresh zero leaf")
    optimizer = torch.optim.Adam([raw], lr=CLOCK_LR, eps=1.0e-15)
    parameters = [parameter for group in optimizer.param_groups
                  for parameter in group["params"]]
    core.require(parameters == [raw], "Optimizer does not contain raw exactly once")
    core.require(optimizer.state == {}, "Clock Adam state was not created empty")

    if args.mechanical:
        raw0_aggregate_loss = None
        raw0_aggregate_gradient = None
    else:
        raw0_loss_tensor, raw0_gradient_tensor, _ = accumulated_raw_gradient(
            items, raw, observations, ordinal_frames, views_by_side, teacher,
            selected, hyper, pipe, bound,
            temporal_sigma=TEMPORAL_SIGMAS[0])
        raw0_aggregate_loss = float(raw0_loss_tensor.item())
        raw0_aggregate_gradient = float(raw0_gradient_tensor.item())
        core.require(math.isfinite(raw0_aggregate_loss)
                     and math.isfinite(raw0_aggregate_gradient),
                     "Non-finite full-support raw0 evidence")
        core.require(optimizer.state == {},
                     "Raw0 evidence unexpectedly initialized Adam state")

    initial_loss, initial_diag, _, initial_states = pair_loss(
        *probe, raw, observations, ordinal_frames, views_by_side, teacher,
        selected, hyper, pipe, bound)
    mechanics = mechanical_contract(initial_states, pipe)
    scale_space_mechanics = scale_space_contract(bound)
    records = []
    started = time.time()
    if not args.mechanical:
        schedule = deterministic_schedule(
            items, OPTIMIZER_STEPS * OPTIMIZER_BATCH_SIZE,
            args.seed + len(allowed_sides))
        for step in range(1, OPTIMIZER_STEPS + 1):
            scale_index = (step - 1) // STEPS_PER_SCALE
            temporal_sigma = TEMPORAL_SIGMAS[scale_index]
            begin = (step - 1) * OPTIMIZER_BATCH_SIZE
            batch = schedule[begin:begin + OPTIMIZER_BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss, gradient, diagnostics = accumulated_raw_gradient(
                batch, raw, observations, ordinal_frames, views_by_side,
                teacher, selected, hyper, pipe, bound,
                temporal_sigma=temporal_sigma)
            raw.grad = gradient.clone()
            core.require(bool(torch.isfinite(raw.grad)),
                         "Clock raw gradient is missing or non-finite")
            core.require(all(value.grad is None for _, value in frozen_tensors),
                         "Clock backward populated frozen Teacher/camera gradient")
            optimizer.step()
            delta = core.physical_delta(raw.detach(), bound)
            core.require(bool(torch.isfinite(delta)), "Non-finite learned clock")
            if step == 1 or step == OPTIMIZER_STEPS or step % 32 == 0:
                row = {
                    "step": step, "loss": float(loss.detach().item()),
                    "scale_index": scale_index,
                    "temporal_sigma_side_frames": temporal_sigma,
                    "batch_item_count": len(batch),
                    "raw_side_frames": float(raw.detach().item()),
                    "gradient": float(raw.grad.detach().item()),
                    "delta_side_frames": float(delta.item()),
                    "diagnostics": diagnostics,
                }
                records.append(row)
                print("GEOFLOW_CLOCK " + json.dumps(row, sort_keys=True),
                      flush=True)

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

    final_delta = float(core.physical_delta(raw.detach(), bound).item())
    report = {
        "schema": SCHEMA,
        "status": "MECHANICAL_PASS" if args.mechanical else "RUN_COMPLETE",
        "package_id": public_manifest["package_id"],
        "side_mode": args.side_mode,
        "mechanical_only": bool(args.mechanical),
        "formal_camera_count": 0,
        "native_thermal_opened": False,
        "scene_optimizer_count": 0,
        "gaussian_optimizer_exists": False,
        "raw_numel": raw.numel(), "raw_is_leaf": raw.is_leaf,
        "optimizer_parameter_count": len(parameters),
        "optimizer_steps": 0 if args.mechanical else OPTIMIZER_STEPS,
        "optimizer_batch_size": OPTIMIZER_BATCH_SIZE,
        "clock_lr": CLOCK_LR,
        "temporal_sigmas_side_frames": list(TEMPORAL_SIGMAS),
        "steps_per_scale": STEPS_PER_SCALE,
        "gaussian_kernel_positions": list(GAUSSIAN_KERNEL_POSITIONS),
        "gaussian_kernel_weights": list(GAUSSIAN_KERNEL_WEIGHTS),
        "raw0_objective_sigma_side_frames": TEMPORAL_SIGMAS[0],
        "raw_initial_side_frames": 0.0,
        "raw_final_side_frames": float(raw.detach().item()),
        "delta_final_side_frames": final_delta,
        "data_bound_side_frames": bound,
        "scene_frame_step_per_side_frame": 2,
        "delta_final_scene_frames": 2.0 * final_delta,
        "strides_side_frames": list(core.STRIDES),
        "common_center_count_per_side": len(centers),
        "common_center_ordinals": centers,
        "teacher_hashes": teacher_hashes,
        "rasterizer_sha256": sha256(rasterizer_path),
        "dynamic_ids_sha256": sha256(dynamic_ids_path),
        "observations_sha256": sha256(observations_path),
        "frozen_state_hash_before": frozen_before,
        "frozen_state_hash_after": frozen_after,
        "frozen_state_tensor_count": frozen_count,
        "camera_manifest_hash_before": camera_hash_before,
        "camera_manifest_hash_after": camera_hash_after,
        "finite_difference_contract": fd_contract,
        "raw0_aggregate_loss": raw0_aggregate_loss,
        "raw0_aggregate_gradient": raw0_aggregate_gradient,
        "mechanical_contract": mechanics,
        "scale_space_contract": scale_space_mechanics,
        "initial_probe_loss": float(initial_loss.detach().item()),
        "initial_probe_diagnostics": initial_diag,
        "records": records,
        "elapsed_seconds": time.time() - started,
        "absent_paths": {
            "truth_input": True, "candidate_enumeration": True,
            "bootstrap": True, "formal_cameras": True,
            "test_time_optimization": True, "scene_updates": True,
            "pose_updates": True, "thermal_reconstruction_clock_loss": True,
            "scale_space_argmin_or_candidate_selection": True,
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output / "RUN_COMPLETE").write_text(report["status"] + "\n")
    print("GEOFLOWSYNC_GATE_V1_COMPLETE " + json.dumps({
        "package": report["package_id"], "side_mode": args.side_mode,
        "delta": final_delta, "status": report["status"]}, sort_keys=True),
        flush=True)


if __name__ == "__main__":
    main()
