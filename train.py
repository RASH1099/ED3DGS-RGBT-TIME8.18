#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import math
import hashlib
import json
import numpy as np
import random
import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, l2_loss, lpips_loss
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from torch.utils.tensorboard import SummaryWriter
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from utils.timer import Timer
from utils.extra_utils import o3d_knn, weighted_l2_loss_v2, image_sampler, calculate_distances, sample_camera
from utils.modality_routing import compute_modality_routing
import geoflow_softvolume_stage_v1
import training_renderer_clock_gate_v1
import fullscene_schedule_v1
import pose_calibration_v34
import pose_math_v34

# import lpips
from time import time
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)


def configure_blind_reconstruction_support(scene, learned_clock_report):
    """Expand reconstruction support from the learned clock, without shift truth."""
    if os.environ.get("ED3DGS_R25_DUAL_SUPPORT") != "1":
        return None
    if not scene.temporal_alignment_enabled or scene.temporal_affine_clock_enabled:
        raise RuntimeError("R25 dual support requires a learned scalar clock")
    learned_offset = float(scene.temporal_offset_frames().detach().item())
    if (not math.isfinite(learned_offset)
            or abs(learned_offset - float(
                learned_clock_report["learned_offset_frames"])) > 1e-6):
        raise RuntimeError("Dual-support clock state does not match Stage-A")

    selected = []
    side_counts = {"left": 0, "right": 0}
    duration_max = float(scene.maxtime) - 1.0
    for camera in scene.getTrainCameras():
        side, frame = scene._camera_state_side_frame(camera)
        if side not in side_counts or frame is None:
            continue
        query_frame = float(frame) + learned_offset
        pose_min = float(camera.temporal_pose_frames[0].detach().item())
        pose_max = float(camera.temporal_pose_frames[-1].detach().item())
        if (0.0 <= query_frame <= duration_max
                and pose_min <= query_frame <= pose_max):
            selected.append(camera)
            side_counts[side] += 1

    calibration_cameras = list(scene.stage2_training_cameras)
    if len(selected) <= len(calibration_cameras) or min(side_counts.values()) < 120:
        raise RuntimeError(
            "Blind reconstruction support did not expand sufficiently: "
            f"selected={len(selected)} sides={side_counts}")
    observed_shifts = sorted({int(camera.thermal_frame_shift)
                              for camera in selected})
    if observed_shifts != [8]:
        raise RuntimeError(
            "Blindly selected support includes synthetic boundary fallback: "
            f"{observed_shifts}")

    selected_names = [camera.image_name for camera in selected]
    report = {
        "schema": "covers_r25_blind_dual_support_v1",
        "selection_inputs": ["learned_offset_frames", "trajectory_bounds"],
        "shift_truth_used_for_selection": False,
        "learned_offset_frames": learned_offset,
        "calibration_camera_count": len(calibration_cameras),
        "reconstruction_camera_count": len(selected),
        "reconstruction_cameras_by_side": side_counts,
        "selected_observation_shifts_audit_only": observed_shifts,
        "selected_names": selected_names,
        "selected_names_sha256": hashlib.sha256(
            "\n".join(selected_names).encode("utf-8")).hexdigest(),
    }
    scene.stage2_reconstruction_cameras = selected
    scene.stage2_reconstruction_support_report = report
    print("STAGE2_BLIND_DUAL_SUPPORT " + json.dumps(report, sort_keys=True))
    return report


def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations, 
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, tb_writer, train_iter,timer, start_time):
    first_iter = 0
    v34_block_calibration = (
        os.environ.get("ED3DGS_BLOCK_CALIBRATION_V34") == "1")
    geoflow_clock = (
        os.environ.get("ED3DGS_GEOFLOW_SOFTVOLUME_V1") == "1")
    matched_arm = os.environ.get("ED3DGS_R25_MATCHED_ARM", "")
    fourarm = os.environ.get("ED3DGS_R25_FOURARM", "")
    valid_fourarms = {"baseline", "time_only", "pose_only", "full"}
    if fourarm and fourarm not in valid_fourarms:
        raise ValueError(f"Invalid ED3DGS_R25_FOURARM: {fourarm!r}")
    matched_clock_only_block = (
        (matched_arm == "shifted_r25_clock" or fourarm == "time_only")
        and v34_block_calibration)
    full_scene_steps = bool(getattr(
        opt, "scene_optimizer_every_iteration", False))
    scene_optimizer_target_steps = int(getattr(
        opt, "scene_optimizer_target_steps", 0))
    if full_scene_steps:
        if not (matched_clock_only_block or fourarm in valid_fourarms):
            raise ValueError(
                "full Scene-step schedule requires a released R25 arm")
        if scene_optimizer_target_steps != int(train_iter):
            raise ValueError(
                "scene_optimizer_target_steps must equal the main iteration budget")

    if opt.thermal_only and opt.rgb_only_teacher:
        raise ValueError("thermal_only and rgb_only_teacher are mutually exclusive")
    if opt.rgb_only_teacher:
        for name, parameter in gaussians._deformation.named_parameters():
            if "thermal" in name.lower():
                parameter.requires_grad_(False)
    gaussians.training_setup(opt)
    if opt.rgb_only_teacher:
        required = {
            "no_thermal_pose_opt": bool(opt.no_thermal_pose_opt),
            "enable_modality_densify_disabled": not bool(opt.enable_modality_densify),
            "temporal_alignment_disabled": not bool(opt.temporal_alignment_enabled),
            "thermal_intrinsic_prior_disabled": opt.thermal_intrinsic_prior_weight == 0,
            "thermal_loss_weight_zero": opt.thermal_loss_weight == 0,
            "thermal_feature_lr_zero": opt.thermal_feature_lr == 0,
            "thermal_opacity_lr_zero": opt.thermal_opacity_lr == 0,
            "modality_lr_zero": opt.modality_lr == 0,
            "thermal_geometry_change_disabled": not bool(hyper.change_thermal_geo),
        }
        failed = [name for name, passed in required.items() if not passed]
        if failed or scene.has_thermal_pose:
            raise RuntimeError(
                f"invalid RGB-only teacher contract: failed={failed}, "
                f"scene.has_thermal_pose={scene.has_thermal_pose}")
    # Thermal intrinsics/pose now handled by Scene optimizers (Self-Cali-GS style)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    bg_thermal = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    background_thermal = torch.tensor(bg_thermal, dtype=torch.float32, device="cuda")
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter
    
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1

    train_cams = getattr(
        scene, "stage2_reconstruction_cameras",
        getattr(scene, "stage2_training_cameras", scene.getTrainCameras()))
    video_cams = None

    num_traincams = 1
    if dataset.loader != 'nerfies': # for multi-view setting
        num_traincams = int(len(train_cams) / scene.maxtime)
    
        camera_centers = []
        for i in range(num_traincams):
            camera_centers.append(train_cams[i*scene.maxtime].camera_center.cpu().numpy())
        camera_centers = np.array(camera_centers)
        cam_dists = calculate_distances(camera_centers)
        sorted_dists = np.unique(cam_dists)
        min_dist = sorted_dists[int(sorted_dists.shape[0] * 0.5)]

        last_camera_index = 0
    
    cam_no_list = list(set(c.cam_no for c in train_cams))
    print("train cameras:", cam_no_list)
    if dataset.loader in ['nerfies']:  # single-view
        loss_list = np.zeros([num_traincams, scene.maxtime]) + 100  # pick frames that have not yet been sampled
    else:  # n3v, technicolor, etc.
        loss_list = np.zeros([max(cam_no_list) + 1, scene.maxtime])
        for c in cam_no_list:
            loss_list[c] = 100

    ssim_cnt = 0
    sampled_frame_no = None
    prev_num_pts = 0
    scene_optimizer_step_count = 0
    scene_optimizer_last_step_iteration = 0
    clock_stage2_update_count = 0
    optimizer_phase_counts = {
        "calibration": 0,
        "reconstruction": 0,
        "warmup": 0,
        "joint": 0,
    }
    scene_save_step_counts = {}
    checkpoint_step_counts = {}

    # We sort training images to sample image of the desired camera number and frame.
    if dataset.loader not in ['nerfies']:
        train_cams = sorted(train_cams, key=lambda x: (x.cam_no, x.frame_no))

    viewpoint_stack = train_cams
    method = None

    thermal_luma_weights = torch.tensor([0.299, 0.587, 0.114], device="cuda").view(1, 3, 1, 1)

    def _thermal_gray_l1(pred, gt):
        pred_gray = (pred * thermal_luma_weights).sum(dim=1, keepdim=True)
        gt_gray = (gt * thermal_luma_weights).sum(dim=1, keepdim=True)
        return torch.abs(pred_gray - gt_gray).mean() * opt.thermal_pose_gray_loss_weight

    def _get_thermal_pose_params():
        params = []
        seen = set()
        for cam in train_cams:
            if not (hasattr(cam, "has_thermal") and cam.has_thermal):
                continue
            names = ("thermal_delta_quaternion", "thermal_delta_translation")
            if not v34_block_calibration:
                names += ("learnable_tfovx", "learnable_tfovy")
            for name in names:
                param = getattr(cam, name, None)
                if param is not None and param.requires_grad and id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    def _thermal_intrinsic_prior():
        terms = []
        seen_x = set()
        seen_y = set()
        for cam in train_cams:
            if not (hasattr(cam, "has_thermal") and cam.has_thermal):
                continue
            fovx, fovy = cam.get_thermal_fovs()
            if id(cam.learnable_tfovx) not in seen_x:
                seen_x.add(id(cam.learnable_tfovx))
                init = torch.as_tensor(cam.TFoVx, device=fovx.device, dtype=fovx.dtype)
                log_scale = torch.log(torch.tan(0.5 * init) / torch.tan(0.5 * fovx))
                terms.append(log_scale.square())
            if (not cam.thermal_intrinsic_tied_aspect
                    and id(cam.learnable_tfovy) not in seen_y):
                seen_y.add(id(cam.learnable_tfovy))
                init = torch.as_tensor(cam.TFoVy, device=fovy.device, dtype=fovy.dtype)
                log_scale = torch.log(torch.tan(0.5 * init) / torch.tan(0.5 * fovy))
                terms.append(log_scale.square())
        if not terms:
            return torch.tensor(0.0, device="cuda")
        return torch.stack(terms).mean()

    thermal_pose_params = [] if opt.rgb_only_teacher else _get_thermal_pose_params()
    calibration_reconstruction_alternation = bool(getattr(
        opt, "calibration_reconstruction_alternation", False))
    calibration_reconstruction_phase_length = int(getattr(
        opt, "calibration_reconstruction_phase_length", 8))
    calibration_reconstruction_start_iter = int(opt.temporal_offset_start_iter)
    if scene.has_thermal_pose:
        calibration_reconstruction_start_iter = max(
            int(opt.thermal_pose_start_iter), int(opt.temporal_offset_start_iter))
    if calibration_reconstruction_alternation:
        if calibration_reconstruction_phase_length <= 0:
            raise ValueError(
                "calibration_reconstruction_phase_length must be positive")
        if not (scene.temporal_alignment_enabled or scene.has_thermal_pose):
            raise ValueError(
                "calibration/reconstruction alternation requires temporal "
                "alignment or Thermal pose")
        if (scene.has_thermal_pose
                and opt.thermal_pose_start_iter != opt.temporal_offset_start_iter):
            raise ValueError(
                "alternating Thermal pose and temporal scalar must share a "
                "start iteration")
        print("STAGE2_OPTIMIZER_ALTERNATION " + json.dumps({
            "calibration_updates": (
                ["temporal_offset"] if scene.temporal_alignment_enabled else [])
            + (["thermal_pose"] if scene.has_thermal_pose else []),
            "phase_length": calibration_reconstruction_phase_length,
            "reconstruction_updates": ["gaussian", "deformation", "appearance"],
            "start_iteration": calibration_reconstruction_start_iter,
        }, sort_keys=True))
    if v34_block_calibration:
        if not (calibration_reconstruction_alternation
                and (scene.has_thermal_pose or matched_clock_only_block)
                and (scene.temporal_alignment_enabled or scene.has_thermal_pose)):
            raise ValueError(
                "v34 block calibration requires A/B phases and at least one "
                "enabled clock/pose calibration parameter")
        if float(opt.thermal_intrinsic_lr) != 0.0:
            raise ValueError("v34 requires frozen Thermal intrinsics")
        if calibration_reconstruction_phase_length != 8:
            raise ValueError("v34 requires the locked 8/8 A/B phase length")
        print("V34_BLOCK_CALIBRATION_CONTRACT " + json.dumps({
            "clock_update_interval": 32,
            "clock_window_centers_per_side": 9,
            "pose_loss": (("thermal_gray_L1" if fourarm else
                           "0.5*MIND+0.5*polarity_invariant_NGF")
                          if scene.has_thermal_pose else "disabled"),
            "pose_updates": ("every_calibration_iteration"
                             if scene.has_thermal_pose else "disabled"),
            "scene_updates": (
                "every_main_iteration"
                if full_scene_steps else "reconstruction_iterations_only"),
            "thermal_intrinsics_frozen": True,
        }, sort_keys=True))
        if scene.has_thermal_pose:
            v34_pose_views_by_side = {"left": [], "right": []}
            for camera in train_cams:
                side, frame = scene._camera_state_side_frame(camera)
                if side in v34_pose_views_by_side and frame is not None:
                    v34_pose_views_by_side[side].append((int(frame), camera))
            for side in ("left", "right"):
                v34_pose_views_by_side[side].sort(key=lambda row: row[0])
            pose_frames = {
                side: [frame for frame, _ in rows]
                for side, rows in v34_pose_views_by_side.items()
            }
            if (not pose_frames["left"]
                    or len(pose_frames["left"]) != len(pose_frames["right"])):
                raise RuntimeError(
                    "v34 pose batches require balanced left/right support")

            def v34_pose_batch(current_iteration):
                relative = int(current_iteration) - calibration_reconstruction_start_iter
                cycle_length = 2 * calibration_reconstruction_phase_length
                within_cycle = relative % cycle_length
                if relative < 0 or within_cycle >= calibration_reconstruction_phase_length:
                    raise RuntimeError("v34 pose batch requested outside calibration phase")
                update_index = ((relative // cycle_length)
                                * calibration_reconstruction_phase_length
                                + within_cycle)
                frame_index = update_index % len(pose_frames["left"])
                return [
                    v34_pose_views_by_side[side][frame_index][1]
                    for side in ("left", "right")
                ], {
                    "frames": {
                        side: pose_frames[side][frame_index]
                        for side in ("left", "right")
                    },
                    "frame_index": frame_index,
                    "update_index": update_index,
                    "sides": ["left", "right"],
                }
        else:
            v34_pose_views_by_side = None
    else:
        v34_pose_views_by_side = None

    if opt.rgb_only_teacher:
        print("=" * 60)
        print("[RGBTeacher] RGB-ONLY TEACHER MODE ACTIVE")
        print("[RGBTeacher] Thermal rendering: DISABLED")
        print("[RGBTeacher] Thermal loss/pose/intrinsics/temporal alignment: DISABLED")
        print("[RGBTeacher] Densification: RGB gradient only")
        print("[RGBTeacher] Routing: forced all-shared")
        print("=" * 60)

    # Thermal-only mode diagnostic
    if opt.thermal_only:
        print("=" * 60)
        print("[ThermalOnly] THERMAL-ONLY MODE ACTIVE")
        print("[ThermalOnly] RGB rendering: DISABLED")
        print("[ThermalOnly] RGB loss: DISABLED")
        print("[ThermalOnly] All geometry (xyz, scales, rotations): learned from thermal")
        print("[ThermalOnly] All appearance (thermal SH, thermal opacity): learned from thermal")
        print("[ThermalOnly] Densification: thermal gradient only")
        print("[ThermalOnly] Routing: forced all-shared")
        print("=" * 60)

    # Diagnostic: verify thermal pose is trainable (Camera-level params)
    if scene.has_thermal_pose:
        cam0 = scene.getTrainCameras()[0]
        dq_req = cam0.thermal_delta_quaternion.requires_grad
        dt_req = cam0.thermal_delta_translation.requires_grad
        print(f"[ThermalPose] Camera-level delta: quat.requires_grad={dq_req}, trans.requires_grad={dt_req}")
        print(f"[ThermalPose] delta_quaternion init: {cam0.thermal_delta_quaternion.data}")
        print(f"[ThermalPose] delta_translation init: {cam0.thermal_delta_translation.data}")
        print(f"[ThermalPose] optimizers: rotation={scene.optimizer_thermal_rotation is not None}, "
              f"translation={scene.optimizer_thermal_translation is not None}, "
              f"fovx={scene.optimizer_thermal_fovx is not None}, "
              f"fovy={scene.optimizer_thermal_fovy is not None}")

    # Diagnostic: verify 3dgs-pose rasterizer supports pose gradients
    import diff_gaussian_rasterization as dgr
    import inspect
    bw_src = inspect.getsource(dgr._RasterizeGaussians.backward)
    if 'grad_world_view' in bw_src:
        print("[Rasterizer] 3dgs-pose detected: grad_world_view supported")
    else:
        print("[Rasterizer] WARNING: old rasterizer detected, pose gradients NOT supported!")

    start_time = time()
    for iteration in range(first_iter, final_iter+1):
        iter_start.record()

        if (calibration_reconstruction_alternation
                and iteration >= calibration_reconstruction_start_iter):
            phase_index = (
                (iteration - calibration_reconstruction_start_iter)
                // calibration_reconstruction_phase_length
            )
            optimizer_phase = (
                "calibration" if phase_index % 2 == 0 else "reconstruction")
        elif calibration_reconstruction_alternation:
            optimizer_phase = "warmup"
        else:
            optimizer_phase = "joint"
        optimizer_phase_counts[optimizer_phase] += 1
        step_scene_optimizer = fullscene_schedule_v1.should_step_scene(
            full_scene_steps, optimizer_phase)
        step_calibration_optimizers = optimizer_phase in {"joint", "calibration"}

        v34_clock_step = False
        if v34_clock_step:
            internal_clock_stage_v34.stage2_structural_step(
                scene, gaussians, pipe, hyper, background, iteration)
            clock_stage2_update_count += 1

        gaussians.update_learning_rate(iteration)
        gaussians.update_pose(iteration)
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # opt.batch_size = 2
        ### Instead of the complex process below, simply training on random frames will also work well. If you follow this, comment out the `train_cams` sorting process above.
        if dataset.loader == 'nerfies':
            frame_set = np.random.choice(range(math.ceil(len(viewpoint_stack) / 2)), size=max(opt.batch_size // 2, 1))
            viewpoint_cams = [viewpoint_stack[(f*2) % scene.maxtime] for f in frame_set] + \
                             [viewpoint_stack[(f*2+1) % scene.maxtime] for f in frame_set]
        else:
            # Pick camera
            method = "random" if iteration < opt.random_until or iteration % 2 == 1 else "by_error"

            cam_no = []
            for _ in range(opt.batch_size):
                last_camera_index = sample_camera(cam_dists, last_camera_index, min_dist)
                cam_no.append(last_camera_index)
            
            viewpoint_cams, sampled_cam_no, sampled_frame_no = image_sampler(method=method, loader=viewpoint_stack, loss_list=loss_list, batch_size=opt.batch_size, \
                cam_no=cam_no, frame_no=sampled_frame_no, total_num_frames=scene.maxtime)
            if iteration >= opt.random_until and opt.num_multiview_ssim > 0 and iteration % 50 < opt.num_multiview_ssim:
                sampled_frame_no = sampled_frame_no  # reuse sampled frame (num_multiview_ssim) times
            else:
                sampled_frame_no = None
        ###

        # Routing stage control (A: force shared, B/C: gumbel + prior, D: freeze)
        if opt.thermal_only or opt.rgb_only_teacher:
            routing_stage = "A"  # single-modality modes use shared geometry only
        elif iteration < opt.modality_stage_a_until:
            routing_stage = "A"
        elif iteration < opt.modality_stage_b_until:
            routing_stage = "B"
        elif iteration < opt.modality_stage_c_until:
            routing_stage = "C"
        else:
            routing_stage = "D"

        if routing_stage == "A":
            s_hard = torch.zeros((gaussians.get_xyz.shape[0], 3), device="cuda")
            s_hard[:, 0] = 1.0
            s_soft = s_hard
        elif routing_stage == "D":
            s_soft = torch.softmax(gaussians._logit_modality, dim=-1)
            s_hard = torch.zeros_like(s_soft)
            s_hard.scatter_(1, torch.argmax(s_soft, dim=-1, keepdim=True), 1.0)
        else:
            s_hard, s_soft = compute_modality_routing(gaussians._logit_modality, tau=opt.modality_tau, hard=True)

        if routing_stage == "D":
            gaussians._logit_modality.requires_grad_(False)
            for param_group in gaussians.optimizer.param_groups:
                if param_group["name"] == "logit_modality":
                    param_group["lr"] = 0.0

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        
        # images = []
        images_rgb = []
        images_thermal = []
        # gt_images = []
        gt_images_rgb = []
        gt_images_thermal = []
        radii_rgb_list = []
        radii_th_list = []
        visibility_filter_rgb_list = []
        visibility_filter_th_list = []
        viewspace_point_tensor_rgb_list = []
        viewspace_point_tensor_th_list = []
        cam_no_list, frame_no_list = [], []

        for viewpoint_cam in viewpoint_cams:
            if type(viewpoint_cam.original_image) == type(None):
                viewpoint_cam.load_image()  # for lazy loading (to avoid OOM issue)

            cam_no = viewpoint_cam.cam_no
            frame_no = viewpoint_cam.frame_no
            cam_no_list.append(cam_no)
            frame_no_list.append(frame_no)

            # 渲染 RGB 与 Thermal 两种模态

            render_pkg = render(viewpoint_cam, gaussians, pipe, background, background_thermal,
                               cam_no=cam_no, iter=iteration,
                               num_down_emb_c=hyper.min_embeddings, num_down_emb_f=hyper.min_embeddings,
                               modality_routing=s_hard, modality_tau=opt.modality_tau, modality_stage=routing_stage,
                               thermal_only=opt.thermal_only,
                               rgb_only_teacher=opt.rgb_only_teacher)
            if bool(render_pkg.get("rgb_only_teacher", False)) != bool(opt.rgb_only_teacher):
                raise RuntimeError("renderer RGB-only contract mismatch")

            image_rgb = render_pkg["render_rgb"]
            image_thermal = render_pkg["render_thermal"]
            viewspace_point_tensor_rgb = render_pkg.get(
                "viewspace_points_rgb", render_pkg["viewspace_points"])
            viewspace_point_tensor_th = render_pkg.get(
                "viewspace_points_th", render_pkg["viewspace_points"])
            visibility_filter_rgb = render_pkg.get(
                "visibility_filter_rgb", render_pkg["visibility_filter"])
            visibility_filter_th = render_pkg.get(
                "visibility_filter_th", render_pkg["visibility_filter"])
            radii_rgb = render_pkg.get("radii_rgb", render_pkg["radii"])
            radii_th = render_pkg.get("radii_th", render_pkg["radii"])

            images_rgb.append(image_rgb.unsqueeze(0))
            if not opt.rgb_only_teacher:
                images_thermal.append(image_thermal.unsqueeze(0))

            gt_rgb = viewpoint_cam.original_image.cuda()

            gt_images_rgb.append(gt_rgb.unsqueeze(0))
            if not opt.rgb_only_teacher:
                gt_thermal = viewpoint_cam.thermal_image.cuda()
                gt_images_thermal.append(gt_thermal.unsqueeze(0))

            del image_rgb, image_thermal, gt_rgb
            if not opt.rgb_only_teacher:
                del gt_thermal

            radii_rgb_list.append(radii_rgb.unsqueeze(0))
            visibility_filter_rgb_list.append(visibility_filter_rgb.unsqueeze(0))
            viewspace_point_tensor_rgb_list.append(viewspace_point_tensor_rgb)
            if not opt.rgb_only_teacher:
                radii_th_list.append(radii_th.unsqueeze(0))
                visibility_filter_th_list.append(visibility_filter_th.unsqueeze(0))
                viewspace_point_tensor_th_list.append(viewspace_point_tensor_th)

        radii_rgb = torch.cat(radii_rgb_list,0).max(dim=0).values
        visibility_filter_rgb = torch.cat(visibility_filter_rgb_list).any(dim=0)
        if opt.rgb_only_teacher:
            radii_th = torch.zeros_like(radii_rgb)
            radii = radii_rgb
            visibility_filter_th = torch.zeros_like(visibility_filter_rgb)
            visibility_filter = visibility_filter_rgb
        else:
            radii_th = torch.cat(radii_th_list,0).max(dim=0).values
            radii = torch.maximum(radii_rgb, radii_th)
            visibility_filter_th = torch.cat(visibility_filter_th_list).any(dim=0)
            visibility_filter = torch.logical_or(visibility_filter_rgb, visibility_filter_th)
        # image_tensor = torch.cat(images,0)
        # gt_image_tensor = torch.cat(gt_images,0)
        image_tensor_rgb = torch.cat(images_rgb,0)
        gt_image_tensor_rgb = torch.cat(gt_images_rgb,0)
        if not opt.rgb_only_teacher:
            image_tensor_thermal = torch.cat(images_thermal,0)
            gt_image_tensor_thermal = torch.cat(gt_images_thermal,0)

        # print(gt_image_tensor_thermal.mean(), image_tensor_thermal.mean())

        thermal_pose_gray_loss = torch.tensor(0.0, device="cuda")
        v34_pose_loss = torch.tensor(0.0, device="cuda")
        v34_pose_components = None
        v34_pose_batch_report = None
        if (v34_block_calibration and not fourarm
                and optimizer_phase == "calibration"
                and scene.has_thermal_pose
                and iteration >= opt.thermal_pose_start_iter):
            v34_pose_views, v34_pose_batch_report = v34_pose_batch(iteration)
            if not hasattr(scene, "v34_pose_derivative_audit"):
                scene.v34_pose_derivative_audit = (
                    pose_calibration_v34.directional_derivative_audit(
                        v34_pose_views[0], gaussians, pipe, hyper, background,
                        iteration, scene.cameras_extent))
                print("V34_POSE_DERIVATIVE_AUDIT " + json.dumps(
                    scene.v34_pose_derivative_audit, sort_keys=True))
            v34_pose_loss, v34_pose_components = (
                pose_calibration_v34.batch_pose_loss(
                    v34_pose_views, gaussians, pipe, hyper, background,
                    iteration))

        # Ll1 = l1_loss(image_tensor, gt_image_tensor, keepdim=True)
        # Ll1_items = Ll1.detach()
        # Ll1 = Ll1.mean()
        # if opt.lambda_dssim > 0. and sampled_frame_no != None or (method == "by_error" and (iteration % 10 == 0) and opt.num_multiview_ssim==0):
        #     ssim_value, ssim_map = ssim(image_tensor, gt_image_tensor)
        #     Lssim = (1 - ssim_value) / 2
        #     loss = Ll1 + opt.lambda_dssim * Lssim
        # else:
        #     loss = Ll1

        if opt.rgb_only_teacher:
            Ll1_rgb = l1_loss(image_tensor_rgb, gt_image_tensor_rgb, keepdim=True)
            Ll1_rgb_items = Ll1_rgb.detach()
            Ll1_rgb = Ll1_rgb.mean()
            if opt.lambda_dssim > 0. and sampled_frame_no != None or (method == "by_error" and (iteration % 10 == 0) and opt.num_multiview_ssim==0):
                ssim_value_rgb, _ = ssim(image_tensor_rgb, gt_image_tensor_rgb)
                Lssim_rgb = (1 - ssim_value_rgb) / 2
                loss_rgb = Ll1_rgb + opt.lambda_dssim * Lssim_rgb
            else:
                loss_rgb = Ll1_rgb
            Ll1_thermal = torch.tensor(0.0, device="cuda")
            loss_thermal = torch.tensor(0.0, device="cuda")
            loss = loss_rgb
            loss_prior = torch.tensor(0.0, device=loss.device)
            entropy = torch.tensor(0.0, device=loss.device)
            p = torch.tensor([1.0, 0.0, 0.0], device=loss.device)
        elif opt.thermal_only:
            # ---- Thermal-only: single modality loss ----
            Ll1_rgb = torch.tensor(0.0, device="cuda")
            Ll1_rgb_items = torch.zeros(1, 1, device="cuda")
            loss_rgb = torch.tensor(0.0, device="cuda")

            Ll1_thermal = l1_loss(image_tensor_thermal, gt_image_tensor_thermal, keepdim=True)
            Ll1_thermal_items = Ll1_thermal.detach()
            Ll1_thermal = Ll1_thermal.mean()
            loss_thermal = Ll1_thermal
            loss = loss_thermal  # only thermal loss, no RGB, no routing

            loss_prior = torch.tensor(0.0, device=loss.device)
            entropy = torch.tensor(0.0, device=loss.device)
            p = torch.tensor([1.0, 0.0, 0.0], device=loss.device)  # all shared
        else:
            # ---- Normal dual-modal loss ----
            Ll1_rgb = l1_loss(image_tensor_rgb, gt_image_tensor_rgb, keepdim=True)
            Ll1_rgb_items = Ll1_rgb.detach()
            Ll1_rgb = Ll1_rgb.mean()

            if opt.lambda_dssim > 0. and sampled_frame_no != None or (method == "by_error" and (iteration % 10 == 0) and opt.num_multiview_ssim==0):
                ssim_value_rgb, _ = ssim(image_tensor_rgb, gt_image_tensor_rgb)
                Lssim_rgb = (1 - ssim_value_rgb) / 2
                loss_rgb = Ll1_rgb + opt.lambda_dssim * Lssim_rgb
            else:
                loss_rgb = Ll1_rgb

            Ll1_thermal = l1_loss(image_tensor_thermal, gt_image_tensor_thermal, keepdim=True)
            Ll1_thermal = Ll1_thermal.mean()
            if opt.thermal_pose_gray_grad_only and scene.has_thermal_pose:
                thermal_pose_gray_loss = _thermal_gray_l1(image_tensor_thermal, gt_image_tensor_thermal)

            lambda_th = 1.0
            lambda_rgb = 1.0
            if iteration > 500:
                s = (loss_rgb.detach() + Ll1_thermal.detach())
                lambda_th  = (s / Ll1_thermal.detach())
                lambda_rgb = (s / loss_rgb.detach())
            loss_thermal = lambda_th * Ll1_thermal
            loss_rgb_w = lambda_rgb * loss_rgb
            loss = 0.5 * (loss_rgb_w + loss_thermal)

            p = s_soft.mean(dim=0)
            loss_prior = torch.tensor(0.0, device=loss.device)
            entropy = torch.tensor(0.0, device=loss.device)

            # Routing prior loss uses soft probabilities to avoid hard collapse.
            if routing_stage in {"B", "C"}:
                if routing_stage == "B":
                    p0 = torch.tensor([opt.modality_prior_b_shared, opt.modality_prior_b_rgb, opt.modality_prior_b_thermal], device=p.device)
                else:
                    t0 = opt.modality_stage_b_until
                    t1 = opt.modality_stage_c_until
                    alpha = (iteration - t0) / max(1, (t1 - t0))
                    alpha = float(max(0.0, min(1.0, alpha)))
                    p0_start = torch.tensor([opt.modality_prior_c_start_shared,
                                            opt.modality_prior_c_start_rgb,
                                            opt.modality_prior_c_start_thermal], device=p.device)
                    p0_end   = torch.tensor([opt.modality_prior_c_end_shared,
                                            opt.modality_prior_c_end_rgb,
                                            opt.modality_prior_c_end_thermal], device=p.device)
                    p0 = (1 - alpha) * p0_start + alpha * p0_end
                p = torch.clamp(p, min=1e-8)
                p0 = torch.clamp(p0, min=1e-8)
                loss_prior = torch.sum(p * torch.log(p / p0))
                loss = loss + opt.modality_prior_weight * loss_prior

                if opt.modality_entropy_weight > 0:
                    if routing_stage == "B":
                        entropy = -torch.mean(torch.sum(s_soft * torch.log(torch.clamp(s_soft, min=1e-8)), dim=-1))
                        loss = loss + opt.modality_entropy_weight * entropy
                    elif routing_stage == "C":
                        entropy = -torch.mean(torch.sum(s_soft * torch.log(torch.clamp(s_soft, min=1e-8)), dim=-1))
                        loss = loss + (0.1 * opt.modality_entropy_weight) * entropy
        intrinsic_prior = torch.tensor(0.0, device=loss.device)
        if opt.thermal_intrinsic_prior_weight > 0:
            intrinsic_prior = _thermal_intrinsic_prior()
            loss = loss + opt.thermal_intrinsic_prior_weight * intrinsic_prior
        temporal_prior = torch.tensor(0.0, device=loss.device)
        if scene.temporal_alignment_enabled:
            temporal_prior = (
                scene.temporal_offset_frames() / scene.temporal_offset_max_frames
            ).square()
            loss = loss + opt.temporal_offset_prior_weight * temporal_prior
        psnr_rgb = psnr(image_tensor_rgb, gt_image_tensor_rgb).mean().double()
        psnr_thermal = (torch.tensor(0.0, device="cuda") if opt.rgb_only_teacher
                        else psnr(image_tensor_thermal, gt_image_tensor_thermal).mean().double())
        
        del image_tensor_rgb, gt_image_tensor_rgb
        if not opt.rgb_only_teacher:
            del image_tensor_thermal, gt_image_tensor_thermal

        if tb_writer:
            tb_writer.add_scalar("loss/total", loss.item(), iteration)
            if not opt.thermal_only:
                tb_writer.add_scalar("loss/rgb", loss_rgb.item(), iteration)
            if not opt.rgb_only_teacher:
                tb_writer.add_scalar("loss/thermal", loss_thermal.item(), iteration)
            if opt.thermal_intrinsic_prior_weight > 0:
                tb_writer.add_scalar("thermal_intrinsic/prior", intrinsic_prior.item(), iteration)
            if scene.temporal_alignment_enabled:
                tb_writer.add_scalar(
                    "temporal_alignment/offset_frames",
                    scene.temporal_offset_frames().detach().item(), iteration)
                tb_writer.add_scalar(
                    "temporal_alignment/prior", temporal_prior.item(), iteration)
            if not opt.thermal_only:
                if opt.thermal_pose_gray_grad_only:
                    tb_writer.add_scalar("loss/thermal_pose_gray", thermal_pose_gray_loss.item(), iteration)
                tb_writer.add_scalar("psnr/rgb", psnr_rgb.item(), iteration)
            if not opt.rgb_only_teacher:
                tb_writer.add_scalar("psnr/thermal", psnr_thermal.item(), iteration)
            if not opt.thermal_only:
                tb_writer.add_scalar("routing/entropy", entropy.item(), iteration)
                tb_writer.add_scalar("routing/prior_kl", loss_prior.item(), iteration)
                tb_writer.add_scalar("routing/p_shared", p[0].item(), iteration)
                tb_writer.add_scalar("routing/p_rgb", p[1].item(), iteration)
                tb_writer.add_scalar("routing/p_thermal", p[2].item(), iteration)

            # Thermal pose logging (Camera-level params)
            if scene.has_thermal_pose:
                cam0 = scene.getTrainCameras()[0]
                dq_norm = cam0.thermal_delta_quaternion.norm().item()
                dt_norm = cam0.thermal_delta_translation.norm().item()
                tb_writer.add_scalar("thermal_pose/delta_quat_norm", dq_norm, iteration)
                tb_writer.add_scalar("thermal_pose/delta_trans_norm", dt_norm, iteration)
                # Log first camera thermal FoV
                if hasattr(cam0, 'learnable_tfovx'):
                    effective_fovx, effective_fovy = cam0.get_thermal_fovs()
                    tb_writer.add_scalar("thermal_intrinsic/tfovx", effective_fovx.item(), iteration)
                    tb_writer.add_scalar("thermal_intrinsic/tfovy", effective_fovy.item(), iteration)
                    focal_scale = math.tan(0.5 * cam0.TFoVx) / math.tan(0.5 * effective_fovx.item())
                    tb_writer.add_scalar("thermal_intrinsic/focal_scale", focal_scale, iteration)

        # for i in range(len(Ll1_items)):
        #     loss_list[cam_no_list[i], frame_no_list[i]] = Ll1_items[i].item()

        if opt.thermal_only:
            for i in range(len(Ll1_thermal_items)):
                loss_list[cam_no_list[i], frame_no_list[i]] = Ll1_thermal_items[i].item()
        else:
            for i in range(len(Ll1_rgb_items)):
                loss_list[cam_no_list[i], frame_no_list[i]] = Ll1_rgb_items[i].item()

        sample_names = [camera.image_name for camera in viewpoint_cams]

        # use l1 instead of opacity reset
        loss_opacity = torch.zeros((), device=loss.device)
        if opt.opacity_l1_coef_fine > 0.:
            loss_opacity = opt.opacity_l1_coef_fine * torch.sigmoid(
                gaussians._opacity.mean())
            if not torch.isfinite(loss_opacity):
                raise FloatingPointError(
                    f"Non-finite opacity regularizer at iteration {iteration}; "
                    f"cameras={sample_names}"
                )
            loss += loss_opacity

        # embedding reg using knn (https://github.com/JonathonLuiten/Dynamic3DGaussians)
        if prev_num_pts != gaussians._xyz.shape[0]:
            neighbor_sq_dist, neighbor_indices = o3d_knn(gaussians._xyz.detach().cpu().numpy(), 20)
            neighbor_weight = np.exp(-2000 * neighbor_sq_dist)
            neighbor_indices = torch.tensor(neighbor_indices).cuda().long().contiguous()
            neighbor_weight = torch.tensor(neighbor_weight).cuda().float().contiguous()
            prev_num_pts = gaussians._xyz.shape[0]
        
        # emb = gaussians._embedding[:,None,:].repeat(1,20,1)
        # emb_knn = gaussians._embedding[neighbor_indices]
        # loss += opt.reg_coef * weighted_l2_loss_v2(emb, emb_knn, neighbor_weight)
        loss_reg = weighted_l2_loss_v2(
            gaussians._embedding[:,None,:].repeat(1,20,1),
            gaussians._embedding[neighbor_indices],
            neighbor_weight)
        if not torch.isfinite(loss_reg):
            bad_embedding = int(
                (~torch.isfinite(gaussians._embedding)).sum().item())
            bad_xyz = int((~torch.isfinite(gaussians._xyz)).sum().item())
            bad_neighbor_weight = int(
                (~torch.isfinite(neighbor_weight)).sum().item())
            zero_neighbor_weight = int((neighbor_weight == 0).sum().item())
            raise FloatingPointError(
                f"Non-finite embedding regularizer at iteration {iteration}; "
                f"cameras={sample_names}; bad_embedding={bad_embedding}; "
                f"bad_xyz={bad_xyz}; bad_neighbor_weight={bad_neighbor_weight}; "
                f"zero_neighbor_weight={zero_neighbor_weight}"
            )
        loss += opt.reg_coef * loss_reg

        # smoothness reg on temporal embeddings
        loss_temporal_tv = torch.zeros((), device=loss.device)
        if opt.coef_tv_temporal_embedding > 0:
            weights = gaussians._deformation.weight
            N, C = weights.shape
            first_difference = weights[1:,:] - weights[N-1,:]
            second_difference = first_difference[1:,:] - first_difference[N-2,:]
            loss_temporal_tv = (
                opt.coef_tv_temporal_embedding
                * torch.square(second_difference).mean()
            )
            if not torch.isfinite(loss_temporal_tv):
                bad_weights = int((~torch.isfinite(weights)).sum().item())
                raise FloatingPointError(
                    f"Non-finite temporal TV at iteration {iteration}; "
                    f"cameras={sample_names}; bad_weights={bad_weights}"
                )
            loss += loss_temporal_tv

        if tb_writer:
            tb_writer.add_scalar("loss/opacity_l1", loss_opacity.item(), iteration)
            tb_writer.add_scalar("loss/embedding_reg", loss_reg.item(), iteration)
            tb_writer.add_scalar(
                "loss/temporal_tv", loss_temporal_tv.item(), iteration)

        need_modality_densify_grads = (
            (opt.thermal_only or opt.enable_modality_densify)
            and (opt.thermal_only or routing_stage in {"C", "D"})
            and iteration < opt.densify_until_iter
            and iteration > opt.densify_from_iter
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss at iteration {iteration}: {loss.detach().item()}"
            )

        if (v34_block_calibration and not fourarm and scene.has_thermal_pose
                and thermal_pose_params):
            v34_pose_grads = None
            if optimizer_phase == "calibration":
                v34_pose_grads = torch.autograd.grad(
                    v34_pose_loss, thermal_pose_params, allow_unused=False)
            else:
                loss.backward()
            for parameter in thermal_pose_params:
                parameter.grad = None
            if v34_pose_grads is not None:
                for parameter, gradient in zip(
                        thermal_pose_params, v34_pose_grads):
                    if not bool(torch.isfinite(gradient).all()):
                        raise FloatingPointError(
                            "Non-finite v34 structural pose gradient")
                    parameter.grad = gradient.detach().clone()
            if scene.temporal_alignment_enabled:
                scene.temporal_offset_raw.grad = None
                if scene.temporal_affine_clock_enabled:
                    scene.temporal_drift_raw.grad = None
            if iteration == opt.thermal_pose_start_iter or iteration % 500 == 0:
                print("V34_POSE_STRUCTURAL_STEP " + json.dumps({
                    "iteration": int(iteration),
                    "active": optimizer_phase == "calibration",
                    "loss": float(v34_pose_loss.detach().item()),
                    "mind": (None if v34_pose_components is None else float(
                        v34_pose_components["mind"].detach().item())),
                    "ngf": (None if v34_pose_components is None else float(
                        v34_pose_components["ngf"].detach().item())),
                    "pose_batch": v34_pose_batch_report,
                }, sort_keys=True))
        elif opt.thermal_pose_gray_grad_only and scene.has_thermal_pose and thermal_pose_params:
            if thermal_pose_gray_loss.requires_grad:
                thermal_pose_grads = torch.autograd.grad(
                    thermal_pose_gray_loss,
                    thermal_pose_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                loss.backward()
                for param, grad in zip(thermal_pose_params, thermal_pose_grads):
                    param.grad = None if grad is None else grad.detach().clone()
            else:
                loss.backward()
        else:
            loss.backward()

        audit_rgb_teacher = bool(
            opt.rgb_only_teacher
            and (iteration == 1 or iteration == final_iter or iteration % 1000 == 0)
        )
        if audit_rgb_teacher:
            leaked = []
            thermal_groups = {
                "thermal_dc", "thermal_rest", "thermal_opacity",
                "thermal_embedding", "logit_modality",
            }
            for group in gaussians.optimizer.param_groups:
                group_name = group.get("name", "?")
                if group_name not in thermal_groups:
                    continue
                if group["lr"] != 0:
                    leaked.append(f"optimizer_lr:{group_name}={group['lr']}")
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        if torch.count_nonzero(parameter.grad).item() != 0:
                            leaked.append(f"optimizer_grad:{group_name}")
            for name, parameter in gaussians._deformation.named_parameters():
                if "thermal" in name.lower():
                    if parameter.requires_grad:
                        leaked.append(f"deformation_requires_grad:{name}")
                    if parameter.grad is not None:
                        if torch.count_nonzero(parameter.grad).item() != 0:
                            leaked.append(f"deformation_grad:{name}")
            for cam_index, cam in enumerate(train_cams):
                for name in ("thermal_delta_quaternion", "thermal_delta_translation",
                             "learnable_tfovx", "learnable_tfovy"):
                    parameter = getattr(cam, name, None)
                    if parameter is not None and parameter.grad is not None:
                        if torch.count_nonzero(parameter.grad).item() != 0:
                            leaked.append(f"camera[{cam_index}].{name}")
            if leaked:
                raise RuntimeError(f"RGB-only teacher Thermal gradient leakage: {leaked}")
            print(f"[RGBTeacher] RGB_ONLY_GRAD_AUDIT_PASS iteration={iteration}")

        bad_gradient_groups = []
        gradient_max_groups = {}
        for group in gaussians.optimizer.param_groups:
            bad_count = 0
            finite_max = 0.0
            for parameter in group["params"]:
                if parameter.grad is not None:
                    finite = torch.isfinite(parameter.grad)
                    bad_count += int((~finite).sum().item())
                    if finite.any():
                        finite_max = max(
                            finite_max,
                            parameter.grad[finite].abs().max().item(),
                        )
            gradient_max_groups[group.get("name", "?")] = finite_max
            if bad_count:
                bad_gradient_groups.append(f"{group.get('name', '?')}:{bad_count}")
        if bad_gradient_groups:
            raise FloatingPointError(
                f"Non-finite Gaussian gradients at iteration {iteration}; "
                f"cameras={sample_names}; groups={','.join(bad_gradient_groups)}; "
                f"finite_absmax={gradient_max_groups}"
            )

        if tb_writer and scene.has_thermal_pose:
            cam0 = scene.getTrainCameras()[0]
            if cam0.learnable_tfovx.grad is not None:
                tb_writer.add_scalar(
                    "thermal_intrinsic/grad_tfovx",
                    cam0.learnable_tfovx.grad.detach().abs().item(),
                    iteration,
                )
            if cam0.learnable_tfovy.grad is not None:
                tb_writer.add_scalar(
                    "thermal_intrinsic/grad_tfovy",
                    cam0.learnable_tfovy.grad.detach().abs().item(),
                    iteration,
                )
        
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor_rgb_list[0])
        viewspace_grad_rgb = None
        viewspace_grad_th = None
        for viewspace_point_tensor_rgb in viewspace_point_tensor_rgb_list:
            if viewspace_point_tensor_rgb.grad is not None:
                viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_rgb.grad
        if need_modality_densify_grads:
            if opt.thermal_only:
                viewspace_grad_th = torch.zeros_like(viewspace_point_tensor_th_list[0])
                for viewspace_point_tensor_th in viewspace_point_tensor_th_list:
                    if viewspace_point_tensor_th.grad is not None:
                        viewspace_grad_th += viewspace_point_tensor_th.grad
            else:
                viewspace_grad_rgb = torch.zeros_like(viewspace_point_tensor_rgb_list[0])
                viewspace_grad_th = torch.zeros_like(viewspace_point_tensor_th_list[0])
                for viewspace_point_tensor_rgb, viewspace_point_tensor_th in zip(
                    viewspace_point_tensor_rgb_list, viewspace_point_tensor_th_list
                ):
                    if viewspace_point_tensor_rgb.grad is not None:
                        viewspace_grad_rgb += viewspace_point_tensor_rgb.grad
                    if viewspace_point_tensor_th.grad is not None:
                        viewspace_grad_th += viewspace_point_tensor_th.grad
                rgb_grad_scale = 2.0 / (lambda_rgb.detach() if torch.is_tensor(lambda_rgb) else lambda_rgb)
                viewspace_grad_rgb *= rgb_grad_scale
                viewspace_grad_th *= 2.0

        iter_end.record()

        if iteration in saving_iterations:
            elapsed_time = time()
            
            total_time_seconds = elapsed_time - start_time
            hours, remainder = divmod(total_time_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            with open(os.path.join(args.model_path, 'training_time.txt'), 'a') as file:
                file.write(f'Iteration {iteration}: {total_time_seconds} seconds ... {int(hours)}h {int(minutes)}m {seconds}sec  points: {gaussians._xyz.shape[0]}\n')

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            # ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            if opt.thermal_only:
                ema_psnr_for_log = 0.4 * psnr_thermal + 0.6 * ema_psnr_for_log
            else:
                ema_psnr_for_log = 0.4 * psnr_rgb + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                # Line 1: tqdm bar — core metrics
                if opt.thermal_only:
                    progress_bar.set_postfix({
                        "Loss": f"{ema_loss_for_log:.{4}f}",
                        "th": f"{loss_thermal:.{3}f}",
                        "P_th": f"{psnr_thermal:.1f}",
                        "pts": f"{total_point}",
                    })
                elif opt.rgb_only_teacher:
                    progress_bar.set_postfix({
                        "Loss": f"{ema_loss_for_log:.{4}f}",
                        "rgb": f"{loss_rgb:.{3}f}",
                        "P_rgb": f"{psnr_rgb:.1f}",
                        "pts": f"{total_point}",
                    })
                else:
                    progress_bar.set_postfix({
                        "Loss": f"{ema_loss_for_log:.{4}f}",
                        "rgb": f"{loss_rgb:.{3}f}",
                    "th": f"{loss_thermal:.{3}f}",
                    "P_rgb": f"{psnr_rgb:.1f}",
                    "P_th": f"{psnr_thermal:.1f}",
                    "pts": f"{total_point}",
                })
                # Line 2: tqdm.write — thermal pose & intrinsics
                if iteration % 50 == 0 and not opt.rgb_only_teacher:
                    extra = []
                    if scene.has_thermal_pose:
                        cam0 = scene.getTrainCameras()[0]
                        if hasattr(cam0, 'thermal_delta_quaternion'):
                            dq = cam0.thermal_delta_quaternion.norm().item()
                            dt = cam0.thermal_delta_translation.norm().item()
                            extra.append(f"dQ={dq:.6f} dT={dt:.6f}")
                    ref_cam = scene.getTrainCameras()[0]
                    if hasattr(ref_cam, 'learnable_tfovx'):
                        effective_fovx, effective_fovy = ref_cam.get_thermal_fovs()
                        extra.append(f"tFovX={effective_fovx.item():.6f} tFovY={effective_fovy.item():.6f}")
                    if extra:
                        tqdm.write("  " + "  |  ".join(extra))
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
 
            if (iteration in saving_iterations and not full_scene_steps):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            timer.start()
            # Densification
            if iteration < opt.densify_until_iter :
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                # In thermal_only mode, skip unified densification stats (modality-aware fills it)
                if not opt.thermal_only:
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter_rgb)

                opacity_threshold = opt.opacity_threshold_fine_init - iteration*(opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)/(opt.densify_until_iter)  
                densify_threshold = opt.densify_grad_threshold_fine_init - iteration*(opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)/(opt.densify_until_iter )  
                grad_rgb_for_densify = viewspace_grad_rgb.detach() if viewspace_grad_rgb is not None else None
                grad_th_for_densify = viewspace_grad_th.detach() if viewspace_grad_th is not None else None
                gaussians.add_modality_densification_stats(
                    grad_rgb_for_densify,
                    grad_th_for_densify,
                    visibility_filter_rgb,
                    visibility_filter_th,
                    thermal_only=opt.thermal_only,
                )

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 :
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(
                        densify_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                        routing_stage=routing_stage,
                        enable_modality_densify=opt.enable_modality_densify or opt.thermal_only,
                        thermal_only=opt.thermal_only,
                    )
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    gaussians.prune(
                        densify_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                        routing_stage=routing_stage,
                        enable_modality_densify=opt.enable_modality_densify,
                    )

                    if opt.reset_opacity_ratio > 0 and iteration % opt.pruning_interval == 0:
                        gaussians.reset_opacity(opt.reset_opacity_ratio)

            # Optimizer step
            run_optimizer_block = fullscene_schedule_v1.should_run_optimizer_block(
                iteration, opt.iterations, full_scene_steps)
            if run_optimizer_block:
                if step_scene_optimizer:
                    gaussians.optimizer.step()
                    scene_optimizer_step_count += 1
                    scene_optimizer_last_step_iteration = iteration
                bad_parameter_groups = []
                bad_optimizer_states = []
                for group in gaussians.optimizer.param_groups:
                    bad_count = sum(
                        int((~torch.isfinite(parameter)).sum().item())
                        for parameter in group["params"]
                    )
                    if bad_count:
                        bad_parameter_groups.append(
                            f"{group.get('name', '?')}:{bad_count}")
                    state_bad_count = 0
                    for parameter in group["params"]:
                        for value in gaussians.optimizer.state.get(parameter, {}).values():
                            if torch.is_tensor(value):
                                state_bad_count += int(
                                    (~torch.isfinite(value)).sum().item())
                    if state_bad_count:
                        bad_optimizer_states.append(
                            f"{group.get('name', '?')}:{state_bad_count}")
                if bad_parameter_groups or bad_optimizer_states:
                    raise FloatingPointError(
                        f"Non-finite Gaussian optimizer result "
                        f"at iteration {iteration}; cameras={sample_names}; "
                        f"parameters={','.join(bad_parameter_groups)}; "
                        f"states={','.join(bad_optimizer_states)}; "
                        f"grad_absmax={gradient_max_groups}"
                    )
                gaussians.optimizer.zero_grad(set_to_none = True)

                # Thermal pose optimizers (Self-Cali-GS style: separate Adam per param type)
                if scene.has_thermal_pose:
                    train_thermal_pose = (
                        iteration >= opt.thermal_pose_start_iter
                        and step_calibration_optimizers
                        and not (
                            opt.thermal_pose_freeze_after >= 0
                            and iteration > opt.thermal_pose_freeze_after
                        )
                    )
                    if train_thermal_pose:
                        scene.optimizer_thermal_rotation.step()
                        scene.optimizer_thermal_translation.step()
                        if v34_block_calibration:
                            scene.clamp_thermal_pose(
                                max_rotation_degrees=5.0,
                                max_translation_fraction=0.1)
                        scene.scheduler_thermal_rotation.step()
                        scene.scheduler_thermal_translation.step()
                    if iteration == opt.thermal_pose_start_iter:
                        print(f"[ThermalPose] active from iter {opt.thermal_pose_start_iter}")
                    if (opt.thermal_pose_freeze_after >= 0
                            and iteration == opt.thermal_pose_freeze_after + 1):
                        print(f"[ThermalPose] frozen after iter {opt.thermal_pose_freeze_after}")
                    scene.optimizer_thermal_rotation.zero_grad(set_to_none=True)
                    scene.optimizer_thermal_translation.zero_grad(set_to_none=True)

                    intrinsic_freeze_after = (
                        opt.thermal_intrinsic_freeze_after
                        if opt.thermal_intrinsic_freeze_after >= 0
                        else opt.thermal_pose_freeze_after
                    )
                    train_thermal_intrinsic = (
                        opt.thermal_intrinsic_lr > 0
                        and iteration >= opt.thermal_intrinsic_start_iter
                        and step_calibration_optimizers
                        and not (
                            intrinsic_freeze_after >= 0
                            and iteration > intrinsic_freeze_after
                        )
                    )
                    if train_thermal_intrinsic:
                        scene.optimizer_thermal_fovx.step()
                        scene.scheduler_thermal_fovx.step()
                        if scene.optimizer_thermal_fovy is not None:
                            scene.optimizer_thermal_fovy.step()
                            scene.scheduler_thermal_fovy.step()
                        scene.clamp_thermal_intrinsics()
                    if (opt.thermal_intrinsic_lr > 0
                            and iteration == opt.thermal_intrinsic_start_iter):
                        print(f"[ThermalIntrinsic] active from iter {opt.thermal_intrinsic_start_iter}")
                    if (opt.thermal_intrinsic_lr > 0
                            and intrinsic_freeze_after >= 0
                            and iteration == intrinsic_freeze_after + 1):
                        print(f"[ThermalIntrinsic] frozen after iter {intrinsic_freeze_after}")
                    scene.optimizer_thermal_fovx.zero_grad(set_to_none=True)
                    if scene.optimizer_thermal_fovy is not None:
                        scene.optimizer_thermal_fovy.zero_grad(set_to_none=True)

                if scene.temporal_alignment_enabled:
                    train_temporal_offset = (
                        iteration >= opt.temporal_offset_start_iter
                        and step_calibration_optimizers
                        and not v34_block_calibration
                        and not (
                            opt.temporal_offset_freeze_after >= 0
                            and iteration > opt.temporal_offset_freeze_after
                        )
                    )
                    offset_before = float(
                        scene.temporal_offset_frames().detach().item())
                    raw_gradient = scene.temporal_offset_raw.grad
                    if train_temporal_offset:
                        if raw_gradient is None:
                            raise RuntimeError(
                                f"Temporal raw gradient missing at iteration {iteration}")
                        if not bool(torch.isfinite(raw_gradient).all()):
                            raise FloatingPointError(
                                f"Temporal raw gradient is non-finite at iteration {iteration}")
                    if train_temporal_offset:
                        scene.optimizer_temporal_offset.step()
                    offset_after = float(
                        scene.temporal_offset_frames().detach().item())
                    if iteration == opt.temporal_offset_start_iter:
                        print(
                            f"[TemporalAlignment] active from iter "
                            f"{opt.temporal_offset_start_iter}"
                        )
                    if (opt.temporal_offset_freeze_after >= 0
                            and iteration == opt.temporal_offset_freeze_after + 1):
                        print(
                            "[TemporalAlignment] frozen after iter "
                            f"{opt.temporal_offset_freeze_after}; "
                            f"offset_frames={scene.temporal_offset_frames().detach().item():.6f}"
                        )
                    log_temporal_step = (
                        iteration == 1
                        or iteration == final_iter
                        or (final_iter <= 500 and iteration % 10 == 0)
                        or (final_iter > 500 and iteration % 500 == 0)
                    )
                    if log_temporal_step:
                        print(
                            "STAGE2_TEMPORAL_STEP " + json.dumps({
                                "iteration": iteration,
                                "loss": float(loss.detach().item()),
                                "offset_after": offset_after,
                                "offset_before": offset_before,
                                "raw_gradient": (
                                    None if raw_gradient is None
                                    else float(raw_gradient.detach().item())),
                                "trainable": train_temporal_offset,
                            }, sort_keys=True)
                        )
                    scene.optimizer_temporal_offset.zero_grad(set_to_none=True)

                if (calibration_reconstruction_alternation
                        and (iteration == 1
                             or iteration == calibration_reconstruction_start_iter
                             or (iteration >= calibration_reconstruction_start_iter
                                 and (iteration - calibration_reconstruction_start_iter)
                                 % calibration_reconstruction_phase_length == 0))):
                    print("STAGE2_OPTIMIZER_PHASE " + json.dumps({
                        "iteration": iteration,
                        "phase": optimizer_phase,
                        "scene_step": step_scene_optimizer,
                        "thermal_pose_step": bool(
                            scene.has_thermal_pose
                            and iteration >= opt.thermal_pose_start_iter
                            and step_calibration_optimizers),
                        "temporal_step": bool(
                            scene.temporal_alignment_enabled
                            and iteration >= opt.temporal_offset_start_iter
                            and step_calibration_optimizers),
                    }, sort_keys=True))

            if iteration in saving_iterations and full_scene_steps:
                print("\n[ITER {}] Saving Gaussians after Scene step {}".format(
                    iteration, scene_optimizer_step_count))
                scene.save(iteration)
                scene_save_step_counts[str(iteration)] = (
                    scene_optimizer_step_count)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                checkpoint_step_counts[str(iteration)] = (
                    scene_optimizer_step_count)

    optimizer_update_counts = {
        "clock_stage2_updates": clock_stage2_update_count,
        "gaussian_optimizer_steps": scene_optimizer_step_count,
        "last_gaussian_step_iteration": scene_optimizer_last_step_iteration,
        "optimizer_phase_iterations": optimizer_phase_counts,
        "scene_save_step_counts": scene_save_step_counts,
        "checkpoint_step_counts": checkpoint_step_counts,
        "target_gaussian_optimizer_steps": scene_optimizer_target_steps,
    }
    print("FULL_SCENE_OPTIMIZER_COUNTS " + json.dumps(
        optimizer_update_counts, sort_keys=True))
    if (full_scene_steps
            and scene_optimizer_step_count != scene_optimizer_target_steps):
        raise RuntimeError(
            "Gaussian optimizer-step budget mismatch: "
            f"actual={scene_optimizer_step_count}, "
            f"target={scene_optimizer_target_steps}")
    return optimizer_update_counts

def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, expname):
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    teacher_files = {}
    teacher_hashes = {}
    temporal_bootstrap = None
    internal_clock_learning = None
    teacher_mode = bool(opt.rgb_only_teacher)
    fourarm = os.environ.get("ED3DGS_R25_FOURARM", "")
    valid_fourarms = {"baseline", "time_only", "pose_only", "full"}
    if fourarm and fourarm not in valid_fourarms:
        raise RuntimeError(f"Invalid ED3DGS_R25_FOURARM: {fourarm!r}")
    matched_arm = os.environ.get("ED3DGS_R25_MATCHED_ARM", "")
    matched_run = bool(matched_arm)
    if matched_run and matched_arm not in {
            "shifted_standard", "shifted_v33_clock", "shifted_r25_clock"}:
        raise RuntimeError(f"Invalid matched R25 arm: {matched_arm!r}")
    if (os.environ.get("ED3DGS_INTERNAL_CLOCK_V30") == "1"
            or os.environ.get("ED3DGS_INTERNAL_CLOCK_V34") == "1"):
        raise RuntimeError(
            "This release contains only the GeoFlowSync-GS clock")
    v34_run = False
    geoflow_run = os.environ.get("ED3DGS_GEOFLOW_SOFTVOLUME_V1") == "1"
    if v34_run and geoflow_run:
        raise RuntimeError("MIND and GeoFlow clocks are mutually exclusive")
    if teacher_mode:
        if fourarm or matched_run or v34_run or geoflow_run:
            raise RuntimeError(
                "RGB Teacher training forbids every Stage2 arm and clock")
        v30_arm = "rgb_teacher"
    elif fourarm:
        if matched_run:
            raise RuntimeError("Four-arm protocol forbids legacy matched-arm tags")
        v30_arm = fourarm
        expected_clock = fourarm in {"time_only", "full"}
        if (v34_run or geoflow_run) != expected_clock:
            raise RuntimeError("Four-arm clock implementation disagrees with arm")
        if geoflow_run and fourarm != "full":
            raise RuntimeError("GeoFlow matched release is full-arm only")
    elif matched_run:
        v30_arm = matched_arm
        if v34_run != (matched_arm == "shifted_r25_clock"):
            raise RuntimeError("Matched R25 arm and clock implementation disagree")
    elif v34_run:
        v30_arm = os.environ.get("ED3DGS_V34_RUN_TAG", "")
        if not v30_arm or any(word in v30_arm.lower() for word in (
                "truth", "candidate", "bootstrap")):
            raise RuntimeError("Invalid v34 run tag")
    else:
        v30_arm = os.environ.get("ED3DGS_V33_ARM", "")
        if v30_arm not in {
                "shifted_standard", "shifted_pose_only", "shifted_full"}:
            raise RuntimeError(f"Invalid ED3DGS_V33_ARM: {v30_arm!r}")
    synthetic_shift = int(os.environ.get("ED3DGS_THERMAL_FRAME_SHIFT", "0"))
    synthetic_endpoint_drift = float(os.environ.get(
        "ED3DGS_THERMAL_ENDPOINT_DRIFT_V34", "0"))
    if teacher_mode and synthetic_shift != 0:
        raise RuntimeError("RGB Teacher training forbids a Thermal frame shift")
    if (fourarm and synthetic_shift != 8):
        raise RuntimeError("R25 four-arm experiment is locked to +8 frames")
    if (matched_run and synthetic_shift != 8):
        raise RuntimeError("Matched R25 experiment is locked to +8 frames")
    if (not teacher_mode and not matched_run and not v34_run
            and synthetic_shift != 8):
        raise RuntimeError(
            "v33 is locked to the Covers +8-frame synthetic stress test")
    if (v34_run and synthetic_shift not in {
            -20, -16, -12, -8, -4, 0, 4, 8, 12, 16, 20}):
        raise RuntimeError("v34 shift is outside the locked Gate matrix")
    affine_requested = os.environ.get("ED3DGS_V34_AFFINE_CLOCK", "0") == "1"
    if synthetic_endpoint_drift != 0.0 and not affine_requested:
        raise RuntimeError("Synthetic endpoint drift requires affine clock")
    timer = Timer()
    scene = Scene(
        dataset, gaussians, shuffle=dataset.shuffle, loader=dataset.loader,
        duration=hyper.total_num_frames, opt=opt, load_test_cameras=False)
    pose_perturbation_report = None
    if os.environ.get("ED3DGS_V34_JOINT_POSE_PERTURB", "0") == "1":
        if not v34_run or not scene.has_thermal_pose:
            raise RuntimeError("Joint pose perturbation requires v34 Thermal pose")
        by_side = {}
        for camera in scene.getTrainCameras():
            side, _ = scene._camera_state_side_frame(camera)
            if side in {"left", "right"} and side not in by_side:
                by_side[side] = camera
        if set(by_side) != {"left", "right"}:
            raise RuntimeError("Joint pose perturbation lacks both camera sides")
        pose_perturbation_report = {}
        for side, camera in by_side.items():
            pose_math_v34.set_locked_joint_gate_perturbation_(
                camera.thermal_delta_quaternion,
                camera.thermal_delta_translation, side, scene.cameras_extent)
            rotation, translation_fraction = pose_math_v34.residual_sizes(
                camera.thermal_delta_quaternion,
                camera.thermal_delta_translation, scene.cameras_extent)
            pose_perturbation_report[side] = {
                "rotation_degrees": rotation,
                "translation_fraction_of_extent": translation_fraction,
            }
        print("V34_JOINT_POSE_PERTURBATION " + json.dumps(
            pose_perturbation_report, sort_keys=True))
    if teacher_mode:
        expected_temporal = False
        expected_pose = False
    elif fourarm:
        expected_temporal = fourarm in {"time_only", "full"}
        expected_pose = fourarm in {"pose_only", "full"}
    elif matched_run:
        expected_temporal = matched_arm != "shifted_standard"
        expected_pose = False
    else:
        expected_temporal = True if v34_run else v30_arm == "shifted_full"
        expected_pose = True if v34_run else v30_arm in {
            "shifted_pose_only", "shifted_full"}
    if scene.temporal_alignment_enabled != expected_temporal:
        raise RuntimeError(
            f"v33 arm {v30_arm} temporal configuration is inconsistent")
    if scene.has_thermal_pose != expected_pose:
        raise RuntimeError(
            f"v33 arm {v30_arm} Thermal pose configuration is inconsistent")
    if os.environ.get("ED3DGS_STRICT_COMMON_SUPPORT_V33") == "1":
        all_train_cameras = list(scene.getTrainCameras())
        frames_by_side = {"left": set(), "right": set()}
        for camera in all_train_cameras:
            side, frame = scene._camera_state_side_frame(camera)
            if side in frames_by_side and frame is not None:
                frames_by_side[side].add(int(frame))
        support_bound = scene.temporal_offset_max_frames
        if getattr(scene, "temporal_affine_clock_enabled", False):
            support_bound += scene.temporal_drift_max_endpoint_frames
        bound = int(support_bound)
        if float(bound) != support_bound:
            raise ValueError("Strict Stage2 support requires an integer offset bound")
        common_train_cameras = []
        for camera in all_train_cameras:
            side, frame = scene._camera_state_side_frame(camera)
            if side not in frames_by_side or frame is None:
                continue
            frame = int(frame)
            side_frames = frames_by_side[side]
            if (frame - bound in side_frames
                    and frame + bound in side_frames
                    and (geoflow_run
                         or int(camera.thermal_frame_shift) == synthetic_shift)):
                common_train_cameras.append(camera)
        scene.stage2_training_cameras = common_train_cameras
        print("STAGE2_COMMON_SUPPORT " + json.dumps({
            "all_trajectory_camera_count": len(all_train_cameras),
            "bound_frames": bound,
            "selected_training_camera_count": len(common_train_cameras),
            "trajectory_knots_left": len(frames_by_side["left"]),
            "trajectory_knots_right": len(frames_by_side["right"]),
        }, sort_keys=True))
    teacher_root = str(getattr(dataset, "stage2_teacher_model_path", "") or "")
    if teacher_root:
        if checkpoint:
            raise ValueError(
                "Stage2 teacher initialization cannot be combined with start_checkpoint")
        if opt.rgb_only_teacher:
            raise ValueError("Stage2 teacher initialization requires RGB-T training mode")
        teacher_iteration = int(getattr(dataset, "stage2_teacher_iteration", -1))
        if teacher_iteration <= 0:
            raise ValueError("stage2_teacher_iteration must be positive")
        teacher_dir = os.path.join(
            teacher_root, "point_cloud", f"iteration_{teacher_iteration}")
        teacher_files = {
            "point_cloud.ply": os.path.join(teacher_dir, "point_cloud.ply"),
            "deformation.pth": os.path.join(teacher_dir, "deformation.pth"),
        }
        for name, path in teacher_files.items():
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing Stage2 teacher {name}: {path}")
        for marker in ("RUN_COMPLETE", "RGB_TEACHER_COMPLETE"):
            marker_path = os.path.join(teacher_root, marker)
            if not os.path.isfile(marker_path):
                raise FileNotFoundError(f"Missing Stage2 teacher marker: {marker_path}")

        def file_sha256(path):
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()

        teacher_hashes = {
            name: file_sha256(path) for name, path in teacher_files.items()}
        gaussians.load_ply(teacher_files["point_cloud.ply"])
        gaussians.load_model(teacher_dir)
        init_report = {
            "schema": "covers_stage2_teacher_init_v1",
            "teacher_model_path": os.path.abspath(teacher_root),
            "teacher_iteration": teacher_iteration,
            "teacher_hashes": teacher_hashes,
            "thermal_camera_state_loaded": False,
            "gaussian_count": int(gaussians.get_xyz.shape[0]),
        }
        with open(os.path.join(dataset.model_path, "stage2_teacher_init.json"), "w") as handle:
            json.dump(init_report, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print("STAGE2_TEACHER_INIT " + json.dumps(init_report, sort_keys=True))

        bootstrap_path = str(getattr(
            dataset, "stage2_temporal_bootstrap_report", "") or "")
        if ((os.environ.get("ED3DGS_INTERNAL_CLOCK_V30") == "1"
                or os.environ.get("ED3DGS_INTERNAL_CLOCK_V34") == "1")
                and bootstrap_path):
            raise RuntimeError(
                "v33 forbids every external temporal bootstrap path")
        if bootstrap_path:
            if not os.path.isfile(bootstrap_path):
                raise FileNotFoundError(
                    f"Missing Stage2 temporal bootstrap report: {bootstrap_path}")
            expected_bootstrap_hash = str(getattr(
                dataset, "stage2_temporal_bootstrap_sha256", "") or "")
            actual_bootstrap_hash = file_sha256(bootstrap_path)
            if not expected_bootstrap_hash or actual_bootstrap_hash != expected_bootstrap_hash:
                raise RuntimeError(
                    "Stage2 temporal bootstrap report hash does not match the "
                    "preregistered artifact")
            bootstrap_tag = os.path.splitext(os.path.basename(bootstrap_path))[0]
            bootstrap_root = os.path.dirname(os.path.dirname(bootstrap_path))
            bootstrap_marker = os.path.join(
                bootstrap_root, "outputs", bootstrap_tag, "RUN_COMPLETE")
            if not os.path.isfile(bootstrap_marker):
                raise FileNotFoundError(
                    f"Missing Stage2 temporal bootstrap marker: {bootstrap_marker}")
            with open(bootstrap_path, "r") as handle:
                bootstrap_report = json.load(handle)
            allowed_bootstrap_schemas = {
                "covers_mind_c1_detrended_shared_recovery_v20",
                "covers_mind_c1_detrended_shared_recovery_v24",
            }
            if bootstrap_report.get("schema") not in allowed_bootstrap_schemas:
                raise RuntimeError(
                    f"Invalid Stage2 temporal bootstrap schema: {bootstrap_report.get('schema')!r}")
            required_bootstrap_values = {
                "scene": "Covers",
                "per_scene_optimization": True,
                "shared_scene_clock_across_cameras": True,
                "each_arm_restarts_from_raw_zero": True,
                "candidate_enumeration_in_optimizer": False,
                "external_data_loaded": False,
                "formal_test_cameras_constructed": False,
            }
            for key, expected in required_bootstrap_values.items():
                if bootstrap_report.get(key) != expected:
                    raise RuntimeError(
                        f"Invalid Stage2 temporal bootstrap field {key}: "
                        f"{bootstrap_report.get(key)!r}")
            bootstrap_teacher_hashes = bootstrap_report.get("teacher_hashes", {})
            if any(bootstrap_teacher_hashes.get(name) != digest
                   for name, digest in teacher_hashes.items()):
                raise RuntimeError(
                    "Stage2 temporal bootstrap and RGB teacher hashes differ")
            matching_arms = [
                arm for arm in bootstrap_report.get("recoveries", [])
                if int(arm.get("truth_shift_frames", 10**9)) == synthetic_shift]
            if len(matching_arms) != 1:
                raise RuntimeError(
                    "Stage2 temporal bootstrap must contain exactly one arm for "
                    f"declared shift {synthetic_shift}")
            selected_arm = matching_arms[0]
            bootstrap_offset = float(
                selected_arm.get("recovered_delta_frames", float("nan")))
            bootstrap_raw = float(selected_arm.get("final_raw", float("nan")))
            forced_offset = float(getattr(
                opt, "temporal_offset_force_frames", float("nan")))
            if (float(selected_arm.get("initial_raw", float("nan"))) != 0.0
                    or not math.isfinite(bootstrap_offset)
                    or not math.isfinite(bootstrap_raw)
                    or abs(bootstrap_offset - synthetic_shift) > 2.0
                    or abs(bootstrap_offset - forced_offset) > 1e-6):
                raise RuntimeError(
                    "Stage2 temporal bootstrap recovery is invalid")
            temporal_bootstrap = {
                "arm": selected_arm.get("arm"),
                "initial_raw": 0.0,
                "recovered_offset_frames": bootstrap_offset,
                "recovered_raw": bootstrap_raw,
                "report_path": os.path.abspath(bootstrap_path),
                "report_sha256": actual_bootstrap_hash,
                "strict_gate_pass": bool(bootstrap_report.get("gate_pass", False)),
                "truth_shift_frames": synthetic_shift,
            }
            print("STAGE2_TEMPORAL_BOOTSTRAP " + json.dumps(
                temporal_bootstrap, sort_keys=True))

    if scene.temporal_alignment_enabled:
        if not teacher_root:
            raise RuntimeError(
                "Stage2 temporal joint training requires an external RGB teacher")
        train_cameras = getattr(
            scene, "stage2_training_cameras", scene.getTrainCameras())
        if not train_cameras:
            raise RuntimeError("Stage2 temporal training has no cameras")
        side_counts = {"left": 0, "right": 0}
        for camera in train_cameras:
            side, _ = scene._camera_state_side_frame(camera)
            if side not in side_counts:
                raise RuntimeError(f"Stage2 camera side is invalid: {camera.image_name}")
            side_counts[side] += 1
        if (side_counts["left"] != side_counts["right"]
                or side_counts["left"] < 100):
            raise RuntimeError(
                f"Stage2 framewise common support is insufficient/unbalanced: {side_counts}")
        shifts = {int(camera.thermal_frame_shift) for camera in train_cameras}
        if shifts != {synthetic_shift}:
            raise RuntimeError(
                f"Stage2 observation shift mismatch: declared={synthetic_shift}, observed={shifts}")
        if not all(getattr(camera, "temporal_strict_common_support", False)
                   for camera in train_cameras):
            raise RuntimeError("Stage2 temporal cameras must use strict common support")
        initial_raw = float(scene.temporal_offset_raw.detach().item())
        initial_offset = float(scene.temporal_offset_frames().detach().item())
        initial_drift_raw = float(scene.temporal_drift_raw.detach().item())
        if temporal_bootstrap is None:
            if (initial_raw != 0.0 or initial_offset != 0.0
                    or initial_drift_raw != 0.0):
                raise RuntimeError(
                    "Stage2 temporal raw parameters must start exactly at zero")
        elif abs(initial_offset - temporal_bootstrap["recovered_offset_frames"]) > 1e-5:
            raise RuntimeError(
                "Stage2 temporal state does not match the audited bootstrap")
        integer_pose_error = 0.0
        zero_raw = torch.zeros_like(scene.temporal_offset_raw)
        for camera in train_cameras:
            pose_min = float(camera.temporal_pose_frames[0].detach().item())
            pose_max = float(camera.temporal_pose_frames[-1].detach().item())
            frame = float(camera.frame_no)
            full_clock_bound = scene.temporal_offset_max_frames + (
                scene.temporal_drift_max_endpoint_frames
                if scene.temporal_affine_clock_enabled else 0.0)
            if (frame - full_clock_bound < pose_min
                    or frame + full_clock_bound > pose_max):
                raise RuntimeError(
                    f"Stage2 pose track does not cover full clock domain: {camera.image_name}")
            camera.nctc_temporal_offset_raw_override = zero_raw
            try:
                error = float(torch.max(torch.abs(
                    camera.get_temporal_rgb_world_view_transform()
                    - camera.world_view_transform)).detach().item())
            finally:
                del camera.nctc_temporal_offset_raw_override
            integer_pose_error = max(integer_pose_error, error)
        if integer_pose_error != 0.0:
            raise RuntimeError(
                f"Stage2 C1 integer pose mismatch: {integer_pose_error}")
        print("STAGE2_TEMPORAL_CONTRACT " + json.dumps({
            "candidate_enumeration": False,
            "c1_integer_pose_max_abs_error": integer_pose_error,
            "common_support_camera_count": len(train_cameras),
            "delta_formula": (
                f"{scene.temporal_offset_max_frames:g}*tanh(raw_offset)"
                + (f"+{scene.temporal_drift_max_endpoint_frames:g}*"
                   "tanh(raw_drift)*u(t)"
                   if scene.temporal_affine_clock_enabled else "")),
            "initial_offset_frames": initial_offset,
            "initial_raw": initial_raw,
            "initial_drift_raw": initial_drift_raw,
            "per_scene": True,
            "scene": "Covers",
            "observed_dataset_frame_shift": synthetic_shift,
            "observed_endpoint_drift_frames": synthetic_endpoint_drift,
            "temporal_bootstrap": temporal_bootstrap,
            "training_cameras_by_side": side_counts,
        }, sort_keys=True))
        if not geoflow_run:
            raise RuntimeError(
                "GeoFlowSync-GS is the required in-process clock")
        if temporal_bootstrap is not None:
            raise RuntimeError("Internal clock learning forbids bootstrap")
        clock_module = geoflow_softvolume_stage_v1
        internal_clock_learning = clock_module.learn_in_process(
            scene, gaussians, dataset, pipe, hyper, teacher_iteration)
        if (id(scene.temporal_offset_raw)
                != internal_clock_learning["raw_object_id"]
                or id(scene.optimizer_temporal_offset)
                != internal_clock_learning["optimizer_object_id"]):
            raise RuntimeError("Clock stage replaced the learned raw or optimizer")
        if (scene.temporal_affine_clock_enabled
                and id(scene.temporal_drift_raw)
                != internal_clock_learning["drift_raw_object_id"]):
            raise RuntimeError("Clock stage replaced the learned drift raw")
        configure_blind_reconstruction_support(scene, internal_clock_learning)
        training_renderer_clock_gate_v1.run(
            scene, gaussians, dataset, pipe, hyper, internal_clock_learning,
            render)
    timer.start()
    
    start_time = time()
    optimizer_update_counts = scene_reconstruction(
        dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
        checkpoint_iterations, checkpoint, debug_from,
        gaussians, scene, tb_writer, opt.iterations, timer, start_time)
    if teacher_mode:
        result = {
            "schema": "covers_rgb_teacher_training_result_v1",
            "scene": "Covers",
            "per_scene": True,
            "iterations": int(opt.iterations),
            "rgb_only_teacher": True,
            "formal_test_cameras_constructed": False,
            "thermal_pose_enabled": False,
            "temporal_alignment_enabled": False,
            "optimizer_update_counts": optimizer_update_counts,
        }
        with open(os.path.join(
                dataset.model_path, "rgb_teacher_training_result.json"), "w") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print("RGB_TEACHER_TRAINING_RESULT " + json.dumps(
            result, sort_keys=True))
    elif scene.temporal_alignment_enabled:
        teacher_hashes_after = {
            name: file_sha256(path) for name, path in teacher_files.items()}
        if teacher_hashes_after != teacher_hashes:
            raise RuntimeError("Stage2 training modified the frozen RGB teacher")
        result_schema = (
            "covers_geoflowsync_matched_result_v1" if geoflow_run else
            (("covers_r25_fourarm_dualsupport_result_v1"
                        if os.environ.get("ED3DGS_R25_DUAL_SUPPORT") == "1"
                        else "covers_r25_fourarm_fullscene_result_v1")
                       if fourarm else
                       ("covers_r25_clock_fullscene_result_v1"
                       if bool(getattr(
                           opt, "scene_optimizer_every_iteration", False)) else
                       ("covers_r25_clock_matched_stage2_result_v35"
                       if matched_run else
                       ("covers_observable_spatiotemporal_stage2_result_v34"
                        if v34_run
                        else "covers_shifted_matched_stage2_result_v33")))))
        result = {
            "schema": result_schema,
            "arm": v30_arm,
            "candidate_enumeration": False,
            "final_offset_frames": float(
                scene.temporal_offset_frames().detach().item()),
            "final_raw": float(scene.temporal_offset_raw.detach().item()),
            "affine_clock_enabled": bool(
                scene.temporal_affine_clock_enabled),
            "final_drift_raw": (float(scene.temporal_drift_raw.detach().item())
                                if scene.temporal_affine_clock_enabled
                                else None),
            "final_endpoint_offsets_frames": [float(value.detach().item())
                for value in scene.temporal_endpoint_offsets()],
            "formal_test_cameras_constructed": False,
            "iterations": int(opt.iterations),
            "per_scene": True,
            "scene": "Covers",
            "observed_dataset_frame_shift": synthetic_shift,
            "observed_endpoint_drift_frames": synthetic_endpoint_drift,
            "temporal_offset_max_frames": float(scene.temporal_offset_max_frames),
            "temporal_alignment_enabled": True,
            "temporal_offset_lr": float(opt.temporal_offset_lr),
            "temporal_offset_start_iter": int(opt.temporal_offset_start_iter),
            "thermal_pose_enabled": bool(scene.has_thermal_pose),
            "thermal_pose_shared_by_side": bool(
                getattr(opt, "thermal_pose_shared_by_side", False)),
            "thermal_pose_lr_rotation": float(opt.thermal_pose_lr_r),
            "thermal_pose_lr_translation": float(opt.thermal_pose_lr_t),
            "thermal_pose_start_iter": int(opt.thermal_pose_start_iter),
            "thermal_intrinsic_lr": float(opt.thermal_intrinsic_lr),
            "pose_renderer_derivative_audit": getattr(
                scene, "v34_pose_derivative_audit", None),
            "calibration_reconstruction_alternation": bool(getattr(
                opt, "calibration_reconstruction_alternation", False)),
            "calibration_reconstruction_phase_length": int(getattr(
                opt, "calibration_reconstruction_phase_length", 8)),
            "scene_extent": float(scene.cameras_extent),
            "clock_drift_from_internal_frames": abs(float(
                scene.temporal_offset_frames().detach().item())
                - float(internal_clock_learning["learned_offset_frames"])),
            "teacher_hashes_after": teacher_hashes_after,
            "teacher_hashes_before": teacher_hashes,
            "full_trajectory_camera_count": len(scene.getTrainCameras()),
            "initial_temporal_bootstrap": temporal_bootstrap,
            "initial_pose_perturbation": pose_perturbation_report,
            "in_process_internal_clock": internal_clock_learning,
            "clock_module": (
                "geoflow_softvolume_v1" if geoflow_run else
                "mind_v34" if v34_run else "mind_v33"),
            "clock_frozen_during_reconstruction": bool(geoflow_run),
            "optimizer_update_counts": optimizer_update_counts,
            "scene_optimizer_every_iteration": bool(getattr(
                opt, "scene_optimizer_every_iteration", False)),
            "temporal_raw_object_id_final": id(scene.temporal_offset_raw),
            "temporal_drift_raw_object_id_final": (
                id(scene.temporal_drift_raw)
                if scene.temporal_affine_clock_enabled else None),
            "temporal_optimizer_object_id_final": id(
                scene.optimizer_temporal_offset),
            "temporal_raw_same_object_end_to_end": bool(
                internal_clock_learning is not None
                and id(scene.temporal_offset_raw)
                == internal_clock_learning["raw_object_id"]
                and id(scene.optimizer_temporal_offset)
                == internal_clock_learning["optimizer_object_id"]
                and (not scene.temporal_affine_clock_enabled
                     or id(scene.temporal_drift_raw)
                     == internal_clock_learning["drift_raw_object_id"])),
            "train_camera_count": len(getattr(
                scene, "stage2_training_cameras", scene.getTrainCameras())),
            "reconstruction_camera_count": len(getattr(
                scene, "stage2_reconstruction_cameras",
                getattr(scene, "stage2_training_cameras", scene.getTrainCameras()))),
            "dual_support": getattr(
                scene, "stage2_reconstruction_support_report", None),
        }
        pose_by_side = {}
        thermal_cameras = [
            camera for camera in scene.getTrainCameras()
            if getattr(camera, "has_thermal", False)
        ]
        if scene.has_thermal_pose:
            result["thermal_pose_unique_rotation_parameters"] = len({
                id(camera.thermal_delta_quaternion) for camera in thermal_cameras})
            result["thermal_pose_unique_translation_parameters"] = len({
                id(camera.thermal_delta_translation) for camera in thermal_cameras})
            for side in ("left", "right"):
                side_cameras = [
                    camera for camera in thermal_cameras
                    if scene._camera_state_side_frame(camera)[0] == side
                ]
                if not side_cameras:
                    continue
                camera = side_cameras[0]
                quaternion = torch.nn.functional.normalize(
                    camera.thermal_delta_quaternion.detach(), dim=0)
                translation = camera.thermal_delta_translation.detach()
                rotation_degrees, translation_fraction = (
                    pose_math_v34.residual_sizes(
                        quaternion, translation, scene.cameras_extent))
                pose_by_side[side] = {
                    "camera_count": len(side_cameras),
                    "quaternion": [float(value) for value in quaternion.cpu()],
                    "rotation_degrees": rotation_degrees,
                    "translation": [float(value) for value in translation.cpu()],
                    "translation_fraction_of_extent": translation_fraction,
                    "translation_norm": float(translation.norm().cpu()),
                }
        else:
            result["thermal_pose_unique_rotation_parameters"] = 0
            result["thermal_pose_unique_translation_parameters"] = 0
        result["thermal_pose_by_side"] = pose_by_side
        with open(os.path.join(dataset.model_path, "stage2_training_result.json"), "w") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print("STAGE2_TRAINING_RESULT " + json.dumps(result, sort_keys=True))
    else:
        teacher_hashes_after = {
            name: file_sha256(path) for name, path in teacher_files.items()}
        if teacher_hashes_after != teacher_hashes:
            raise RuntimeError("Baseline training modified the frozen RGB teacher")
        result = {
            "schema": ("covers_r25_fourarm_fullscene_result_v1"
                       if fourarm else
                       ("covers_r25_clock_matched_stage2_result_v35"
                       if matched_run
                       else "covers_shifted_matched_stage2_result_v33")),
            "arm": v30_arm,
            "candidate_enumeration": False,
            "formal_test_cameras_constructed": False,
            "iterations": int(opt.iterations),
            "observed_dataset_frame_shift": synthetic_shift,
            "per_scene": True,
            "scene": "Covers",
            "teacher_hashes_after": teacher_hashes_after,
            "teacher_hashes_before": teacher_hashes,
            "temporal_alignment_enabled": False,
            "thermal_pose_enabled": bool(scene.has_thermal_pose),
            "thermal_pose_shared_by_side": bool(
                getattr(opt, "thermal_pose_shared_by_side", False)),
            "thermal_pose_lr_rotation": float(opt.thermal_pose_lr_r),
            "thermal_pose_lr_translation": float(opt.thermal_pose_lr_t),
            "thermal_pose_start_iter": int(opt.thermal_pose_start_iter),
            "thermal_intrinsic_lr": float(opt.thermal_intrinsic_lr),
            "calibration_reconstruction_alternation": bool(getattr(
                opt, "calibration_reconstruction_alternation", False)),
            "calibration_reconstruction_phase_length": int(getattr(
                opt, "calibration_reconstruction_phase_length", 8)),
            "scene_extent": float(scene.cameras_extent),
            "optimizer_update_counts": optimizer_update_counts,
            "scene_optimizer_every_iteration": bool(getattr(
                opt, "scene_optimizer_every_iteration", False)),
            "train_camera_count": len(getattr(
                scene, "stage2_training_cameras", scene.getTrainCameras())),
        }
        thermal_cameras = [
            camera for camera in scene.getTrainCameras()
            if getattr(camera, "has_thermal", False)
        ]
        result["thermal_pose_unique_rotation_parameters"] = len({
            id(camera.thermal_delta_quaternion) for camera in thermal_cameras
        }) if scene.has_thermal_pose else 0
        result["thermal_pose_unique_translation_parameters"] = len({
            id(camera.thermal_delta_translation) for camera in thermal_cameras
        }) if scene.has_thermal_pose else 0
        pose_by_side = {}
        if scene.has_thermal_pose:
            for side in ("left", "right"):
                side_cameras = [
                    camera for camera in thermal_cameras
                    if scene._camera_state_side_frame(camera)[0] == side
                ]
                if not side_cameras:
                    continue
                camera = side_cameras[0]
                quaternion = torch.nn.functional.normalize(
                    camera.thermal_delta_quaternion.detach(), dim=0)
                translation = camera.thermal_delta_translation.detach()
                scalar = torch.clamp(quaternion[0].abs(), 0.0, 1.0)
                pose_by_side[side] = {
                    "camera_count": len(side_cameras),
                    "quaternion": [float(value) for value in quaternion.cpu()],
                    "rotation_degrees": float(
                        torch.rad2deg(2.0 * torch.acos(scalar)).cpu()),
                    "translation": [float(value) for value in translation.cpu()],
                    "translation_fraction_of_extent": float(
                        translation.norm().cpu()) / float(scene.cameras_extent),
                    "translation_norm": float(translation.norm().cpu()),
                }
        result["thermal_pose_by_side"] = pose_by_side
        with open(os.path.join(dataset.model_path, "stage2_training_result.json"), "w") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print("STAGE2_TRAINING_RESULT " + json.dumps(result, sort_keys=True))
    end_time = time()
    
    total_time_seconds = end_time - start_time
    hours, remainder = divmod(total_time_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"training time: {int(hours)}h {int(minutes)}m {seconds}sec")


def prepare_output_and_logger(expname):    
    if not args.model_path:
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    writer = SummaryWriter(log_dir=os.path.join(args.model_path, "tensorboard"))
    return writer


        
if __name__ == "__main__":
    # Set up command line argument parser
    # torch.set_default_tensor_type('torch.FloatTensor')
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[i*500 for i in range(0,120)])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[3000, 5000, 7000, 14000, 20000, 30000, 45000, 60000, 80000, 100000, 120000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[10000, 15000, 25000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default = "")
    parser.add_argument("--configs", type=str, default = "")
    parser.add_argument("--seed", type=int, default=6666)

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    if args.configs:
        # import mmcv
        import mmengine
        from utils.params_utils import merge_hparams
        # config = mmcv.Config.fromfile(args.configs)
        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, seed=args.seed)
    print(f"[Reproducibility] effective_seed={args.seed}")

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.expname)

    # All done
    print("\nTraining complete.")
