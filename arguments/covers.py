import os

_base_ = './default.py'

ModelHiddenParams = dict(
    min_embeddings=27,
    max_embeddings=135,
    c2f_temporal_iter=20_000,
    total_num_frames=266,
)

OptimizationParams = dict(
    maxtime=266,
    iterations=int(os.environ.get('ED3DGS_ITERATIONS', '5000')),
    densify_until_iter=20_000,
    position_lr_max_steps=20_000,
    deformation_lr_max_steps=20_000,
    scene_bbox_min=[-3.0, -1.8, -1.2],
    scene_bbox_max=[3.0, 1.8, 1.2],
    enable_modality_densify=True,
    thermal_pose_lr_r=0.01,
    thermal_pose_lr_t=0.01,
    thermal_pose_freeze_after=10_000,
    thermal_pose_shared_by_side=True,
    thermal_intrinsic_lr=5e-5,
    thermal_intrinsic_start_iter=6_000,
    thermal_intrinsic_freeze_after=10_000,
    thermal_intrinsic_shared_by_side=True,
    thermal_intrinsic_tied_aspect=False,
    thermal_intrinsic_max_rel_change=0.08,
    thermal_intrinsic_prior_weight=0.01,
    c2w_lr=0,
    c2w_lr_final=0,
)
