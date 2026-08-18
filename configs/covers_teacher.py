_base_ = '../arguments/covers.py'

OptimizationParams = dict(
    rgb_only_teacher=True,
    thermal_loss_weight=0.0,
    thermal_only=False,
    no_thermal_pose_opt=True,
    thermal_pose_gray_grad_only=False,
    thermal_pose_lr_r=0.0,
    thermal_pose_lr_t=0.0,
    thermal_feature_lr=0.0,
    thermal_opacity_lr=0.0,
    modality_lr=0.0,
    thermal_intrinsic_lr=0.0,
    thermal_intrinsic_prior_weight=0.0,
    enable_modality_densify=False,
    temporal_alignment_enabled=False,
    temporal_offset_lr=0.0,
    temporal_offset_prior_weight=0.0,
)

ModelHiddenParams = dict(
    change_thermal_geo=False,
)
