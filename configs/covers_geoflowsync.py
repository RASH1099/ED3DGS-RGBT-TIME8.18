import os

_base_ = '../arguments/covers.py'

ARM = os.environ.get('ED3DGS_R25_FOURARM', '')
if ARM not in {'baseline', 'time_only', 'pose_only', 'full'}:
    raise ValueError(f'Invalid ED3DGS_R25_FOURARM: {ARM!r}')

ITERATIONS = int(os.environ.get('ED3DGS_ITERATIONS', '30000'))
if ITERATIONS not in {64, 30000}:
    raise ValueError('ED3DGS_ITERATIONS must be 64 or 30000')

TIME_ENABLED = ARM in {'time_only', 'full'}
POSE_ENABLED = ARM in {'pose_only', 'full'}
CALIBRATION_ENABLED = TIME_ENABLED or POSE_ENABLED

TEACHER = os.environ.get('ED3DGS_STAGE2_TEACHER', '')
if not TEACHER:
    raise ValueError('ED3DGS_STAGE2_TEACHER must point to a completed RGB Teacher')

ModelParams = dict(
    stage2_teacher_model_path=TEACHER,
    stage2_teacher_iteration=30_000,
    stage2_temporal_bootstrap_report='',
    stage2_temporal_bootstrap_sha256='',
)

OptimizationParams = dict(
    rgb_only_teacher=False,
    thermal_only=False,
    no_thermal_pose_opt=not POSE_ENABLED,
    thermal_pose_lr_r=1e-4 if POSE_ENABLED else 0.0,
    thermal_pose_lr_t=1e-4 if POSE_ENABLED else 0.0,
    thermal_pose_gray_grad_only=POSE_ENABLED,
    thermal_pose_shared_by_side=POSE_ENABLED,
    thermal_pose_start_iter=1,
    thermal_pose_freeze_after=-1,
    thermal_intrinsic_lr=0.0,
    thermal_intrinsic_prior_weight=0.0,
    calibration_reconstruction_alternation=CALIBRATION_ENABLED,
    calibration_reconstruction_phase_length=8,
    scene_optimizer_every_iteration=True,
    scene_optimizer_target_steps=ITERATIONS,
    enable_modality_densify=False,
    densify_until_iter=0,
    pruning_from_iter=1_000_000,
    modality_stage_a_until=1_000_000,
    temporal_alignment_enabled=TIME_ENABLED,
    temporal_offset_lr=0.005,
    temporal_offset_max_frames=24.0,
    temporal_offset_start_iter=1,
    temporal_offset_freeze_after=-1,
    temporal_offset_force_frames=None,
    temporal_offset_prior_weight=0.0,
    temporal_strict_common_support=True,
    temporal_affine_clock_enabled=False,
    temporal_drift_max_endpoint_frames=4.0,
)

ModelHiddenParams = dict(change_thermal_geo=False)
