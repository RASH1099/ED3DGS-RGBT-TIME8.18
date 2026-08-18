"""Pure schedule helpers for exact Scene/Gaussian optimizer-step accounting."""


def should_step_scene(full_scene_steps, optimizer_phase):
    if optimizer_phase not in {
            "calibration", "reconstruction", "warmup", "joint"}:
        raise ValueError(f"invalid optimizer phase: {optimizer_phase!r}")
    return bool(full_scene_steps) or optimizer_phase != "calibration"


def should_run_optimizer_block(iteration, total_iterations, full_scene_steps):
    if total_iterations <= 0:
        raise ValueError("total_iterations must be positive")
    if iteration < 1 or iteration > total_iterations:
        raise ValueError("iteration outside the main training budget")
    return iteration < total_iterations or bool(full_scene_steps)


def phase_for_iteration(iteration, phase_length=8, start_iteration=1):
    if phase_length <= 0:
        raise ValueError("phase_length must be positive")
    if iteration < start_iteration:
        return "warmup"
    phase_index = (iteration - start_iteration) // phase_length
    return "calibration" if phase_index % 2 == 0 else "reconstruction"
