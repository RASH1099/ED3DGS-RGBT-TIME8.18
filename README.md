# GeoFlowSync-GS

GeoFlowSync-GS is a research implementation for per-scene RGB–thermal dynamic 3D Gaussian reconstruction with learned temporal calibration and thermal-camera pose refinement.

The released pipeline is intentionally narrow and reproducible: it implements the validated Covers `+8`-frame stress test, preserves a full 30,000-step Gaussian/Scene optimization budget, and evaluates on a locked 256-view protocol without test-time optimization.

## Method at a glance

1. Train an RGB-only dynamic 3D Gaussian teacher for 30,000 steps.
2. Select the most dynamic 30% of Gaussians using only the frozen RGB teacher.
3. Estimate one scene-level RGB–thermal clock offset from zero with a differentiable GeoFlow cost volume.
4. Freeze the learned clock and optimize the RGB–thermal scene and the two side-shared thermal poses for 30,000 Scene steps.
5. Run a short validation and a locked pure-forward evaluation before reporting metrics.

GeoFlow avoids direct RGB–thermal intensity matching. RGB teacher motion is projected into the thermal cameras and used to transport thermal observations within the thermal modality. The temporal offset is the soft expectation of the resulting cost volume; no shift label, candidate ID, or external bootstrap is passed to the estimator.

See [docs/method.md](docs/method.md) for the objective and implementation details.

## Repository layout

```text
assets/                 locked evaluation support
configs/                publication configurations
docs/                   method and reference results
geoflowsync/
  temporal/             GeoFlow features, flow, cost volume, clock estimation
  calibration/          thermal pose and clock transforms
  training/             optimization schedule and renderer-clock checks
  evaluation/           rendering and metric computation
  audit/                reproducibility and evaluation audits
scripts/                setup, training, validation, and evaluation entry points
third_party/            CUDA rasterizer, Simple-KNN, and vendored GLM headers
tests/                  release-level unit and contract tests
train.py                shared dynamic 3DGS trainer
```

Most tracked files under `third_party/` are GLM headers required to compile the CUDA rasterizer. Method code is isolated under `geoflowsync/`; experiment-version filenames are not used in the public tree.

## Installation

Reference environment: Python 3.10, PyTorch 1.13.1, CUDA 11.6, and an RTX A5000-class GPU.

```bash
conda create -n geoflowsync python=3.10 -y
conda activate geoflowsync
bash scripts/setup.sh
PYTHONDONTWRITEBYTECODE=1 python geoflowsync/audit/release.py
```

To use a specific interpreter:

```bash
export PYTHON=/path/to/python
bash scripts/setup.sh
```

## Dataset

The dataset is not redistributed. `DATASET` must point to a Covers directory using the original E-D3DGS-RGBT layout with 266 trajectory cameras. The release audits the expected left/right sequences, temporal spacing, and locked 256-view evaluation support.

## Reproduce the complete pipeline

```bash
export PYTHON=/path/to/python
bash scripts/run_covers.sh 0 /path/to/MeetingRoom/covers /path/to/output/covers_geoflowsync
```

The command runs the RGB teacher, dynamic-Gaussian selection, 64-step validation, 30,000-step main training, and formal evaluation. Existing incomplete outputs are never overwritten; use a new output directory after diagnosing an interrupted run.

Individual stages are also available:

```bash
bash scripts/train_teacher.sh 0 "$DATASET" "$WORK_ROOT"
bash scripts/select_dynamic_gaussians.sh 0 "$DATASET" "$WORK_ROOT"
bash scripts/train_scene.sh 0 "$DATASET" "$WORK_ROOT" 64
bash scripts/train_scene.sh 0 "$DATASET" "$WORK_ROOT" 30000
bash scripts/evaluate.sh 0 "$DATASET" "$WORK_ROOT"
```

## Valid evaluation outputs

```text
$WORK_ROOT/evaluation/formal/metrics_rgb.json
$WORK_ROOT/evaluation/formal/metrics_thermal.json
$WORK_ROOT/evaluation/formal/evaluation_audit.json
$WORK_ROOT/evaluation/formal/ground_truth_audit.json
$WORK_ROOT/evaluation/formal/EVAL_COMPLETE
```

Metrics are reportable only when both audits pass and `EVAL_COMPLETE` exists.

## Reference Covers result

| Modality | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| RGB | 26.6784 | 0.8940 | 0.1176 | 0.0575 |
| Thermal | 34.7579 | 0.9544 | 0.0869 | 0.0247 |

The learned temporal offset is `8.1415` Scene frames. See [docs/results.md](docs/results.md) for protocol boundaries and comparisons.

## Scope

- The release supports per-scene optimization, not cross-scene generalization.
- The published evidence is for Covers with a synthetic `+8`-frame perturbation.
- Temporal calibration is learned from a frozen-teacher GeoFlow objective, then frozen during final reconstruction.
- Formal evaluation is pure forward and never performs pose, field-of-view, or temporal test-time optimization.

## License

This repository follows the non-commercial research license in [LICENSE](LICENSE). Third-party components retain their original licenses and attribution requirements.
