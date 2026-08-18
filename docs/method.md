# GeoFlowSync-GS method

## Problem

RGB and thermal cameras observe the same dynamic scene, but equal frame indices need not represent the same physical time. If thermal frame `f` corresponds to RGB teacher time `f + delta`, training both modalities at the same timestamp pushes temporal error into deformation, appearance, and camera pose.

GeoFlowSync-GS learns one scalar clock offset `delta` per scene. The two thermal sides share this clock while retaining separate side-shared pose residuals.

## Stage 1: RGB-only continuous teacher

The first stage trains a dynamic 3D Gaussian model for 30,000 RGB-only steps. It learns Gaussian geometry, continuous deformation, and RGB appearance. Thermal images, thermal poses, thermal intrinsics, and temporal calibration are disabled and audited.

The frozen teacher can be queried at continuous time and therefore supplies a stable 3D motion reference for Stage 2.

## Dynamic Gaussian selection

Static background has little temporal observability. At 17 uniformly spaced teacher timestamps, the method computes each Gaussian's accumulated motion energy:

```text
E_i = sum_k ||x_i(t_k) - x_i(t_{k-1})||^2.
```

The top 30% are retained. Selection reads only the frozen RGB teacher; it does not access thermal images or formal evaluation cameras. Teacher and selected-ID hashes are recorded and rechecked before Stage 2.

## Differentiable GeoFlow cost volume

Direct RGB–thermal photometric matching is unreliable because the modalities have different appearance statistics. GeoFlowSync-GS instead performs same-modality transport:

1. Query teacher Gaussian positions at `t` and `t+h`.
2. Project the 3D displacement into each thermal camera to obtain forward and backward image flow.
3. Warp real thermal observations with that flow.
4. Compare transported and target thermal structure.

Thermal structure contains normalized intensity, an eight-neighbour census descriptor, and normalized Sobel gradients at `160 × 120` resolution. Valid pixels must satisfy alpha visibility, image bounds, forward–backward cycle consistency, depth consistency, and a minimum dynamic-area requirement. Losses use temporal strides `h ∈ {1, 2, 4}` and are deterministically averaged over all valid common-support pairs on both sides.

For Covers, data bounds induce the side-frame grid

```text
{-12, -8, -4, 0, 4, 8, 12}.
```

For cost `L_k` at grid location `d_k`, the estimator applies median/MAD normalization and a temperature schedule `2.0 → 1.0 → 0.5 → 0.25`:

```text
p_k = softmax(-(L_k - median(L)) / (MAD(L) * tau))
delta_side = sum_k p_k d_k.
```

This is a differentiable soft expectation, not a shift-label lookup or hard candidate selection. Covers observations are spaced by two Scene frames, so `delta_scene = 2 * delta_side`.

## Stage 2: reconstruction and thermal pose

The learned offset is written to the Scene's single bounded scalar clock,

```text
delta = 24 tanh(raw),
```

and then frozen. Stage 2 optimizes Gaussian parameters, deformation, RGB/thermal appearance, and one pose residual for each thermal side. Thermal intrinsics remain frozen.

Calibration/reconstruction labels alternate in blocks of 8, but `scene_optimizer_every_iteration=True`: every main iteration performs a Scene optimizer step. Therefore 30,000 main iterations produce exactly 30,000 Gaussian/Scene updates rather than 15,000.

## Validation and evaluation

Before the long run, a 64-step validation checks teacher immutability, camera state, renderer clock consumption, phase ordering, and locked support. Formal evaluation uses 256 fixed views, a locked `+8` ground-truth manifest, actual renderer-clock tracing, no truth metadata during forward rendering, and no test-time optimization.

Reported metrics are RGB and thermal PSNR, SSIM, LPIPS-VGG, and LPIPS-Alex.

## Claim boundary

The accurate description is a two-stage end-to-end training pipeline with differentiable GeoFlow temporal calibration. The temporal parameter is learned from data, but the final RGB/thermal reconstruction loss does not backpropagate into it: Stage A learns the clock with a frozen-teacher transport objective, and Stage B freezes the clock for high-quality reconstruction.
