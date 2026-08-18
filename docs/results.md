# Covers reference results

## Main method

Protocol: Covers only, seed 6666, synthetic `+8` Scene-frame thermal perturbation, RGB teacher trained for 30,000 steps, Stage 2 trained for 30,000 Gaussian/Scene steps, thermal pose enabled, 256 locked evaluation views, and no test-time optimization.

| Modality | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| RGB | 26.6784439 | 0.8940151 | 0.1175659 | 0.0575274 |
| Thermal | 34.7579346 | 0.9544393 | 0.0869411 | 0.0246607 |

- Learned clock: `8.1414547` Scene frames
- Absolute temporal error: `0.1414547` frame
- Formal support: 256 views
- Test-time optimization: disabled
- Renderer-clock trace, locked ground-truth manifest, and evaluation audits: PASS

## Matched pose ablation

With the same teacher, temporal module, support, 30,000-step budget, and evaluation protocol:

| Setting | Thermal PSNR ↑ |
|---|---:|
| Temporal alignment, thermal pose disabled | 33.6980 |
| Temporal alignment, thermal pose enabled | 34.7579 |

Thermal pose contributes approximately `+1.06 dB` under the matched protocol.

## Numbers that must not be mixed

The historical `35.645 dB` result used a different 266-view from-scratch protocol with different densification, field-of-view, and rasterizer settings. It is not a matched ablation for this release. Earlier values near 18–19 dB came from renderer/ground-truth phase mismatch or renderer-clock bypass and are not valid formal results.
