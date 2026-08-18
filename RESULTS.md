# Covers 参考结果

## 主方法

固定协议：Covers only、seed 6666、Thermal `+8` Scene-frame stress test、RGB Teacher 30k、Stage 2 Scene/Gaussian 30k、Thermal pose 开启、固定 256 视角、无 TTO。

| 模态 | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| RGB | 26.6784439 | 0.8940151 | 0.1175659 | 0.0575274 |
| Thermal | 34.7579346 | 0.9544393 | 0.0869411 | 0.0246607 |

- 学习时钟：`8.1414547` Scene frames；
- 时间绝对误差：`0.1414547` frame；
- 正式 support：256；
- test-time optimization：关闭；
- renderer clock trace、locked GT manifest 与正式评估 audit：全部 PASS。

## 匹配消融结论

相同 Teacher、时间模块、support、30k 训练预算和评估协议下：

| 设置 | Thermal PSNR |
|---|---:|
| 时间对齐，Thermal pose 关闭 | 33.6980 |
| 时间对齐，Thermal pose 开启（主方法） | 34.7579 |

Thermal pose 带来约 `+1.06 dB`。该差值可以归因于 pose/FoV 校准；它不是不同 support 或不同评估逻辑造成的。

## 不应混用的数字

历史 `35.645 dB` 来自不同的 266-view、from-scratch、densification/FoV/rasterizer 协议，不能直接作为本仓库固定 256-view 匹配协议下的严格消融。早期出现的约 18/19 dB 结果来自 renderer/GT 时间相位不对应或 renderer clock bypass，也不能作为有效正式指标。
