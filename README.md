# ED3DGS-RGBT-TIME8.18

这是 Covers 单场景两阶段 RGB-T 动态 3D Gaussian 重建的可复现主方法代码。核心模块是 **GeoFlowSync-GS**：先用 RGB-only Teacher 建立连续动态几何，再从真实 Thermal 序列中学习每个场景唯一的时间偏移，最后在冻结该时钟的条件下联合优化 RGB-T Scene 与 Thermal pose。

## 方法一句话

冻结的 RGB Teacher 提供“如果时间为 `t+delta`，3D 动态结构会怎样运动”；GeoFlow 把这段 3D 运动投影到 Thermal 相机，检查它能否在 Thermal 序列内部正确搬运结构。不同 `delta` 形成可微时间代价体，通过 soft expectation 得到场景时间偏移，而不是读取真值或加载外部 bootstrap。

## 两阶段流程

1. **RGB Teacher（30k）**：只训练 RGB 几何、形变与外观，不读取 Thermal，不优化 Thermal pose 或时间。
2. **RGB-T Stage 2**：
   - 从 Teacher 轨迹选择运动最强的 30% Gaussians，选择过程仍不读取 Thermal；
   - 在同一 `train.py` 进程中构造 GeoFlow 时间代价体，从 `delta=0` 盲学习场景时钟；
   - 固定学到的时钟，训练 RGB/Thermal 外观、Gaussian、形变网络与左右两组 Thermal pose；
   - A/B 调度是 8/8，但 `scene_optimizer_every_iteration=True`，所以 Gaussian/Scene **实际更新完整 30000 次**，不是 15000 次。

更详细的数学与实现见 [METHOD.md](METHOD.md)。

## 复现实验协议

- 场景：Covers，per-scene optimization；
- 随机种子：6666；
- 合成压力测试：向 Thermal 观测注入 `+8` 个 Scene frames；
- 时钟估计：从零开始，不接收 `+8`、候选编号、真值或外部初始化；
- Stage 2：30k Gaussian/Scene optimizer steps；
- Thermal pose：开启，左右相机各共享一组参数，旋转/平移学习率均为 `1e-4`；
- 评估：固定 256 视角、`+8` 锁定 GT、pure forward、无 test-time optimization。

`+8` 只用于构造训练压力测试和评估审计。时间模块本身不读取这个值。当前发布版严格对应 Covers `+8` 匹配实验，不应直接宣称跨场景或任意偏移泛化。

## 环境

参考验证环境：Python 3.10、PyTorch 1.13.1 + CUDA 11.6、RTX A5000 24 GB。

```bash
conda create -n ed3dgs-time818 python=3.10 -y
conda activate ed3dgs-time818
bash scripts/setup_env.sh
python audit_release.py
```

如果使用已有环境，可设置：

```bash
export PYTHON=/path/to/python
bash scripts/setup_env.sh
```

## 数据

数据不随仓库发布。`DATASET` 应指向 Covers 根目录，并保持原 ED3DGS-RGBT 的目录结构与 266 个训练轨迹相机。代码会审计左右两侧各 133 帧、每侧 Scene frame 间隔为 2，以及固定 256 视角评估 support。

## 一条命令运行完整流程

以下命令依次执行 RGB Teacher 30k、RGB-only 动态选择、Gate64、Stage 2 30k 和正确正式评估：

```bash
export PYTHON=/path/to/python
bash scripts/run_covers_pipeline.sh 0 /path/to/MeetingRoom/covers /path/to/work/covers_time818
```

脚本默认拒绝覆盖任何已有产物。中断后再次执行时，只会跳过已经具有完成 marker 的阶段；若存在不完整目录，请换一个新的 `WORK_ROOT` 检查原因，不要把半成品当完成结果。

也可以分步运行：

```bash
bash scripts/train_rgb_teacher.sh 0 "$DATASET" "$WORK_ROOT"
bash scripts/prepare_dynamic_selection.sh 0 "$DATASET" "$WORK_ROOT"
bash scripts/train_main.sh 0 "$DATASET" "$WORK_ROOT" 64
bash scripts/train_main.sh 0 "$DATASET" "$WORK_ROOT" 30000
bash scripts/evaluate_covers.sh 0 "$DATASET" "$WORK_ROOT"
```

正式指标在：

```text
$WORK_ROOT/evaluation/formal/results_rgb_new.json
$WORK_ROOT/evaluation/formal/results_thermal_new.json
$WORK_ROOT/evaluation/formal/fourarm_eval_audit_v1.json
$WORK_ROOT/evaluation/formal/locked_gt_manifest_audit_r6.json
```

只有两个 audit 都为 `PASS` 且存在 `EVAL_COMPLETE`，结果才有效。

## 已验证参考结果

| 模态 | PSNR | SSIM | LPIPS-VGG ↓ | LPIPS-Alex ↓ |
|---|---:|---:|---:|---:|
| RGB | 26.6784 | 0.8940 | 0.1176 | 0.0575 |
| Thermal | 34.7579 | 0.9544 | 0.0869 | 0.0247 |

学习到的时间偏移为 `8.1415` Scene frames。完整结果与边界见 [RESULTS.md](RESULTS.md)。

## 重要边界

- 这是两阶段端到端**流水线**，不是 RGB/Thermal 重建 loss 直接反传到时间标量的单阶段联合训练。
- 时间偏移确实由数据目标学习得到，但目标是冻结 Teacher 的 GeoFlow transport cost volume。
- Stage 2 固定时间、继续优化 Scene 与 Thermal pose，避免外观和形变吞掉时间误差。
- 发布结果只支持 Covers 单场景结论；跨场景证据和真实未知偏移仍需单独实验。

## License

见 [LICENSE.md](LICENSE.md)。CUDA rasterizer 与上游 ED3DGS/3DGS 组件保留其原始许可约束。
