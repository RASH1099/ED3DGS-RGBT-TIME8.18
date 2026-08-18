# GeoFlowSync-GS 方法与实现

## 1. 要解决的问题

RGB 与 Thermal 相机看到的是同一个动态场景，但两条序列的帧号未必代表同一物理时刻。若 Thermal 的第 `f` 帧实际对应 RGB 动态轨迹的 `f+delta`，直接把二者按相同帧号训练，会把时间误差混入形变、外观和相机位姿。

本实现为每个场景学习一个共享标量时钟 `delta`。左右 Thermal 相机共享同一个时间偏移，但各自保留一组可学习 pose。

## 2. Stage 1：RGB-only 连续动态参考

输入只有 RGB 序列。训练 30k 步动态 3DGS，得到：

- 3D Gaussian 几何；
- 连续时间形变网络；
- RGB 外观；
- 可在任意连续时间查询的动态 Gaussian 轨迹。

这一阶段强制 `rgb_only_teacher=True`，Thermal loss、Thermal pose、Thermal intrinsic 和时间优化均关闭。保存的 `thermal_camera_state.pth` 必须为空，审计不通过就停止。

## 3. RGB-only 动态 Gaussian 选择

静态背景对时间偏移没有辨识力，因此先在 17 个等间隔 RGB 时间结点上计算每个 Gaussian 的累计 3D 位移能量：

```text
E_i = sum_k ||x_i(t_k) - x_i(t_{k-1})||^2
```

选择能量最大的 30% Gaussian。该选择只访问冻结 Teacher，不打开 Thermal 图像，也不创建正式测试相机。选择文件记录 Teacher 与 ID 的 SHA256，Stage 2 会重新核对。

## 4. GeoFlow 时间代价体

### 4.1 为什么不直接比较 RGB 与 Thermal 像素

两种模态的亮度和纹理差别很大，直接做 RGB-T photometric loss 容易得到错误梯度。GeoFlowSync-GS 改成：

1. Teacher 在 `t` 与 `t+h` 产生动态 Gaussian 3D 位置；
2. 把 3D 位移精确投影到 Thermal 相机，得到前向/反向 2D flow；
3. 用该 flow 在 **Thermal → Thermal** 内部搬运真实观测；
4. 比较搬运后的 Thermal 结构与目标 Thermal 结构。

因此，比较发生在同一模态内；时间依赖来自共享的 RGB 3D 动态几何。

### 4.2 特征、置信 mask 与损失

Thermal 图像被缩放到 `160×120`，构造三组标准化结构特征：灰度、8 邻域 census、归一化 Sobel 梯度。有效像素还必须同时满足：

- 前后帧 alpha 足够；
- 投影在图像内；
- 前后向 flow cycle 误差不超过 1.5 px；
- 相对深度一致性误差不超过 0.05；
- 动态有效区域不少于固定阈值。

在 `h ∈ {1,2,4}` 的多尺度时间跨度上计算双向 Thermal transport loss，并在左右相机全部合法 common-support pair 上确定性平均。

### 4.3 可微 soft volume

对于当前 Covers support，合法轨迹边界从数据本身推出离散 side-frame 网格：

```text
delta_side ∈ {-12, -8, -4, 0, 4, 8, 12}
```

每个网格位置计算完整 GeoFlow 平均能量 `L_k`。先用中位数和 MAD 归一化，再在温度 `2.0 → 1.0 → 0.5 → 0.25` 下形成概率：

```text
p_k = softmax(-(L_k - median(L)) / (MAD(L) * tau))
delta_side = sum_k p_k * grid_k
```

这不是读取真值的 hard argmin，也不是外部 bootstrap；它是可微时间代价体的期望。代码还会显式检查输出对多个 volume cells 的梯度非零。

Covers 每侧相邻观测相差 2 个 Scene frames，因此：

```text
delta_scene = 2 * delta_side
```

主实验从零开始得到 `delta_scene = 8.1415`。

## 5. Stage 2：冻结时钟后的 RGB-T 重建与 pose

时间写入 Scene 中原有的唯一 raw 标量：

```text
delta = 24 * tanh(raw)
```

随后冻结时间，进入 30k 重建。优化内容包括 Gaussian、形变网络、RGB/Thermal 外观，以及左右各一组共享 Thermal pose。Thermal intrinsic 保持冻结。

训练保留 8/8 A/B 相位标签：

- A 相位：校准相关参数参与更新；
- B 相位：重建参数更新；
- 但 Gaussian/Scene optimizer 在每个主循环都执行一次，30k 主循环对应严格 30k Scene steps。

这项设计避免旧式 8/8 交替把 Gaussian 预算减半。

## 6. 释放 Gate 与正式评估

长训前先跑 64 步 Gate：

- Teacher、Scene 与相机状态审计；
- 每个训练 renderer 实际读取已学习时钟，而不是只检查 JSON 中保存了时钟；
- 256 视角 pure-forward 相位检查中，GT 的 `0` 相位必须优于 `-8/+8`。

30k 后正式评估：

- 固定 256 视角；
- GT manifest 锁定为 `+8`；
- renderer 必须实际消费模型保存的 `delta`；
- 清除真值 metadata 后再 forward；
- 禁止 pose、FoV、时间等 test-time optimization；
- 报告 RGB/Thermal 的 PSNR、SSIM、LPIPS-VGG 与 LPIPS-Alex。

## 7. 论文表述边界

准确表述是：**两阶段端到端训练流水线中的可微 GeoFlow 时间校准**。时间是学习出来的，但当前版本不是由最终 RGB/Thermal reconstruction loss 端到端反传到时间参数；Stage A 使用冻结 Teacher 的结构 transport objective，Stage B 冻结时间完成高质量重建。
