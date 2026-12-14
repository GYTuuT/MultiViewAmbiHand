# 多视角离线选择

`select_offline_track(inputs, hand)` 在整条录像就绪后运行。它读取一只手的 [MultiviewTrackInputs](data-contracts.md)，使用可复用的 `HandModel`，一次性返回 `TrackResult`。每行的 `release_row_index` 都是最后一个输入行号，早期行的选择和估计可以受后续观测影响。可从 [README 的双相机示例](../README.md#运行一条三帧轨迹)开始。

## 后续观测在哪些环节起作用

沿[离线入口](../select_offline.py)看，手形、root 平移、离散路径和姿态平滑各有自己的时间范围。

1. **手形覆盖整条轨迹。** 所有授权的 beta 都可参与拟合，包括 root 缺失的行。改变 `root_segment_ids` 不能隔离两只手的手形，换手应分开调用。
2. **先估计平移，再决定候选。** [root 滤波](../steps/root_filtering.py)用物理相机 0 的表达恢复参考系坐标，在固定参考系内做前向卡尔曼滤波和反向 RTS 平滑。可用的平移会被转回各授权相机。只要该行有平移和至少两个授权空间视角，就能建立候选池，包括滤波恢复平移的行。
3. **按连通的路径段选择。** [Motion 读取](../steps/motion_edges.py)先覆盖从第 1 行开始的全部授权边，之后才按段号和候选筛选连接。每段先回溯整手 anchor，再以该行 anchor 为条件重算各指投影，回溯五条路径。某行的选择可受段末分数影响，见[路径目标和算例](shared-algorithms.md#anchor-与五条条件路径)。
4. **按物理段平滑组合姿态。** [姿态滤波](../steps/pose_filtering/offline_filter.py)把 anchor 的 root 朝向和五指选出的局部旋转转换为 16 个因子，分别估计再还原。即使两侧属于不同路径段，滤波也可能补出中间姿态。此步骤不会重新建池或改写选择索引。

## 缺测时能恢复什么

平移以正质量的 root 测量为观测，姿态以路径选出的组合姿态为观测。两者分别计算缺口时长。段首在首个有效观测之前保持缺失。[内部缺口](../../common/utils/filtering/_timeline.py)看左右真实观测的采集时间差，尾部看当前时间距最后一个真实观测多久。

| 设置 | 内部缺口两端相距不超过 0.3 秒 | 段尾缺测 |
| --- | --- | --- |
| 默认 root KF/RTS | 位置线性插值形成伪观测，再滤波和平滑 | 最多向前预测 0.3 秒 |
| 默认姿态 `ukf_rts` | 先做四元数球面插值（SLERP），再用无迹卡尔曼滤波和反向平滑（UKF/URTS） | 最多向前预测 0.3 秒 |
| 姿态 `gaussian` | 先做 SLERP，再在前后各三倍标准差内用时间权重做 Markley 四元数平均 | 不预测 |
| 关闭对应滤波 | 仅传递该项真实观测 | 不预测 |

例如，三行时间是 `0.00, 0.10, 0.40` 秒，中间行缺姿态。两端相距 0.40 秒，离线不会用两端插值，中间行也不按尾部预测。若轨迹只到 0.10 秒结束，中间行就成为末行，默认 UKF 可以从 0.00 秒向前预测。比较[在线结果](temporal-online.md)时也要考虑这一差异。

## 读懂滤波诊断

先查 `valid`，再用 `source` 区分观测、插值和预测。以下编码来自 [RootEstimate](../steps/root_filtering.py) 和 [RotationEstimate](../../common/utils/filtering/rotation3d_kalman.py)。

| `source` | `root_estimate` 平移 | `pose_estimate` 或 `finger_estimate` 旋转 |
| --- | --- | --- |
| 0 | 不可用 | 不可用 |
| 1 | 关闭滤波时的测量，或在线初始化 | 有真实的姿态观测 |
| 2 | 经滤波的真实测量 | 由两个观测插值 |
| 3 | 向前预测 | 向前预测 |
| 4 | 由两个测量插值再平滑 | 无此编码 |

`interpolation_endpoints` 记录插值两端在原始输入中的行号，其余位置为 `-1`。例如，接续 README 示例执行下列片段，会得到 `2 2 [0, 2]`。两个 `2` 分别代表有真实的 root 测量、通过插值得到姿态观测。

```python
row = track.rows[1]
print(
    int(row.root_estimate.source),
    int(row.pose_estimate.source),
    row.pose_estimate.interpolation_endpoints.tolist(),
)
```

`measurement_variance` 描述采用的测量方差。root 的 `variance` 和旋转的 `covariance` 描述估计的不确定性。Gaussian 不提供后验协方差，对应载荷为 NaN。关闭 root 滤波时，`segment_ids` 为 `-1`，正质量测量仍可用。重建检查见[结果契约](data-contracts.md#哪些行可以重建三维手)。

## 调整参数

下表是 `select_offline_track` 的默认值。噪声密度决定模型在时间推进中允许多少运动变化，测量方差决定更新时对观测的信任程度。调节它们不会增加授权视角或恢复 Motion 边。

| 参数 | 默认值 | 影响 |
| --- | --- | --- |
| `root_filter_enabled`、`pose_filter_enabled` | 均为 `True` | 分别控制建池前的平移和选路后的整手姿态 |
| `root_velocity_noise_density`、`root_acceleration_noise_density` | `900`、`3000` | 平移过程噪声密度，单位 m²/s³、m²/s⁵ |
| `pose_filter_method`、`pose_filter_sigma_s` | `"ukf_rts"`、`1/30` | 切到 `"gaussian"` 时才用窗口标准差，单位秒 |
| `pose_angular_velocity_noise_density`、`pose_angular_acceleration_noise_density` | `10`、`10` | UKF 角过程噪声密度，单位 rad²/s³、rad²/s⁵ |
| `pose_measurement_noise` | `1e-3` | UKF 默认全角测量方差，单位 rad²，可由逐行因子方差覆盖 |
| `motion_weight`、`outlier_fraction`、`bandwidth_rad` | `0.1`、`0.25`、`0.13` | [转移分权重、共识裁剪比例和核带宽](shared-algorithms.md#从多路运动得到一条边)，带宽单位为弧度 |
| `resample_copy_count`、`resample_interpolation_count`、`resampling_seed` | `100`、`100`、`43` | 复制和插值预算、第二阶段 CPU 随机种子 |
| `candidate_row_batch_size`、`motion_edge_batch_size`、`candidate_pair_block_size` | `16`、`16`、`4096` | 候选构建的行批量、转移评分的边批量、单块候选对上限 |

两端各有 200 个候选时，一条连接涉及 40,000 个候选对。减小分块可减少单块处理量，改变候选预算则会改变搜索空间。CUDA float32 下，[条件手指评分](../steps/hand_paths.py)按手性、候选数与热图形状分组，每批最多 8 行。单共识单样本边可在两次求解间复用 CPU 端点，每个参与候选的 16 个 float32 四元数占 256 字节。

[数值策略](../ops/numeric_policy.py)关闭入口内的 autocast，矩阵乘法精度仍由调用方决定。对照 IEEE float32 时在执行入口设置 `torch.set_float32_matmul_precision("highest")`。即使采样种子相同，批量和逐行评分的浮点舍入也可能影响近同分路径。比较时同时记录设备、精度、后端和批量，参见[对拍范围](../../tests/docs/MultiViewTrajSelect/README.md)。
