# 单视角轨迹如何保留预测根

只有一个源相机、每帧已有米制 root 平移预测时，使用 [select_single_view_track](../select_single_view.py)。它在源相机坐标系内比较姿态，利用本相机的热图和 Motion 选路，最后只平滑手指。输出保留预测的 root 平移和整手路径选中的 root 朝向。预测深度的偏差会影响投影评分，五指滤波无法校正这一偏差。

## 从多视角输入切换到单视角

对所有空间字段取同一个物理相机并保留长度为 1 的视角轴。`camera_to_reference` 设为单位阵，源相机就是参考系。`root_translation_camera (T,1,3)` 填该相机的预测平移，`root_available (T,)` 表示预测能否使用。即使观测来自多相机录像，也要确保整个输入段使用同一源相机和时钟。

多视角入口要求至少两路空间观测。某一行临时只剩一路时，若仍在处理一条多视角轨迹，应保留它在原时间轴上的位置，由[多视角缺测策略](temporal-offline.md#缺测时能恢复什么)处理。改为单视角入口会同时改变平移来源、参考系、路径证据和滤波范围。

## 缺根行为什么仍有五指估计

接续 [README 示例](../README.md#运行一条三帧轨迹)，只保留相机 0。用该相机中的已知位置模拟预测值，标记第 1 行的预测不可用。这里授权了两条 Motion 边，但两条都与缺候选的中间行相邻，故不会触发 `no_motion`。

```python
from MultiViewTrajSelect import SingleViewTrackInputs, select_single_view_track

single = SingleViewTrackInputs(
    seconds=inputs.seconds,
    identity_segment_ids=torch.zeros(3, dtype=torch.long),
    root_translation_camera=inputs.root_translation_camera[:, :1],
    root_available=torch.tensor([True, False, True]),
    camera_parameters=inputs.camera_parameters[:, :1],
    camera_to_reference=torch.eye(4).expand(3, 1, 4, 4),
    image_to_heatmap=inputs.image_to_heatmap[:, :1],
    joint_heatmaps_u8=inputs.joint_heatmaps_u8[:, :1],
    joint_heatmap_confidence=inputs.joint_heatmap_confidence[:, :1],
    is_right=inputs.is_right[:, :1],
    mano_pose_samples=inputs.mano_pose_samples[:, :1],
    mano_betas=inputs.mano_betas[:, :1],
    observation_valid=inputs.observation_valid[:, :1],
    pair_valid=torch.tensor([[False], [True], [True]]),
    read_motion_deltas=no_motion,
)
single_track = select_single_view_track(single, hand)
middle = single_track.rows[1]
print(middle.candidate_available, middle.pose_valid, bool(middle.finger_estimate.valid))
```

预期为 `False False True`。这三个值对应三个不同阶段。

1. **建候选。** 当前行同时需要 `root_available` 和 `observation_valid[:,0]`。中间行缺平移，因此没有候选，不能选择 anchor 或取得它的朝向。
2. **组装整手。** `pose_valid` 直接沿用候选可用性。该行的完整姿态与 `anchor_root_translation_reference` 保持 NaN，`TrackResult.root_estimate` 和 `pose_estimate` 均为 `None`。
3. **估计五指。** 同一身份段内，前后两行相隔约 0.067 秒，满足 0.3 秒的插值跨度。[五指 UKF/URTS](../steps/pose_filtering/offline_filter.py)对 15 个累计 root-relative 因子给出估计。只有有候选的行才把手指换回局部旋转写入最终姿态，缺根行仅保留 `finger_estimate` 诊断。

## 哪些证据能跨行使用

`identity_segment_ids` 同时限制手形拟合、Motion 连接和五指平滑。每个连续身份段单独编号。上例若把最后一行放到新身份段，中间行就没有同段右端观测，不能再把它解释为双端插值。检查 [source 编码](temporal-offline.md#读懂滤波诊断)可区分插值和尾部预测。

| 阶段 | 单视角处理 |
| --- | --- |
| 手形 | 每段汇集授权 beta，缺 root 的行也能参与拟合。`shape_estimate.diagnostics` 中保留的行号映射回整轨输入 |
| 候选 | 初始池保留所有源假设，省去跨视角插值。投影评分后的[重采样](shared-algorithms.md#一行如何得到-200-个候选)仍可在同一视角的假设间插值 |
| Motion | [块回调](data-contracts.md#motion-来源顺序)只读两端有候选、同身份且授权的入边。增量已在源相机参考系，无需跨相机共识。非零权重时所选边的来源分保存在路径诊断中 |
| 路径与滤波 | 先选择整手 anchor 和条件五指，再固定 root 平移与朝向，只平滑手指。没有 root 或整手姿态滤波开关 |

入口接受与[离线参数表](temporal-offline.md#调整参数)同默认值的 `motion_weight`、`bandwidth_rad`、三个批量或分块参数，以及重采样数量和种子。`motion_edge_batch_size` 同时决定按多少个入边位置组织一次读取，实际请求行数可能更少。
