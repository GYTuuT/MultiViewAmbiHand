# 多视角在线选择与发布时间

每个 [OnlineTrackSelector](../select_online.py) 负责一只物理手。按原生采集秒递增调用 `push(OnlineRowInputs)`，收集它返回的全部 `RowSelection`。返回列表可能为空，也可能包含多行。按 `row_index` 把结果放回原始帧，按 `release_row_index` 判断发布时算法已经看到哪一行。发布后的结果保持不变。

## 为什么设置一帧滞后却要等两帧

`lag_frames=L` 控制[每一级路径求解](../ops/path_solvers/fixed_lag.py)的前瞻行数。第一级要先确定整手 anchor，第二级才能固定这个 anchor，重算五指的条件投影并选路。连续有候选且有入边时，两级合计通常要等 `2L` 行。默认 `L=3`，在严格 30 Hz 采集下，六行相隔 0.2 秒，尚未计入计算耗时。采集间隔不均匀时，用发布行与原行的采集时间相减。

| `lag_frames=1` 的连续流 | 本次确定的 anchor 行 | 返回的 `row_index` | 对应的 `release_row_index` |
| --- | --- | --- | --- |
| `push(row0)` | 无 | 无 | 无 |
| `push(row1)` | 0 | 无 | 无 |
| `push(row2)` | 1 | 0 | 2 |
| `push(row3)` | 2 | 1 | 3 |
| `flush()` | 3 | 2、3 | 3、3 |

`L=0` 时两级都当行提交，仍会使用前一行已提交的选择和当前入边。断边会提前结束相应窗口，缺候选行还会连同之前的待发布结果一起交付。不要用 `push()` 的调用次数推断返回行号。

### 复现发布顺序

接续 [README 示例](../README.md#运行一条三帧轨迹)，重复使用第 0 行作为四次静止观测。首行没有入边，后面提供两台相机的单位旋转增量，保证路径连通。实际流中每次都应传入该行自己的[空间观测与外参](data-contracts.md#空间观测)。

```python
from MultiViewTrajSelect import MotionDeltaSamples, OnlineRowInputs, OnlineTrackSelector

selector = OnlineTrackSelector(str(PROJECT_PATH_MANAGER.mano_model_dir), lag_frames=1)
still = MotionDeltaSamples(
    root_delta=identity.expand(2, 1, 4),
    root_relative_delta=identity.expand(2, 1, 15, 4),
)
published = []
for t in range(4):
    row = OnlineRowInputs(
        seconds=t / 30,
        root_segment_id=0,
        root_reference=root_reference,
        root_observation_quality=torch.tensor(1.),
        camera_parameters=inputs.camera_parameters[0],
        camera_to_reference=inputs.camera_to_reference[0],
        image_to_heatmap=inputs.image_to_heatmap[0],
        joint_heatmaps_u8=inputs.joint_heatmaps_u8[0],
        joint_heatmap_confidence=inputs.joint_heatmap_confidence[0],
        is_right=inputs.is_right[0],
        mano_pose_samples=inputs.mano_pose_samples[0],
        mano_betas=inputs.mano_betas[0],
        observation_valid=inputs.observation_valid[0],
        pair_valid=torch.full((2,), t > 0),
        motion_deltas=still if t else None,
    )
    published.extend(selector.push(row))
published.extend(selector.flush())
print([(r.row_index, r.release_row_index) for r in published])
```

预期得到 `[(0, 2), (1, 3), (2, 3), (3, 3)]`。去掉 `flush()` 就只能收集到前两行。

## 一行在什么时候更新状态

**输入到达时**，选择器按当前授权视角更新手形，用 `root_reference` 和质量推进[因果 root 滤波](../steps/root_filtering.py)。root 可用且有至少两个空间视角时建立候选并保存投影快照。Motion 用完整物理相机轴上前后两组旋转对齐，即使零滞后也要保存上一行相机旋转。单共识时可以复用评分设备上的候选四元数端点。

**anchor 提交时**，`_advance_fingers` 使用原行的手形、候选、热图和相机进行条件评分。五指在 CPU 上批量推进，各指保留自己的已提交前驱。此时可释放投影快照，候选仍要留到五指提交。

**五指提交时**，`_emit_frames` 组合原始姿态，按该行的采集秒推进[因果姿态滤波](../steps/pose_filtering/online_filter.py)。例如，在行 2 发布的行 0，滤波时间仍为行 0 的时间。路径可用已到达的后续证据，姿态滤波只用按序提交的姿态。

### 缺测和断边

- root 质量为零时，默认 KF 可从最近一次正质量测量向前预测最多 0.3 秒。超过时限需要新测量初始化。关闭 `root_filter_enabled` 后只取正质量测量。
- 默认 `pose_filter_method="ukf_rts"` 在线执行因果 UKF，缺姿态观测时最多预测 0.3 秒，不做反向平滑。`"gaussian"` 使用过去三倍标准差内的数据，当前缺测返回空估计。右端观测到达后，短缺口的插值只用于之后的历史窗口。关闭 `pose_filter_enabled` 时直接使用真实组合姿态。
- `root_segment_id` 改变会切断路径，并在各自的推进时刻重启两种滤波。单独缺少 Motion 只断开路径。候选缺失时仍可能有有效姿态，使用前查[重建条件](data-contracts.md#哪些行可以重建三维手)。

在线的 Motion、重采样和姿态参数沿用[离线默认值](temporal-offline.md#调整参数)。在线构造器只暴露 `candidate_pair_block_size` 这一项分块参数，root 过程噪声由 `RootFilterStream` 使用默认值。

## 手形什么时候固定

[AdaptiveShapeStream](../steps/shape_calibration.py) 在没有观测时为 `unavailable`。一路授权视角就能给出暂定值 `provisional`。至少两路时才进入 `calibrating`，在最近 4 秒的有效时刻上做 Huber 拟合，尺度为 1 毫米。第一次拟合直接取中心，随后用时间常数 0.35 秒的指数平均跟随中心。

首次多视角更新后至少经过 1 秒、窗口内至少有 10 个多视角时刻、中心在至少 0.5 秒的稳定期内变化不超过 0.25 毫米，且输出离中心不超过 0.25 毫米，才进入 `frozen`。冻结后不再更新。每行持有当时的 `shape_estimate` 快照。`diagnostics` 中的 `window_support`、`center_change_mm`、`follow_gap_mm` 可用于判断哪个条件尚未满足。在线 `support_indices` 的视角序号对应当行筛选后的授权视角，回查物理相机时需映射回原掩码。

## 结束或续接一条流

| 操作 | 待发布行和时间状态 | 手形与行号 |
| --- | --- | --- |
| 同一只手切换参考系，改变 `root_segment_id` | 在新段重新连接路径并初始化滤波，继续收集每次返回的行 | 保留标定，行号继续递增 |
| `flush()` | 先提交剩余 anchor，再提交剩余五指，返回全部尾行。清除相机、Motion 端点、候选连接和滤波状态 | 保留标定和下一个行号，续接时保持采集秒递增，新路径另起段号 |
| `reset()` | 丢弃所有尚未发布的行，重建路径状态，清空滤波历史 | 清空标定，下一行从 0 开始 |

换手或采集时钟重新起算时，先把 `flush()` 的结果交给原轨迹，再调用 `reset()`。若对每行都调用 `flush()`，就会反复中断路径和滤波，无法观察正常的固定滞后行为。
