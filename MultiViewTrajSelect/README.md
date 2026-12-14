# MultiViewTrajSelect

给定同一只手在各帧、各相机下的多组 MANO 姿态假设，`MultiViewTrajSelect` 从中选出一条姿态轨迹。热图衡量候选与图像的吻合程度，相邻帧的旋转增量（Motion）衡量动作是否连贯。选择器先确定整手姿态作为基准（anchor），再允许每根手指从其他候选中取值，最后按运行模式滤波。

调用前需要把同一只手、同一采集时刻和同一物理相机的观测对齐。选择器接收内存中的 CPU 张量，保留缺测行，返回 CPU 结果。若只有二维 root 位置，可先做[多视角三角化](docs/root-triangulation.md)。

## 选择入口

| 已有数据与使用条件 | [公开入口](__init__.py) | 输出时机与可用信息 |
| --- | --- | --- |
| 多视角整段录像，可以读取后续观测 | [select_offline_track](docs/temporal-offline.md) | 一次返回 `TrackResult`，可利用段内前后观测平滑 root 平移和整手姿态 |
| 多视角逐行到达，需要边拍边输出 | [OnlineTrackSelector](docs/temporal-online.md) | 每次 `push()` 返回零到多条 `RowSelection`，两级路径各有等待窗口，发布后不回改 |
| 单个源相机，有预测的米制 root 平移 | [select_single_view_track](docs/single-view.md) | 一次返回 `TrackResult`，保留预测平移和 anchor 的 root 朝向，只平滑五指 |

## 运行一条三帧轨迹

在仓库根目录使用项目 Python 环境。`HandModel` 同时加载左右手，因此即使本例只解码右手，`PROJECT_PATH_MANAGER.mano_model_dir` 下也要有 `MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl`。示例使用 CPU、float32 和针孔相机，无需录像、数据集或预测模型权重。

首次调用会加载[原生 MANO](../common/docs/mano.md#原生推理后端)、[旋转转换](../common/utils/geometry/rotation_conversions_native.py)和[时间滤波](../common/utils/filtering/native/__init__.py)各自的库。若库缺失或无法加载，本地自动构建需要 C++ 编译器、Ninja 和相应构建目录的写权限，使用 CUDA 构建还需要匹配的 Toolkit。`HandModel` 和 `OnlineTrackSelector` 都可设置 `device`、`dtype` 和 `mano_backend`。`mano_backend="torch"` 只切换 MANO 解码，旋转转换和默认滤波仍使用原生算子。

下面两台相机朝向相同，第二台沿参考系 x 轴偏移 0.1 米。静止的 root 在参考系中为 `(0, 0, 1)` 米，因此在第二台相机中为 `(-0.1, 0, 1)` 米。刻意去掉中间帧的第二路空间观测，保留三帧的 root 测量。均匀热图和相同姿态用来观察缺测处理，无需区分候选优劣。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" - <<'PY'
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from MultiViewTrajSelect import HandModel, MultiviewTrackInputs, select_offline_track
from ProjectPathManager import PROJECT_PATH_MANAGER


def no_motion(row):
    raise AssertionError(f"Unexpected Motion request for row {row}")


hand = HandModel(str(PROJECT_PATH_MANAGER.mano_model_dir))
extrinsics = torch.eye(4).repeat(3, 2, 1, 1)
extrinsics[:, 1, 0, 3] = 0.1
intrinsics = torch.tensor([[32., 0., 16.], [0., 32., 16.], [0., 0., 1.]])
root_reference = torch.tensor([0., 0., 1.])
identity = torch.tensor([1., 0., 0., 0.])
inputs = MultiviewTrackInputs(
    seconds=torch.arange(3, dtype=torch.float64) / 30,
    root_segment_ids=torch.zeros(3, dtype=torch.long),
    camera_parameters=intrinsics.expand(3, 2, 3, 3),
    camera_to_reference=extrinsics,
    root_translation_camera=root_reference - extrinsics[:, :, :3, 3],
    root_observation_quality=torch.ones(3),
    image_to_heatmap=torch.eye(3)[:2].expand(3, 2, 2, 3),
    joint_heatmaps_u8=torch.full((3, 2, 21, 32, 32), 255, dtype=torch.uint8),
    joint_heatmap_confidence=torch.ones(3, 2, 21),
    is_right=torch.ones(3, 2, dtype=torch.bool),
    mano_pose_samples=identity.expand(3, 2, 1, 16, 4),
    mano_betas=torch.zeros(3, 2, 10),
    observation_valid=torch.tensor([[True, True], [True, False], [True, True]]),
    pair_valid=torch.zeros(3, 2, dtype=torch.bool),
    read_motion_deltas=no_motion,
)
track = select_offline_track(inputs, hand)
for row in track.rows:
    print(row.row_index, row.candidate_available, row.pose_valid)
PY
```

最后三行依次是输入行号、是否有候选、最终姿态是否有效。

```text
0 True True
1 False True
2 True True
```

第 1 行只有一路空间观测，无法建立多视角候选。第 0、2 行相隔约 0.067 秒，处于同一物理段，默认离线滤波能补出中间姿态。`pair_valid` 全为假，所以没有 Motion 回调，也没有跨行路径约束。把调用改为 `select_offline_track(inputs, hand, pose_filter_enabled=False)`，中间一行就会变成 `1 False False`。

各专题中标明接续本例的 Python 片段都可以插在上面最后一行 `PY` 之前，和本例一起运行。可以继续查看[中间帧的平移与姿态来源](docs/temporal-offline.md#读懂滤波诊断)，或把输入改成[单视角](docs/single-view.md#缺根行为什么仍有五指估计)比较同一行的结果。

## 接入真实观测

1. 按[输入与结果契约](docs/data-contracts.md)准备相机、热图和假设，分别确定空间观测、root 测量和相邻帧 Motion 的可用性。Double Sphere 标定需在构造资源时传入 `projection_model=DoubleSphereCamera`，相机类来自 `common.utils.geometry.camera_models`。
2. 两个整轨入口可以复用同一个 `HandModel`。在线实例自行持有模型和状态，流结束时要收集 [`flush()` 的尾部结果](docs/temporal-online.md#结束或续接一条流)。
3. 重建前分别检查[姿态、平移和手形](docs/data-contracts.md#哪些行可以重建三维手)。可沿[实际调用链](docs/architecture.md)查看工作台如何保存原始观测与估计。

要解释某个候选为何胜出，读[从候选到路径](docs/shared-algorithms.md)。需要复现数值结果或比较两套实现时，读[测试指南](../tests/docs/MultiViewTrajSelect/README.md)。
