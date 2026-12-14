# WildValidation 的三视角双手伪标注

这里的参考姿态来自 [CustomMultiview](../CustomMultiview/README.md) 的双手 Temporal Offline 估计。分数表示预测与离线估计的一致性。关节有图像投影支持，也可能被物体遮挡或存在拟合误差。默认[测试汇总](mixtures.md#解释测试指标)分别报告 `WildValidation-right/<metric>` 和 `WildValidation-left/<metric>`，两者都不计入常规汇总。

## 读取单手、同步观测和真实间隔

从仓库根用项目 Python 运行。只需要 `PROJECT_PATH_MANAGER.wild_validation.root` 下的 `images/` 与 `H5Annotation/WildValidation_PseudoLabels_packed.h5`。原始采集和推理结果无需重新加载。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from data.WildValidation import WildValidationFrameDataset, WildValidationTemporalChunkDataset

frames = WildValidationFrameDataset(hand_type="left", flip_left_hand=True)
chunks = WildValidationTemporalChunkDataset(hand_type="right", chunk_size=8, memory_capacity=7)
try:
    sample = frames[0]
    views = next(chunks.iter_multiview_clip(0))
    print(sample["image"].shape, sample["is_right"].item())
    print([view["view_name"] for view in views])
    print(chunks.chunk_metadata(0)["frame_intervals_s"])
finally:
    frames.reader.close_h5_handle()
    chunks.frame_dataset.reader.close_h5_handle()
```

单帧返回 `(3,256,256)` 的手部裁剪。这里显式镜像左手，`is_right` 仍为 `False`。两个独立接口默认都不镜像，默认混合测试配方显式镜像左手。`iter_multiview_clip` 返回同一物理时刻的三张图及两只手，`chunks[0]` 则沿一台相机的一只手取窗口。时序按帧号连续性和该手资格切段，实际间隔由相邻公共时间之差给出。

## 怎样追溯到原始图像

[读取器](../WildValidation/dataset_reader_h5.py)用 `annotation_index(frame_name)` 把根相对 JPEG 键转换成全局行。`read_pseudo_labels(row)` 返回双手、相机、公共时间、各路时间和原始来源。H5 用按行排列的数组存储标注。

| 位置 | 对齐方式与内容 |
| --- | --- |
| `metadata/frame_indexmap` | `(N,3)` 依次为片段、来源限定的相机和原生处理帧号。`frame_timestamps` 与 `view_timestamps` 分别记录公共秒数和视角秒数 |
| `clips/` | 记录来源、采集组、序列、父录制或动作、受试者、时间窗、参考相机与选择阶段的机位 |
| `cameras/` | `metadata/camera_indices` 选择对应的裁剪内参和相机到参考系的米制变换 |
| `hands/left`、`hands/right` | 各为 `(N,125)`，顺序为侧别、63 个相机系自然序关节坐标、48 个轴角分量、10 个形状系数、3 个 root 平移分量。长度用米，角度用弧度 |
| `metadata/joint_support`、`metadata/frame_hand_valid` | `(N,2,21)` 和 `(N,2)`，手轴先左后右。源图和保存画幅都支持的关节才计入，任一关节受支持即可得到手级有效位 |

## 片段与取景范围

当前集合共 50 段，每段 5 秒，8,571 个物理时刻、25,713 张 JPEG。源帧率约为 30 或 60 FPS，等长时间窗中的行数可以不同。

| 来源 | 片段数 | 选择条件 |
| --- | ---: | --- |
| ego | 17 | 取 `cam_0/2/4` 或 `cam_1/3/5`，使用 145° 水平视场和 25° 下俯的虚拟针孔，外参包含虚拟光轴旋转 |
| 手机 | 12 | 取固定三路，排除 legacy。data1015 先按物品动作选窗口，再选合格受试者 |
| rig | 14 | 从 `cam_0/1/2/4/5/6/7` 取三路，fruit 派生组按父录制时间去重 |
| ZED/RealSense | 7 | 取一台 ZED 和两台 RealSense，沿用迁移时的对应关系 |

每段每路使用固定画幅。准备阶段取双手图内投影框的 1.25% 和 98.75% 分位数，按长边扩方并加边距，覆盖率低于 95% 时改取全范围扩方。保存的 512×512 RGB 与内参使用同一仿射变换。安装记录中最低关节取景覆盖率为 99.33%，交互场景通过同步抽帧审核。模型还会在该画幅上进行单手裁剪。

[定向测试](../../tests/data/WildValidation/)使用临时 JPEG 和 H5，从仓库根运行 `OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/data/WildValidation`。
