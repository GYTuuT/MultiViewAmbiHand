# SynGraspXL 的 JPEG 键与合成时间

这里没有 `metadata/frame_names`。reader 枚举 H5 中完整的 JPEG 键，按字典序建立全局行表。核对两份文件时保留分片、比例、对象、序列、相机和帧的完整路径。同名 `seq` 或同列相机在其他序列中可能指向不同的图像。

## 产物与读取依赖

正式数据集包含 6,000 条序列和 480,000 张 JPEG，全部作为同一训练来源。通过 `PROJECT_PATH_MANAGER.syngraspxl.root` 传入数据根，frame 和 temporal 接口从根目录下的 `H5Annotation/SynGraspXL_GroundTruth_packed.h5` 读取标注，从 `rendered/` 读取对应图像。H5 和 JPEG 即为读取所需的全部输入。

直接检查指定标注文件时，调用 `open_syngraspxl_ground_truth_reader(annotation_h5_path, dataset_root)`。reader 使用 H5 的完整图片键定位数据根下的图像。

读取接口以只读方式消费正式产物。数据根的 `reproducibility/syngraspxl_p5.tar.gz` 保存生产脚本和来源清单，`reproducibility/RESTORE.md` 说明如何使用保留的合成资产补渲染或重建本次发布集。

## 正式数据使用示例

从仓库根运行，使用已安装的正式 H5、对应 JPEG 和默认 15 FPS。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER as paths
from data.SynGraspXL import SynGraspXLFrameDataset, SynGraspXLTemporalChunkDataset

frames = SynGraspXLFrameDataset(paths.syngraspxl.root, num_hypotheses=1)
chunks = SynGraspXLTemporalChunkDataset(
    paths.syngraspxl.root,
    chunk_size=16,
    memory_capacity=6,
    num_hypotheses=1,
)
try:
    print(frames[0]["image"].shape)
    print(frames.reader.frame_name(frames.index.annotation_index(0)))
    print(chunks.coverage)
    print(chunks.chunk_metadata(1)["current"]["frame_indices"])
finally:
    frames.reader.close_h5_handle()
    chunks.reader.close_h5_handle()
```

正式数据共有 480,000 行、24,000 条连续轨迹。无时间增强且 `chunk_size=16, memory_capacity=6` 时，产生 48,000 个 chunks、480,000 个 current 目标和 456,000 个段内相邻转移。每条轨迹第一块的 current 为 11–26 帧。第二块的 history 为 21–26 帧，current 为 27–30 帧，剩余 current 槽位为 padding。

## 图片身份与物理结构

本数据集的 H5 **没有 metadata 子树和 split 清单**。全局身份表只存在于读取器与索引的内存中。这是通用 GroundTruth 磁盘 metadata 布局的特例。

```text
rendered/shard_<NNN>/<scale>/<object_uid>/seq_<id>/
  camera_<NN>/frame_<NNN>.jpg/
    camera    float32 (25,)
    hand      float32 (167,)
```

完整图片键同时是数据根相对 JPEG 路径。reader 初始化时从每个 H5 相机组直接枚举 JPEG 子键，按完整路径的字典序排序。`annotation_idx` 是该表的全局行号。H5 中的图片键决定成员，camera 与 hand 载荷在读取样本时打开。

`SynGraspXLDatasetIndex.from_frame_names(annotation_h5_path, reader.frame_names)` 直接从已排序的图像键生成下表中的字段，无需再次读取 H5。

| 内存字段 | 语义 |
| --- | --- |
| `annotation_indices` | 当前局部 `sample_idx` 到全局 `annotation_idx` 的 int64 映射 |
| `frame_names` | 当前局部行对应的完整 JPEG 键 |
| `sequence_names` | 全局序列表，名称保留 `rendered/shard/scale/uid/seq_id` 完整前缀 |
| `view_names` | H5 实际出现的 `camera_XX` 名称，按数值 ID 排序。每序列不另编号 |
| `frame_indexmap` | int64 `(N,3)`，序列表索引、相机表索引、原生帧号 |

每条序列包含原生 **11–30** 帧和从 40 台相机中选出的四个视角。全量索引形成 6,000 个 `(20, 4)` 多视角矩阵。相机组合随序列而定，用 `index.view_names[int(index.frame_indexmap[i, 1])]` 查第 `i` 行的相机名。

`.select()` 保留原全局行号、序列及相机表。原生缺口切分单视角连续片段。`multiview_sample_groups` 保留每个时刻实际选中的视角。`multiview_sequence_sample_indices` 在序列、原生帧缺口或视角集合改变时切分为 `(T,V)` 矩阵，不填充、不丢弃合法子集。frame 的 `decimation` 在每个连续相机片段内从首帧固定相位取样，保留原生身份。

全局行号在同一 H5 内稳定。跨 H5 产物使用完整图片键关联样本。

## camera 与 hand 布局

| camera 切片 | 字段 | shape 与语义 |
| --- | --- | --- |
| `[0:9]` | `intrinsics` | `(3,3)`，实际输出图片的像素内参 |
| `[9:25]` | `camera_to_world` | `(4,4)`，OpenCV 相机到减去 scene_center_source 后的合成场景系，平移米制 |

| hand 切片 | 字段 | shape 与语义 |
| --- | --- | --- |
| `[0]` | `is_right` | bool，当前生产均为右手 |
| `[1:43]` | `joint2d` | `(21,2)`，自然关节序、原图像素中的数学投影 |
| `[43:106]` | `joint3d` | `(21,3)`，自然关节序、OpenCV 相机系米 |
| `[106:154]` | `mano_pose` | `(48,)`，MANO 参数序的绝对轴角弧度，根已变换到相机系 |
| `[154:164]` | `mano_shape` | `(10,)`，source MANO shape |
| `[164:167]` | `mano_trans` | `(3,)`，相机系 root 米制位置，用于 `set_root_as_origin=True` 解码 |

渲染模型分为 ARMANO 和 NIMBLE，两路标签均使用 **source MANO**。NIMBLE 拟合残差保留，不能将其原生 shape/joints 替换为监督。生产时 finger mean 已加一次，reader 不再叠加。只有根旋转随相机变换，其余局部 MANO 旋转保持不变。自然关节序和 MANO 参数序不能混用。

行点表示下，`P_scene = P_camera @ R_c2w.T + t_c2w`。同序列四视角可还原到共同的合成场景系，不同序列的场景系不承担共同世界坐标权威。

## 单手监督与时间假设

`SynGraspXLFrameDataset` 没有 split、hand_type、背景或左手镜像参数。默认只做确定性 crop-resize，按需使用 `augment_pipeline=("geometric","color","noise")`。RGB 和灰度 JPEG 均由 `read_image_rgb` 解码成三通道，模型输出为标准十六键。`num_hypotheses` 轴重复完整 GT。所有已存储的手都有完整 MANO 标签，源逐关节标注位按全真处理，`joint_supervision_valid` 检查原图和最终 crop 的投影支持，不另生成 `joint_vis` 或 AmbiHand 假设库。

`SynGraspXLTemporalChunkDataset` 固定训练角色，每个 sequence/camera/right 是一条独立轨迹。原生相邻帧连续，缺口切段。history 只来自本段在当前遍历方向上的先前帧。输出、padding、共享窗口增强与 seed/set_epoch 语义见 [temporal-chunks](../temporal-chunks.md)。

归档没有记录能还原采样率的时间戳或导出配置。时序入口默认假定 15 FPS，可显式传入 `fps`。例如改为 30 时，同样的 20 帧仍形成相同的基础窗口，帧间秒数减半。启用随机 stride 后，可选的时间间隔也会改变。

## 运行依赖与验证

公开入口加载共享的帧、时序、监督和[邻近场读取模块](../../_base/interaction_proximity.py)。后者从 `data.scripts.build_proximity_field.proximity_field_h5` 导入存储接口。普通读帧无需执行构建脚本或安装邻近场文件。[独立导入检查](../../../tests/data/SynGraspXL/test_h5_interface.py)的允许列表尚未包含这些共享模块，检查失败时可先核对具体模块名。其他临时数据检查和右手 MANO 资源见[测试指南](../../../tests/docs/data/groundtruth.md#syngraspxl)。

[读取器](../../SynGraspXL/dataset_reader_h5.py) · [单帧实现](../../SynGraspXL/dataset_frame.py) · [时序实现](../../SynGraspXL/dataset_temporal.py)
