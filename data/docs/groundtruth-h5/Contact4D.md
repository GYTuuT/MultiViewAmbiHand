# Contact4D 的五视角鱼眼图像

读取已安装的 `H5Annotation/Contact4D_GroundTruth_packed.h5` 和配套 JPEG 时，先区分原图、保存的图像与模型输入。原图为 3840×2160，保存的 JPEG 已按相机裁剪和缩放，模型还会对单手区域做针孔整流。用原图内参直接投影到 JPEG 会产生系统偏移。

6 个 session 共 60 段、17,406 个源时刻、87,030 张图。每段五路顺序为右侧、右前、正面、左前、左侧。跨 session 对齐时查 `sequence_view_indices` 对应的真实 `camNN` 名称。

## 读取可裁剪的左手

从仓库根用项目 Python 运行。示例读取首个合格左手样本，并用它的全局行回查同一张图。输出 `False` 表示保留左手资产侧。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.Contact4D import Contact4DFrameDataset

frames = Contact4DFrameDataset(
    PROJECT_PATH_MANAGER.contact4d.root, hand_type="left",
    flip_left_hand=True, augment_pipeline=(), num_hypotheses=1,
)
try:
    row = frames.index.annotation_index(0)
    sample = frames[0]
    print(frames.reader.frame_name(row), sample["is_right"].item())
finally:
    frames.reader.close_h5_handle()
```

`Contact4DDatasetIndex` 保留全局行映射及两列手部资格。`multiview_sample_groups()` 按源时刻组织各段选定顺序的视角。视角完整时 `multiview_sequence_sample_indices()` 返回各段的矩形矩阵。`decimate()` 按物理时刻抽稀。

Frame 每次返回一只手，按对应侧的几何裁剪资格选行。先对局部区域做鱼眼到针孔重采样，保持相机坐标轴，再执行共享裁剪与增强。`fetch_frame_data(..., get_img=False)` 可仅取几何。逐关节源标注位缺省为真。`joint_supervision_valid` 同时检查缩放前保留 RGB 矩形、整流画布和最终 crop。左手开启镜像时，图像、关节与旋转同步翻转，`is_right=False` 继续指派左资产。传入 `augment_pipeline=()` 可取得固定裁剪。

`Contact4DTemporalChunkDataset(root, chunk_size, memory_capacity, hand_type=...)` 按序列、相机和手侧分轨，几何资格缺口和源帧号缺口均断段。`source_fps` 默认为发布 JPEG 的 20 FPS，训练时可在连续段内启用随机 stride，`frame_times_s` 为 `(source_frame_id-1)/source_fps` 的标称相对秒。`ori_ind` 对齐 reader 全局行，padding 置 `-1` 并使用假有效位。

## Exo JPEG 裁剪与缩放

数据根的 `exo_image_crops.json` 记录每个 session × 相机相对于原图的半开裁剪区间 `[left, top, right, bottom)`。缩放后同时记录各组 JPEG 的 `output_image_wh`。

`frame_source_intrinsics` 和原图半开裁剪矩形共同决定源支持。成品内参按缩放后的像素中心变换写入 `camera`，读取时直接使用。先检查图像与 H5 是否属于同一次裁剪，再检查局部整流和模型裁剪。

## H5 布局

每张 JPEG 占一个全局行。以下 `N` 为图像行数，`S` 为序列数，`V` 为不同相机标签数，所有逐手列依 `left, right` 排列。

| H5 路径 | 形状与类型 | 内容 |
| --- | --- | --- |
| `metadata/frame_names` | `(N,)` UTF-8 | 根相对 JPEG 键 |
| `metadata/frame_indexmap` | `(N,3)` int64 | `sequence_idx, view_idx, source_frame_id`，源帧号从 1 开始 |
| `metadata/sequence_names` | `(S,)` UTF-8 | `session/sequence` |
| `metadata/view_names` | `(V,)` UTF-8 | 真实 `camNN` 标签 |
| `metadata/sequence_view_indices` | `(S,5)` int64 | 各段五台相机的有序索引 |
| `metadata/image_size` | `(2,)` int64 | 原图 `[width,height]` |
| `metadata/frame_image_sizes_wh` | `(N,2)` int64 | 二次裁剪缩放后的 JPEG 宽高，按全局行排列 |
| `metadata/frame_image_crops_xyxy` | `(N,4)` int64 | 二次裁剪保留的原图半开矩形，按全局行排列 |
| `metadata/frame_source_intrinsics` | `(N,4)` float32 | 原图 `fx,fy,cx,cy`，供二次裁剪后核对原图关节支持 |
| `metadata/frame_hand_crop_valid` | `(N,2)` bool | 源拟合在安装 JPEG 中可形成有效裁剪 |
| `<frame_name>/camera` | `(24,)` float32 | `0:4` 为成品 JPEG 的 `fx,fy,cx,cy`（二次裁剪后），`4:8` 为 `k1,k2,k3,k4`，`8:24` 为逐帧 `camera_to_world (4,4)` |
| `<frame_name>/hand_left`、`hand_right` | `(221,)` float32 | `0:1` 原生侧别，`1:64` 相机系 `joint3d`，`64:208` 源拟合矩阵，`208:218` beta，`218:221` 源模型平移 |

`joint3d` 直接使用源 MANO `joints`，以自然序表达于 OpenCV 相机系，单位为米。原拟合根旋转和平移转换到相机系，手指保留原局部矩阵。Reader 将拟合矩阵投影到 SO(3) 后派生 `mano_pose`，以源关节的 root 作为训练 `mano_trans`。复现源拟合网格使用 `mano_fit_rot_mats`、beta 和独立的 `mano_model_trans`。左资产使用原生形状基 `fix_left_shapedirs=False`。

对真实标注抽样时，使用原生参数重建蒙皮网格，在网格上回归 16 个关节并取对应指尖顶点，可以复现存储的 21 点。训练解码器用 MANO 运动链骨架关节和 `manopth` 指尖构造 FK 目标。帧级和时序 mixture 都以 H5 中保存的源关节构造样本。

已安装的 MANO 与逐帧 Exo 标定没有原生帧、手或关节有效位。`frame_hand_crop_valid` 要求源拟合有限，且至少两个正深度关节投影在安装 JPEG 内，并形成非零针孔裁剪范围。Reader 保留几何不可裁的源拟合，源缺侧返回 `None`。

## 构建与输入

正式接口读取 `H5Annotation/Contact4D_GroundTruth_packed.h5` 和裁剪缩放后的 Exo JPEG。源 MANO、全身姿态、逐帧相机标定及下载批次清单集中保存在数据根的 `source/Contact4D_Exo_sampled_annotations.tar.gz`。归档也包含选相机和裁剪清单的副本。原始 session 图像压缩包可按归档内的 `download_selection.json` 从 Hugging Face 恢复。

恢复源标注用于核对拟合与标定时，以下命令会向数据根解包 `processed_data`，已有同名文件可能被覆盖。先核对目标。仅恢复标注无法重新生成现有的成品 JPEG。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
contact4d_root="$("$PYTHON" -c 'from ProjectPathManager import PROJECT_PATH_MANAGER; print(PROJECT_PATH_MANAGER.contact4d.root)')"
tar -xzf "$contact4d_root/source/Contact4D_Exo_sampled_annotations.tar.gz" \
  -C "$contact4d_root" --wildcards 'session_*/*/processed_data'
```

当数据根存在 `exo_image_crops.json` 时，H5 构建器会导入 `_rundir.Contact4D.exo_images._image_crops`，用裁剪参数更新标定。当前工作树已清理该工具，重建前还需恢复它。读取成品 H5 和 JPEG 不依赖该工具。

- `exo_camera_selection.json` 提供每段成员和 session 的五路有序相机，使用各 session 的 `names` 与 `full` 键确定相机顺序与序列身份。
- `processed_data/mano/<frame>.npy` 提供世界系源 MANO 拟合。用 `processed_data/camera_params/<cam>/rgb.npz` 的 `frame_ids` 对齐逐帧标定，图像键为 `<session>/<sequence>/exo/<cam>/images/<frame>.jpg`。

[接口测试](../../../tests/docs/data/groundtruth.md#contact4d)使用临时数据核对鱼眼重采样、原生左手镜像与时序缺口。

[读取器](../../Contact4D/dataset_reader_h5.py) · [单帧实现](../../Contact4D/dataset_frame.py) · [时序实现](../../Contact4D/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_Contact4D.py)
