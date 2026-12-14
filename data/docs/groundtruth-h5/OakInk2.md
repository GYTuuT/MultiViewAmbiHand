# OakInk2 的动捕帧号与移动相机

同一张图有两个与时间相关的整数。`frame_indexmap` 第三列的 `fid` 用于找原始动捕时刻和相机外参，`frame_image_indices` 用于确认 RGB 观测是否相邻。两张图的 `fid` 相差 4 并不自动说明 RGB 相邻。第一人称相机随帧运动，不能把第一帧的外参套给整段。

## 读取左手与第一段轨迹

在仓库根运行，使用 `PROJECT_PATH_MANAGER.oakink2.root` 下的正式 H5 和 JPEG。两次取样都打印对应的全局行。若起始手完全出画，首个时序目标可能晚于单帧第 0 行。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.OakInk2 import OakInk2FrameDataset, OakInk2TemporalChunkDataset

frames = OakInk2FrameDataset(PROJECT_PATH_MANAGER.oakink2.root, hand_type="left", num_hypotheses=1, augment_pipeline=())
try:
    native = frames.reader.read_ground_truth(frames.index.annotation_index(0))
    sample = frames[0]
    print(frames.index.annotation_index(0), sample["image"].shape)
finally:
    frames.reader.close_h5_handle()

chunks = OakInk2TemporalChunkDataset(PROJECT_PATH_MANAGER.oakink2.root, 4, 2, hand_type="left", num_hypotheses=1)
try:
    metadata = chunks.chunk_metadata(0)
    sample = chunks[0]
    print(sample["ori_ind"], metadata["frame_intervals_s"])
finally:
    chunks.reader.close_h5_handle()
```

## 时序、资格与时间边界

`OakInk2TemporalChunkDataset` 组合 frame 与 `_TemporalChunkDataset`。按 `(sequence,serial,hand_type)` 分轨，只有原始 RGB ordinal 相邻且 mocap fid 差不超过 8 才连段。选定手完全出画或间隔大于 8 都断段。8 tick 是两个标称 RGB 周期的保守训练策略，不是官方掉帧标注。当前全部源时刻有 175 处超过阈值。关闭时间增强、遍历一次基础布局时，每个有效 current 目标恰好覆盖一次，段尾 padding 的 `ori_ind=-1`。左右手资格互不替代。

`chunk_size` 与 `memory_capacity` 计观测数。`ori_ind` 寻址原生 JPEG 全局行，`frame_indices` 仍是 mocap fid。`sample_metadata` 增加只读 `frame_times_s=fid/120`。`chunk_metadata` 用实际选中 history/current 的 fid 重算正的 `frame_intervals_s` 与 `effective_fps`。这些是标称 120 Hz 动捕网格时间，不是测得曝光时间。`source_fps=30` 是标称视频速率。

例如两张 RGB 图连续且 `fid` 从 100 变成 108，若手有效，仍能连接，报告间隔为 `8/120` 秒。改成 109 就另起一段。随机 stride 按 30 FPS 的视频网格选帧，时间再按选中的动捕编号计算。

## 输入、成员与身份

builder 读取数据根下 `anno_preview/*.pkl`、`data/<sequence>/<serial>/<fid:06d>.jpg`、`object_raw/align_ds/<object_id>/*.{obj,ply}`，MANO 模型由 `PROJECT_PATH_MANAGER.mano_model_dir` 提供。默认枚举全部已安装 pickle，也可通过构建函数的 `sequence_names` 指定子集。不依赖下载 CSV，不把 `recommended/optional` 选择标签解释为实验划分。

当前本机范围为从官方发布内容选取的 42 序列代表性子集，包含初始 30 段和补充 12 段，并非完整官方数据。数据根 README 和 provenance 保存两份原始选择清单、42 段合并清单、精确下载路径、任务指标与复现步骤。名单中的 rank、recommended/optional 仅是选择来源记录。当前共 154,895 个四视角时刻、619,580 个 JPEG 行、98 个引用物体／部件模型。全部安装数据均为训练数据，接口只支持 `mode="train"`。builder 只生成 `H5Annotation/OakInk2_GroundTruth_packed.h5`，不生成或依赖划分清单。

一个全局 `annotation_idx` 对应一张 JPEG，帧键为根相对图像路径。同图像的命名双手共用这一行。`frame_indexmap` 三列是 `(sequence_idx, view_idx, 原始 mocap fid)`，`frame_image_indices` 另存 `frame_id_list` 中的 RGB ordinal，二者不能互换。行按序列、fid、相机 serial 顺序生成。序列表与 serial 表排序，物体表按构建时首见顺序建立。扩充源后应完整重建，整数表编号不保证跨重建不变，依赖它们的观察与缓存应同步重新生成。

## 几何语义

- `raw_mano` 的 wxyz 四元数表达完整 16 关节旋转，不叠加 MANO mean。MANO 使用 root 为原点、米制、原始左右形状基（`fix_left_shapedirs=False`）。源 `tsl` 是世界系 root 位置。
- 指尖采用 `manopth` 约定。按拇、食、中、无名、小指的顺序，右手零基顶点为 `(745,317,444,556,673)`，左手为 `(745,317,445,556,673)`。输出 21 关节为自然序，pose 的 16 个旋转保留 MANO 参数序。
- `cam_extr[role][fid]` 是 world→OpenCV-camera。`camera_to_world` 保存其逆。每个视角、每个 fid 独立读取，第一人称相机不固定到首帧。
- 令外参为 `[Rc,tc]`，则 `Jc=Jw @ Rc.T+tc`，`Rroot_c=Rc @ Rroot_w`，十五个手指局部旋转不变。`mano_trans=Jc[0]`。不采用 H2O3D 的 OpenGL 翻轴、特殊指尖或 SHB 帧偏移。
- 每个物体／部件保留独立身份和变换，`T_camera_object=cam_extr @ obj_transf[object_id][fid]`。规范网格使用原始坐标，不重居中、缩放或复制到每帧。
- 本地 MANO 资产具有未镜像的左形状基，公开预览路径不自动修复。这不证明发布方原始拟合资产是否修复。保留源 beta 与公开解码语义，不擅自改基或强制两手 beta 相同。左手镜像后保持 `is_right=False`，供原生左侧解码路由使用。

## 读取图像与手部样本

`OakInk2GroundTruthReader` 提供全局 `read_ground_truth`、`read_image`、`get_image_path`、`read_object_model`，句柄由 `ProcessLocalH5HandleMixin` 按进程延迟打开。`OakInk2DatasetIndex` 只读 metadata，提供 all/select/decimate。模型数据集从完整 H5 创建索引。子集保留原 annotation_idx、RGB ordinal 和手部资格。抽稀保留所选物理时刻的全部已有视角。

`multiview_sample_groups` 返回每个实际物理时刻的变长局部行数组。`multiview_sequence_sample_indices` 在序列视角集一致时返回 `(T,V)`，不承诺均匀时间。视角集合不一致时拒绝矩形组织，调用方改用变长组。不会补齐或丢帧制造四视角。

`OakInk2FrameDataset` 继承共享单手模板，输出 [模型单帧字段](../frame.md#模型单帧样本契约)。仅有 `mode="train"`，默认读取全部 H5 行并启用配置的训练增强。传入 `augment_pipeline=()` 可关闭单帧随机增强，得到确定性裁剪。`fetch_frame_data(..., get_img=False)` 不读图片。原图支持掩码与变换后支持域相交，原图之外的点不会因落入 crop 黑边重新有效。假设重复完整 GT，不生成 AmbiHand 候选或物体变长模型张量。原始双手和物体由 reader 读取。

## 物理布局

帧内只存 packed 向量，reader 恢复逻辑字段。共享网格保存在 metadata 中。

```text
metadata/
  frame_names                   UTF-8 (N,)       JPEG 路径
  frame_indexmap                int64 (N,3)      seq / serial / mocap fid
  frame_image_indices           int64 (N,)       原始 RGB ordinal
  frame_hand_valid              bool (N,2)       left / right 原图支持资格
  sequence_names                UTF-8 (S,)
  view_names                    UTF-8 (V,)       physical serial
  view_roles                    UTF-8 (S,V)      各序列 cam_def 角色
  image_size                    int64 (2,)       [848,480]，W/H
  object_ids                    UTF-8 (M,)
  object_model_paths            UTF-8 (M,)       原模型相对路径
  object_models/<id>/verts      float32 (Vo,3)   对象原坐标，米
  object_models/<id>/faces       int32 (Fo,3)
data/<sequence>/<serial>/<fid:06d>.jpg/
  camera                        float32 (25,)
  hand_left                     float32 (125,)
  hand_right                    float32 (125,)
  obj                           float32 (1+17K,)
```

| 载荷 | 段布局 | 解码字段 |
| --- | --- | --- |
| camera | K 的 9 值、camera_to_world 的 16 值 | `intrinsics (3,3)`、`camera_to_world (4,4)` |
| hand | is_right 1、joint3d 63、pose 48、shape 10、trans 3 | bool 侧别、自然序 `joint3d (21,3)`、完整轴角 `mano_pose (48,)`、`mano_shape (10,)`、root `mano_trans (3,)` |
| obj | 数量 1、模型索引 K、变换 16K | `object_indices (K,)`、`object_ids`、`transforms (K,4,4)` |

相机与手部 codec 复用现有 OakInk 的同义向量。对象 codec 属于 OakInk2。源没有官方 joint_valid、pose_valid 或遮挡标注，H5 不制造这些字段。`frame_hand_valid` 仅表示至少一个关节有限、正深度且投影处于原图中。完整出画拟合仍保留。人体与 raw_smplx 不写入产物。

## 从源数据重建

从仓库根运行。源只读，完整训练 H5 成功后原子替换，不安装划分清单。试建使用独立的临时源／输出目录，不将小样本写到正式目标。

PNG 源到 JPEG 的复现函数为 `data.scripts.convert_oakink2_png_to_jpg.convert_dataset`，显式接收源、目标、并发和 overwrite 参数，保留原始相机与 fid，使用 quality=95、4:4:4 和 optimize=True。用法见数据根 README。转换回归运行 `tests/data/scripts/test_convert_oakink2_png_to_jpg.py`。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_h5_anno/build_h5_annotations_OakInk2.py
```

[测试与准备条件](../../../tests/docs/data/groundtruth.md#oakink2-与离线图像转换)

[读取器](../../OakInk2/dataset_reader_h5.py) · [单帧实现](../../OakInk2/dataset_frame.py) · [时序实现](../../OakInk2/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_OakInk2.py)
