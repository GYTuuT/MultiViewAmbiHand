# HRDexDB Human 的视频帧与标注帧

HRDexDB Human 使用 441 段、94 类物体及 56,942 个同步时点。每个时点保留相机 `22645026`、`22684210`、`22684737`、`23028333`、`23029839` 的 JPEG，对应 284,710 个视角帧。模型接口按每个视角帧返回一只右手。

视频帧号用于定位 JPEG，`annotation_frame_id` 用于查找对应的 MANO 和物体标注。二者通过 `frames.csv` 关联。视频帧 `00002` 是第二个采样时刻，名义时间为 `2/30` 秒。不能把 JPEG 顺序号直接作为源标注号。

## 读取右手和对应物体

数据根由 `PROJECT_PATH_MANAGER.hrdexdb` 定位。Reader、frame 和 temporal 读取数据根下的 `human_jpeg_1024x768_15fps_q90/` 与 `H5Annotation/HRDexDB_GroundTruth_packed.h5`。H5 内含物体几何，原版 `assets/mesh/<object>/<object>.obj` 供构建使用。

从仓库根运行。这里 `mode="test"` 关闭训练增强，成员仍由传入的 `index` 或全量索引决定。需要独立验证集时应自行选择成员。输出中的 `ori_ind` 可以用来回查时序块里每一张真实图像。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from data.HRDexDB import HRDexDBFrameDataset, HRDexDBTemporalChunkDataset
from ProjectPathManager import PROJECT_PATH_MANAGER

root = PROJECT_PATH_MANAGER.hrdexdb.root
frames = HRDexDBFrameDataset(root, mode="test", num_hypotheses=1)
truth = frames.reader.read_ground_truth(frames.index.annotation_index(0))
obj = frames.reader.read_object_model(truth["obj"]["object_id"])
sample = frames[0]
chunks = HRDexDBTemporalChunkDataset(root, 4, 2, mode="test", num_hypotheses=1)
chunk = chunks[0]
print(sample["image"].shape, chunk["ori_ind"])
frames.reader.close_h5_handle()
chunks.reader.close_h5_handle()
```

Reader 使用进程本地只读句柄，按全局行读取 H5 和独立 JPEG。`HRDexDBDatasetIndex.all(...).select(...)` 可传给 frame 或 temporal 的 `index`。共享增强根据 mode 启用，成员由当前 index 决定。物体网格可从 reader 或 `fetch_frame_data(i, get_obj=True)` 按需读取。标准模型批次保持定长手部张量。

## 几何与时序

源 21 关节为仓库自然序，构建时转换到 OpenCV 相机坐标并用 JPEG 的 K 做针孔投影。原生右手使用 `smplx` 指尖，MANO 根旋转左乘相机旋转，指节保留源局部转角，root 平移来自相机系第 0 关节。物体变换由世界到相机矩阵左乘本地物体到世界位姿。物体使用与本地发布位姿配套的原版模型。

五视角共享原始偶数视频帧号。名义段内时间是源帧号除以 30，随机 stride 按成品 JPEG 的 15 FPS 选帧，按序列和相机分轨，缺少采样时点或整手无原图投影支持时断段。支持标记描述几何范围，遮挡质量仍以源数据为准。

## 物理结构

```text
metadata/
  frame_names                     UTF-8   (N,)
  frame_indexmap                  int64   (N, 3)
  annotation_frame_id             int64   (N,)
  frame_hand_valid                bool    (N,)
  sequence_names                  UTF-8   (S,)
  view_names                      UTF-8   (5,)
  camera                          float32 (S, 5, 25)
  object_ids                      UTF-8   (M,)
  object_models/<object_id>/
    source_path                   UTF-8   scalar
    verts                         float32 (Nv, 3)
    faces                         int32   (Nf, 3)
<object>/<sequence>/rgb/<serial>/<video_frame_id:05d>.jpg/
  hand                            float32 (167,)
  obj                             float32 (17,)
```

- `frame_names` 同时是相对 JPEG 根的路径和 H5 帧组路径。`frame_indexmap` 的列为序列索引、视角索引、原始视频帧号。标注文件身份另由 `annotation_frame_id` 给出。
- `camera` 每个序列／视角包含 JPEG 内参 `[0:9]` 及相机到世界齐次矩阵 `[9:25]`。
- `hand` 包含右手标记 `[0]`、JPEG 像素 `joint2d[1:43]`、相机系米制 `joint3d[43:106]`、完整轴角 `mano_pose[106:154]`、`mano_shape[154:164]`、相机系米制 root `mano_trans[164:167]`。原始手 OBJ 只用于验证重建。
- `obj` 包含 `object_ids` 索引 `[0]` 与米制物体到相机变换 `[1:17]`。同一个 canonical 网格只存一次，保留原版模型的原点和轴向，顶点单位米，三角面索引以 0 起算。
- 数组按行优先展平。 `frame_hand_valid` 表示至少一个关节的坐标有限、深度为正且投影在原始 JPEG 内。

## 构建与使用

重建当前五路 H5 时，将数据根内的 `source/HRDexDB_Human_sampled_annotations.tar.gz` 解包到工作目录，令 `HRDEXDB_HUMAN_ROOT` 指向解出的 `human/`。压缩包保留现有 56,942 个采样时点的原始标注。每段 `frames.csv` 将 JPEG 的视频帧号连接到 `hand/mano_params/<annotation_id:05d>.json` 及 `object_6d/pose_<annotation_id:06d>.txt`。构建器使用已缩放的序列内参、Exo 外参和注册的右手 MANO 模型完成校验。输出原子替换至 `H5Annotation/HRDexDB_GroundTruth_packed.h5`。试建通过 `sequence_names` 指定序列和独立输出位置。

```bash
restore_dir=$(mktemp -d)
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
root="$("$PYTHON" -c 'from ProjectPathManager import PROJECT_PATH_MANAGER; print(PROJECT_PATH_MANAGER.hrdexdb.root)')"
tar -xzf "$root/source/HRDexDB_Human_sampled_annotations.tar.gz" -C "$restore_dir"
OMP_NUM_THREADS=2 HRDEXDB_HUMAN_ROOT="$restore_dir/human" \
  /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_h5_anno/build_h5_annotations_HRDexDB.py
```

重新抽帧、增加视角或恢复未采样时点时，从官方发布恢复对应的原始 Human 输入。 [官方数据下载](https://github.com/snuvclab/HRDexDB#dataset-download)

[JPEG 导出与标定缩放](../building.md#图像与后处理脚本) · [临时源验证](../../../tests/docs/data/groundtruth.md#hrdexdb)

[读取器](../../HRDexDB/dataset_reader_h5.py) · [单帧实现](../../HRDexDB/dataset_frame.py) · [时序实现](../../HRDexDB/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_HRDexDB.py)
