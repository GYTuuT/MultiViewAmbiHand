# EgoEMG 的三路图像、拟合与物体

正式 `EgoEMG/H5Annotation/EgoEMG_GroundTruth_packed.h5` 对应 100 段、11 个 session 和 11 名受试者的裁剪版 JPEG。每段含 450 个 15 Hz 配对时刻，按 ShowEE、D455 `263122302431`、D455 `253822301731` 顺序展开。每时刻三张 JPEG，合计 135,000 行。完整 H5 可作为训练来源，划分可按受试者或 session 选择。

## 一个配对时刻有三种时间

| 要回答的问题 | H5 字段 | 用法 |
| --- | --- | --- |
| 这张图属于哪个训练时刻 | `frame_target_timestamps_us` | 15 Hz 公共网格，同一时刻三路共享。减去片段起点后换算成秒 |
| 设备何时拿到图像 | `frame_camera_timestamps_us` | 按设备计算与目标的偏差，结合 `frame_camera_continuity_segments` 识别断点 |
| 动捕拟合来自何时 | `frame_mocap_timestamps_us` | 结合 `frame_mocap_rows` 检查对应关系。缺少动捕行时为 `-1` |

三列均以 UTC 微秒记录。窗口选帧按目标网格，时间差按步数计算，与整数微秒时间戳之差可能相差不到一微秒。

## 读取同一个时刻的三台相机

正式 H5 路径使用 `PROJECT_PATH_MANAGER.egoemg.annotation_dir`，运行时只需配套的 packed H5 和 JPEG。`source/selected_clips.h5` 属于原分辨率构建阶段。 [构建命令](../building.md#egoemg-packed-h5-构建) [回归命令](../../../tests/docs/data/groundtruth.md#egoemg)

从仓库根运行。`rows` 保存同一目标时刻的三个局部行。示例取得绑定网格并打印三路的物体位姿有效位。当前集合没有逐帧物体位姿，因此三位均为假。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from data.EgoEMG import (
    EgoEMGDatasetIndex,
    open_egoemg_ground_truth_reader,
)
from ProjectPathManager import PROJECT_PATH_MANAGER

paths = PROJECT_PATH_MANAGER.egoemg
annotation = paths.annotation_dir / "EgoEMG_GroundTruth_packed.h5"
index = EgoEMGDatasetIndex.all(annotation)
first_clip = index.select_members(clip_id=index.sequence_names[0])
rows = first_clip.multiview_sequence_sample_indices()[0][0]
reader = open_egoemg_ground_truth_reader(annotation, paths.root)
try:
    observations = [reader.read_ground_truth(first_clip.annotation_index(int(i))) for i in rows]
    mesh = reader.read_object_model(observations[0]["object_id"])
    print(len(rows), [item["object_pose_valid"] for item in observations])
finally:
    reader.close_h5_handle()
```

## 相机、双手与物体

- Reader 的 `joint2d` 在当前配套 JPEG 的畸变像素域。正式版每个 session 和视角共用一个偶数宽高的裁剪框，内参主点减去框的左上角坐标，焦距和畸变沿用原值。ShowEE 使用四系数 `equidistant` 和随帧变化的外参。两台 D455 使用五系数 `opencv`，原画幅按 session 分为 1280×720 和 640×480。`camera_to_world` 为逐图像标定，`world_to_camera` 由其求逆。通过 `T_exo_from_world @ T_world_from_ego` 得到该配对时刻的 ego→exo 外参。不同 session 的世界系独立。
- 双手 `joint3d` 在 OpenCV 相机系，单位米，按仓库 21 点自然序排列。构建以右 canonical MANO 加一次右手均值、左侧局部 X 反射和发布的世界放置矩阵为权威。`mano_pose` 是完整轴角，根在相机系，十五个手指保持局部 MANO 参数序。`mano_shape` 为原始逐时刻 beta，`mano_trans` 是解码 root。两侧指尖顶点统一为 `(745,317,444,556,673)`。对未镜像左手用 `fix_left_shapedirs=True` 与上述顶点，或将其镜像到右模型后解码。
- 有限的已配对拟合可作为诊断数据读出。`frame_hand_valid` 按手、视角独立取联合质量标记与源图可裁剪支持的交集。裁剪资格至少要求两个不同位置的正深度关节落入源图。正式版的固定框覆盖合格手在源图内的关节，沿用该资格掩码。遮挡可见性需要另行判断。Frame／Temporal 在同轴整流后取当前 JPEG 的关节支持与训练裁块内支持的交集，左手使用 `flip_left_hand=True` 时输出按右 MANO 约定。

- 对象依次经选片实例、session `object_id`、对象索引和 mesh manifest 解析。`read_object_model(object_id)` 提供已绑定的米制三角网格。V1 的逐时刻物体位姿覆盖为 0/45,000，reader 的 `obj=None`、`object_pose_valid=False`。网格坐标仍可用于后续有可信配准的轨迹。

## 文件布局

每个图像键形如 `sequences/<clip_id>/rgb/<device>/<frame_id:06d>.jpg`。全局行顺序为 clip、段内帧号 `0–449`、相机。下面 `N=135,000`、`S=100`、`C=11`、`O=19`、`A=10`，试建时维度随选段变化。

```text
metadata/
  frame_names                         UTF-8 (N,)       根相对 JPEG 键
  frame_indexmap                      int64 (N,3)      clip、view、段内帧号
  sequence_names                      UTF-8 (S,)       clip ID
  view_names                          UTF-8 (3,)       设备名
  session_names                       UTF-8 (C,)       session ID
  sequence_session_indices            int64 (S,)       clip → session
  sequence_subject_ids                UTF-8 (S,)       受试者 ID
  sequence_start_timestamps_us        int64 (S,)       clip UTC 起点
  output_fps                          int64 scalar     15
  frame_target_timestamps_us          int64 (N,)       配对目标时钟
  frame_camera_timestamps_us          int64 (N,)       原相机时钟
  frame_mocap_timestamps_us           int64 (N,)       拟合时钟，缺失为 -1
  frame_source_camera_rows            int64 (N,)       相机流逻辑行
  frame_source_video_ordinals         int64 (N,)       MP4 显示帧序号
  frame_camera_continuity_segments    int32 (N,)       原相机连续区间
  frame_mocap_rows                    int64 (N,)       源动捕行，缺失为 -1
  frame_hand_native_valid             bool (N,2)       双模型有效且无插值
  frame_hand_quality_pass             bool (N,2)       准备阶段的联合质量标记
  frame_fit_residual_mm               float32 (N,2,2)  两手 × 两模型拟合残差
  frame_hand_valid                    bool (N,2)       命名手训练资格
  frame_object_valid                  bool (N,)        物体位姿资格，V1 全 False
  camera_calibration/<session_id>/<device>/
    intrinsics                        float64 (3,3)    配套 JPEG K
    distortion_model                  UTF-8 scalar     equidistant / opencv
    distortion                        float64 (4|5,)   原镜头畸变
    image_size_wh                     int64 (2,)       配套 JPEG 宽、高
    source_image_size_wh              int64 (2,)       裁剪前宽、高，裁剪版字段
    crop_xyxy                         int64 (4,)       原图半开像素框，裁剪版字段
  object_ids                          UTF-8 (O,)       采集对象 ID
  object_names                        UTF-8 (O,)       对象类名
  object_asset_indices                int64 (O,)       对象 → asset
  sequence_object_indices             int64 (S,)       clip → 对象
  sequence_object_instance_ids        UTF-8 (S,)       session 内实例 ID
  asset_ids                           UTF-8 (A,)       网格资产 ID
  object_models/<asset_id>/
    verts                             float32 (Va,3)   原资产坐标，米
    faces                             int32 (Fa,3)     三角面顶点索引
    source_path                       UTF-8 scalar     原资产相对路径
<JPEG frame key>/
  camera                              float64 (16,)    逐图像 T_world_from_camera
  hand_left                           float32 (125,)   可选的左手拟合
  hand_right                          float32 (125,)   可选的右手拟合
  obj                                 float32 (16,)    预留，V1 无此载荷
```

手向量顺序为 `is_right[1] | joint3d[63] | mano_pose[48] | mano_shape[10] | mano_trans[3]`。左右列依次为左、右，残差列依次为 MANO、UmeTrack，两个模型的残差均为毫米。UTC 时钟为微秒。矩阵行主序存储，使用列向量几何约定。`obj` 的预留语义为资产坐标到相机坐标的刚体变换。

[读取器](../../EgoEMG/dataset_reader_h5.py) · [单帧实现](../../EgoEMG/dataset_frame.py) · [时序实现](../../EgoEMG/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_EgoEMG.py)
