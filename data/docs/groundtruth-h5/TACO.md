# TACO 的四路 exo 与手持物体

按手部动作查图时，先定位序列和视频序号 `t`。例如第一帧的 JPEG 名为 `000000.jpg`，手部数组取第 0 项，物体 PKL 用 `00001`。再用相机序列号选视角。按物体查位姿时要保留 `tool` 和 `target` 的角色，即使它们共用同一份模型。

## 读取左手与时序目标

从仓库根运行。正式训练子集含 634 条序列、138 类和 397,004 张 JPEG。以下代码读取已安装的 H5 和图像，打印首张图的全局行和首块的真实行及补齐标记。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.TACO import TACOFrameDataset, TACOTemporalChunkDataset

root = PROJECT_PATH_MANAGER.taco.root
frames = TACOFrameDataset(root, hand_type="left", num_hypotheses=1, augment_pipeline=())
chunks = TACOTemporalChunkDataset(root, 4, 2, hand_type="left", num_hypotheses=1)
try:
    truth = frames.reader.read_ground_truth(frames.index.annotation_index(0))
    sample = frames[0]
    chunk = chunks[0]
    print(frames.index.annotation_index(0), chunk["ori_ind"])
finally:
    frames.reader.close_h5_handle()
    chunks.reader.close_h5_handle()
```

## 分层接口与时序

`TACOGroundTruthReader` 提供全局 `frame_name`、`get_image_path`、`read_image`、`read_ground_truth`、`read_object_model`，H5 句柄按进程延迟打开，序列化时丢弃。`read_ground_truth` 返回 camera、hand_left、hand_right、obj。对象增加 roles 与 object_ids。`read_image` 返回原始 uint8 RGB `(376,512,3)`。

`TACODatasetIndex.all/select/decimate` 只处理身份与资格。局部 sample_idx 经 annotation_indices 映射到全局行。抽稀保留所选 ordinal 的全部已有视角。按时刻返回变长组，一致视角集时可取 `(T,V)`。成员选择不会补齐缺失相机。

`TACOFrameDataset` 返回[单帧字段](../frame.md)，无 AmbiHand 候选或物体变长模型张量。多假设重复当前完整 GT。`augment_pipeline=()` 关闭单帧随机增强，`fetch_frame_data(..., get_img=False)` 不读图。原图支持与裁剪后支持相交，crop 黑边不能使原图外关节重新有效。

`TACOTemporalChunkDataset` 组合共享 `_TemporalChunkDataset`，按 `(sequence,view,hand)` 分轨。仅相邻原生 ordinal 且选定手有效时连接。基础布局中每个合格 current 恰好覆盖一次，尾部 padding `ori_ind=-1`，history 严格在遍历前缀，支持共享增广、反向、历史缩短、窗口偏移和随机 stride。`source_fps=30`，sample metadata 增加 `frame_times_s=ordinal/30`。chunk intervals 使用选中观测的名义间隔。没有实测时间戳或自动多视角融合。

完整 H5 作为两条 mixture 的训练来源，注册 `TACO-right` 与 `TACO-left`，左手启用镜像并保留原生左形状基。时序训练沿用标称 30 FPS 的采样网格。权重和预算见 [访问预算](../mixtures.md)。

## 输入与几何

构建输入为当前 634 条、138 类 resized V1 子集的原始标注与 JPEG。运行时仅需 `PROJECT_PATH_MANAGER.taco.root` 下的 JPEG 和 packed H5，以及公共 MANO 资产。构建成员由 `selection/selected_sequences.csv` 决定，不重新抽样、不截短模态。四视角依次为 `22139911、22139909、22139946、22139905`。四路 exo 外参在序列内固定，均为 world→camera。`camera_to_world` 是对应矩阵的逆，保留各序列源世界系。

JPEG ordinal `t`、NPY 第 `t` 项、PKL 键 `f"{t+1:05d}"` 按发布方索引约定关联。检查原始长度及完整 JPEG 成员，不用截帧制造等长。此索引关系及长度一致不证明曝光同步或标定精度。名义时间为 `t/30` 秒。

源 `hand_joints.npy` 是米制、世界坐标、左右顺序 `(left,right)` 的自然 thumb-to-pinky 21 关节，直接作为三维权威。来源 README 声称 index-first，与生产代码 `_JOINT_REORDER` 和真实非零 beta 解码结果不符。接口按实际自然序读取，不再重排。`hand_pose` 是完整 48 维轴角，保持 MANO 参数序，不加均值。相机转换只复合根旋转，指节局部旋转不变。`mano_trans` 为相机系 root 位置。

TACO 使用未修正左形状基，解码必须设置 `fix_left_shapedirs=False`，指尖采用 side-specific `manopth`。左右源 beta 独立保留。左手镜像后的 `is_right=False` 表示仍按原生左资产解码，再反射几何。真实非零 beta 序列验证覆盖首、中、末帧，开启左基修正会改变其标注几何，不能为了形状对称直接打开。

RGB 与投影沿用官方示例的 K 针孔口径，不根据 `distCoeff` 对现有 JPEG 再次矫正。官方 exo 渲染器和当前镜像 overlay 都采用无畸变针孔投影。仅凭标定 JSON 含 `distCoeff` 不能确定已发布视频应再次去畸变。H5 额外保留四路 exo 源系数，顺序与视角表一致。原始标定与 JPEG 不修改。

每帧对象固定为 `(tool,target)` 两个跟踪角色，模型 ID 可相同，仍保留两个实例。`*_cm.obj` 顶点乘 `0.01` 后以米嵌入 H5。源 object-to-world 位姿与 camera 外参复合为 object-to-camera。不居中、不改变模型轴系。

## Packed 物理布局

```text
metadata/
  frame_names                   UTF-8 (N,)       数据根相对 JPEG 路径
  frame_indexmap                int64 (N,3)      sequence / view / video ordinal
  frame_hand_valid              bool (N,2)       left/right 原图投影支持
  sequence_names                UTF-8 (S,)       <triplet>/<sequence>
  view_names                    UTF-8 (4,)       四台 exo serial
  view_roles                    UTF-8 (S,4)      全部 allocentric
  sequence_calib_status         UTF-8 (S,)       来源质量记录
  source_intrinsics             float32 (S,4,3,3)
  source_distortion             float32 (S,4,5)  顺序对应 view_names
  image_size                    int64 (2,)       [512,376]，W/H
  object_ids                    UTF-8 (M,)
  object_model_paths            UTF-8 (M,)
  object_models/<id>/verts       float32 (V,3)    canonical 米制顶点
  object_models/<id>/faces       int32 (F,3)
images/exo/<triplet>/<seq>/<serial>/<t:06d>.jpg/
  camera                        float32 (25,)
  hand_left                     float32 (125,)
  hand_right                    float32 (125,)
  obj                           float32 (34,)
```

camera codec 为 K 的 9 值和 camera_to_world 的 16 值。hand codec 为 is_right 1、joint3d 63、mano_pose 48、mano_shape 10、mano_trans 3。obj 为 tool/target 模型索引 2 值和两份 4×4 变换 32 值。三类载荷、类型与解码均由 `TACO/dataset_reader_h5.py` 独立持有，逐帧投影、图像支持与物体变换由 `TACO/frame_ops.py` 持有。builder 与接口不引用其他具体数据集包，仅复用公共 `common` 工具及 `data` 共享基类。

`frame_hand_valid` 表示至少一个关节有限、正深度且投影在原图内。不是官方遮挡、可信度或逐帧标定资格。完整出画行在 reader/index/frame 中保留且为无效，在 temporal 中断段并排除监督。已删除的两条 `bad_hand_pose` 不再进入 H5。builder 若在输入清单重新发现它们的序列级标记则拒绝，不静默跳过。相机级 `bad` 只在被标记相机与保留四路交集非空时拒绝。

## 安装内容与重建

正式 H5 验收后，数据根中的 `Hand_Poses/`、`Allocentric_Camera_Parameters/`、`Object_Poses/` 与 `Object_Models/` 已删除，共 5,226 个文件、7,973,461,012 字节。当前保留 `images/`、`H5Annotation/`、`selection/`、`video_manifest.csv`、`preparation_report.json` 和 `README.md`。Reader、frame 与 temporal 从 H5 读取双手、相机、物体位姿和全部 154 个米制 canonical 网格，不访问已删除目录。`metadata/object_model_paths` 保留原始来源路径，其指向的 OBJ 不再是运行依赖。

`preparation_report.json` 的 `annotations` 记录清理前的原始准备数量和长度，`original_annotation_cleanup` 记录已删除的安装副本，`source_download_cleanup` 与 `temporary_artifact_cleanup` 记录下载源和临时产物清理。这些是来源记录，不表示文件仍安装。`source_root`、`selection_root` 及 `video_manifest.csv` 中的源路径均为历史位置。原始下载 ZIP、解压视频、重复 MANO 压缩包和下载元数据已删除。正式公共 MANO 资产保留。H5 覆盖当前四 exo 接口，不是所有源文件和其余八台相机标定的逐字节归档。

重建 H5 前须重新下载 TACO 发布的 `Hand_Poses.zip`、`Allocentric_Camera_Parameters.zip`、`Object_Poses.zip` 与 `object_models_released.zip`，本地已无保留归档。按正式数据根 `selection/selected_sequences.csv` 的 `sequence_id`，恢复前三个归档中的所选序列到同名目录。再按 H5 `metadata/object_ids`，将 `object_models_released/<id>_cm.obj` 恢复到 `Object_Models/<id>_cm.obj`。保持 JPEG、原始目录名和清单成员不变，再运行构建命令。构建器不会自动下载、恢复或删除原始文件。重新准备 JPEG 还需要对应 RGB 发布视频。

## 恢复标注后的正式构建

入口配置为构建脚本内 `H5AnnotationBuildConfig`，输出 `PROJECT_PATH_MANAGER.taco.annotation_dir / "TACO_GroundTruth_packed.h5"`。构建按序列加载原始标注，canonical mesh 只写一次。成功后原子替换，失败保留旧 H5。试建可用 `build_taco_ground_truth(root, separate_annotation_dir, sequence_names=(... ,))`，不要用小样本覆盖正式目标。正式 H5 包含 634 条序列、397,004 个视角帧。网页生成时使用的两序列、2,068 行独立试建 H5 已在验收后删除。

```bash
OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_h5_anno/build_h5_annotations_TACO.py
```

## 验证与源质量限制

[临时数据的测试](../../../tests/docs/data/groundtruth.md#taco-h5-与四层接口)覆盖相机、镜像与时间一致性。以下数字为安装时的记录。[子集选择与排除记录](../building.md#taco-resized-v1-子集准备)说明为何不能用原始下载清单替代最终成员。

当前安装只保留四路 exo。2,536 路序列视频对应 397,004 张 JPEG，共用手部／物体标注、154 个对象模型及所用 exo 标定均保存在 H5 中，原始安装副本已清理。已删除 99,251 张 ego JPEG、1,268 个 ego 相机标注文件及旧的五视角试验 H5 和可视化缓存。本地原始下载归档和解压视频也已删除。正式 `selection/` 内的历史补选／排除记录保留。当前 H5 构建与读取路径均只处理四路 exo。

离线网页生成时使用的两条真实验证序列为 `(brush, brush, bowl)/20230927_027` 与 `(cut, spatula, plate)/20230917_021`，当时的四视角小样共 2,068 行。当时的网页记录了单帧和时序输出与 reader 几何的一致性。其中数值检查不代表全部 634 条源标注质量合格，也不证明相机曝光同步。

本次正式 H5 为 1,379,724,669 字节。已核对全部 634 个序列的 `(T,4)` 视角／ordinal 分组，以及磁盘上全部 397,004 张 JPEG 的成员与字节数。真实几何抽查覆盖 23 条序列、首中末帧和全部四相机，共 276 行，源关节相机转换、MANO FK、相机往返及物体变换最大坐标差均小于 `2.4e-7 m`。默认正式路径的左右 frame 与 temporal 首中末读取通过。30 current／4 history 下，左手 temporal 覆盖 396,989 行、右手覆盖 393,222 行。分别因原图无关节投影支持排除 15 和 3,782 行，这些行仍保留在 reader/index/frame 中，不作为源标注质量结论。

## 接口验证网页的历史记录

安装验收曾在 `_cache/taco_interface_visualization_20261117_215205/index.html` 生成两序列快照，包括 48 张单帧图板、8 段时序展示及 `report.json`。当前工作树未找到该网页、原生成脚本或模板。历史报告里的行号属于已清理的试建 H5，不能直接套到正式文件。

抽查时按原生左资产解码，再反射顶点并翻转面绕序。物体使用同一裁剪相机旋转和反射。报告核对了 MANO FK、裁剪相机变换、二维投影、物体可见像素和历史帧对应。`interface_status=PASS` 只覆盖这些接口检查，`source_alignment_status=INCONCLUSIVE` 表示源标注质量仍未全面判定。零物体像素也可能由遮挡或出画造成。

[读取器](../../TACO/dataset_reader_h5.py) · [单帧实现](../../TACO/dataset_frame.py) · [时序实现](../../TACO/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_TACO.py)
