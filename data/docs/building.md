# 准备图像、真值和派生文件

已有成品时，先用[单帧示例](../README.md#读取一张图和对应的右手标注)或对应的[数据集专页](groundtruth-h5/README.md)验证能否读取。仅改变划分子集、训练权重或邻近场阈值时，可以直接复用现有标注。

| 需要解决的问题 | 入口与写入范围 |
| --- | --- |
| 从源标注生成真值 | [按来源准备输入](#按来源准备输入)，写入 `H5Annotation` 下的 H5 和适用的清单 |
| 准备 JPEG 或更新已有图像键 | [图像与后处理脚本](#图像与后处理脚本)，部分操作原地修改旧文件 |
| 添加逐顶点监督 | [正式邻近场](#手部邻近场正式构建)写入数据根，[试验文件](#手部邻近场小样本)写入缓存目录 |
| 重新收集直接评估的真值 | [评估缓存](../evaluation/README.md#重建已有缓存)，可用独立 `cache_dir` 隔离成员 |
| 迁移实拍图像、恢复录制或重新配对 | [CustomMultiview](../CustomMultiview/README.md)，由各来源的准备脚本生成候选目录 |

## 写入前先确认目标

- 从仓库根运行直接执行入口，使用 `/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python`。builder 的路径来自 `PROJECT_PATH_MANAGER.<dataset>.root` 和 `.annotation_dir`，后者为 `<dataset_root>/H5Annotation`。HO3Dv3-Mv 使用 `.ho3dv3` 的同一数据根与产物目录。
- Arctic、DexYCB、HO3Dv3、HO3Dv3-Mv、H2O3D 与 OakInk 的运行设置在文件内 `CONFIG`。HanCo、InterHand、ReInterHand、OakInk2 与 HOT3D 在 `main()` 内构造 `H5AnnotationBuildConfig`。图像转换与迁移使用各自的文件内配置，时间戳脚本使用文件内目标映射。并非每个脚本都提供同一种配置对象。
- packed 文件与 split 清单各自经临时文件原子替换。多文件产物在 HDF5 落盘后才安装清单，整个产物集合没有事务性提交保证。中途安装失败时可能已经替换部分文件，需要完成整套重建后再消费。契约变化时协调生产者与消费者并显式重建或覆盖。

**小规模构建也可能覆盖正式文件。** 先把标注和清单输出都指向独立目录，再限制帧数或序列。若图像键、全局顺序或几何变化，逐一核对已有的观测导出、邻近场、时间表及评估缓存。读取旧文件成功无法证明它们仍与本次构建对齐。

## 按来源准备输入

SynGraspXL 的正式 H5/JPEG 由 P5 合成流程生产，`data/SynGraspXL/` 只读消费。恢复生产代码和重建发布集的方法见数据根下的 `reproducibility/RESTORE.md`，代码随同目录的 `syngraspxl_p5.tar.gz` 归档。正式路径、H5 布局及读取示例见 [SynGraspXL 契约](groundtruth-h5/SynGraspXL.md)。

每行对应 `data/scripts/build_h5_anno/build_h5_annotations_<Dataset>.py`。H5 文件名和 split 路径均相对于上述 `.annotation_dir`。表中源文件相对于 `.root`，MANO 资产使用 `PROJECT_PATH_MANAGER.mano_model_dir`。这些 builder 消费已有输入，不负责生成所列的 `custom_annotations` 与候选姿态库。

| Dataset | 必需输入与前置步骤 | H5 文件 | split 清单 |
| --- | --- | --- | --- |
| Arctic | `splits_json/protocol_p1.json`、`protocol_p2.json`，`raw_seqs` 手/物体/ego 位姿，`meta/misc.json` 与物体模板，`custom_annotations` 的 AmbiHand 标签，左右 MANO。读图另需 `cropped_images` | `Arctic_GroundTruth_packed.h5` | `splits/{p1,p2}/{train,val}.txt` |
| DexYCB | `custom_annotations/indexmap_{train,val,test}.pkl`、逐帧 `labels_*.pkl`（含派生字段）与 `YCB_models_tiny.pkl`。读图需官方 JPEG 树 | `DexYCB_GroundTruth_packed.h5` | `splits/{train,val,test}.txt` |
| HO3Dv3 | 官方 train/evaluation 清单与 calibration，`custom_annotations/{train,evaluation}` 逐帧 pickle 及 `YCB_models_tiny.pkl`。train pickle 含 AmbiHand 字段 | `HO3Dv3_GroundTruth_packed.h5` | `splits/official/{train,evaluation}.txt` |
| HO3Dv3_Mv | 先构建当前 `HO3Dv3_GroundTruth_packed.h5`。另需 `calibration/<capture>/calibration/cam_orders.txt`。使用文件内七 capture 划分 | `HO3Dv3-Mv_GroundTruth_packed.h5` | `splits/HO3Dv3-Mv/{train,evaluation}.txt` |
| OakInk | `image/anno` 的 split JSON、`general_info`、`hand_j`、`obj_transf`，`image/obj` 网格。消费图像前完成 `image/stream_jpg` 转换 | `OakInk_GroundTruth_packed.h5` | `splits/{sp1,sp2}/{train,val,test}.txt` |
| HanCo | `meta.json`、`calib`、`xyz`、`shape`，以及每个入选时刻全部八视角的 `rgb` 与 `rgb_homo` JPEG | `HanCo_GroundTruth_packed.h5` | 无，成员资格在 build 时固定 |
| OakInk2 | 全部选定 `anno_preview/*.pkl`、对应四视角 JPEG、`object_raw/align_ds`、左右 MANO。只构建 RGB 对齐时刻，忽略人体 | `OakInk2_GroundTruth_packed.h5` | 无。完整 H5 全部用于训练 |
| Contact4D | Exo 选相机清单、从源标注归档恢复的 MANO NPY 和逐帧鱼眼 NPZ、选定 JPEG 树和已安装的裁剪坐标 | `Contact4D_GroundTruth_packed.h5` | 无。完整 H5 供训练索引选择命名手 |
| SHOW3D | `SHOW3D/` 的含 source_phase 的 `scenes.csv`、逐场景 `labels.jsonl`、`profile_mano.json`、22 种官方 `object_models/*.glb`，左右 MANO。消费前需已有 JPEG 树 | `SHOW3D_GroundTruth_packed.h5`，含对象几何 | 无。固定训练来源，源 split 列不参与构建 |
| EgoEMG | 原分辨率 JPEG、`source/selected_clips.h5`、V1 session／对象清单与 OBJ/PLY、右手 MANO | `EgoEMG_GroundTruth_packed.h5`，含绑定对象网格 | 无。按 clip、session 或 subject 选择 |
| HRDexDB | Human JPEG 树、`frames.csv`、右手 MANO、源姿态 JSON、物体位姿与 `assets/mesh` | `HRDexDB_GroundTruth_packed.h5` | 无，按序列选择 |
| TACO | 固定四路 exo JPEG、源手部 NPY、相机参数、物体位姿与 OBJ | `TACO_GroundTruth_packed.h5` | 无，使用固定子集 |
| H2O3D | 官方 `train.txt`、`evaluation.txt` 与两侧 `meta/*.pkl`。物体 pose 用于恢复外参，读图另需 RGB 树 | `H2O3D_GroundTruth_packed.h5` | `splits/official/{train,evaluation}.txt` |
| InterHand | `annotations/{train,val,test}` 的 COCO data、camera、MANO NeuralAnnot JSON，左右 MANO。builder 不读取图像，消费前需 `images` 树 | `InterHand_Single_GroundTruth_packed.h5` 与 `InterHand_Interact_GroundTruth_packed.h5` | `splits/{single,interact}/{train,val,test}.txt` |
| ReInterHand | 转换后的 Mugsy JPEG 树、`cam_params.json`、`mano_fits/params`、`frame_list.txt` 与左右 MANO。temporal 另需 `frame_list_orig.txt` | `ReInterHand_GroundTruth_packed.h5` | `splits/{train,test}.txt` |
| HOT3D | `train_aria/clip-*` 的逐帧 cameras/hands/hand_crops JSON、`__hand_shapes.json__` 与左右 MANO。builder 不读取图像，消费前需流 JPEG | `HOT3D_GroundTruth_packed.h5` | `splits/train.txt` |

Arctic、DexYCB、HO3Dv3、HO3Dv3-Mv、H2O3D、OakInk 的 `CONFIG["overwrite"]` 默认是 `True`，设为 `False` 时拒绝覆盖受检查的已有目标。HanCo、InterHand、ReInterHand 与 HOT3D 的入口直接原子替换目标，没有 overwrite 开关。配置中的 `max_frames_per_split` 或 `max_multiview_frames_per_split` 用于有界构建，但仍写入配置的正式目标名。试构建应将输出与 split 目录指向独立临时目录。

确认 Arctic 的 `CONFIG` 中输入、输出及覆盖范围后，可从仓库根执行下面的正式构建命令。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_h5_anno/build_h5_annotations_Arctic.py
```

HO3Dv3-Mv 按 `HO3Dv3` → `HO3Dv3_Mv` 的顺序构建。构建成功后，通过对应 `open_*_ground_truth_reader` 读取代表帧，并用对应 index 加载 split 清单核对帧名与全局行映射。读取示例见 [Arctic 读帧示例](../README.md#读取一张图和对应的右手标注)。正式使用前应确认本轮构建完成的成员范围，而不是以文件存在判断完整性。

OakInk2 使用 `PROJECT_PATH_MANAGER.oakink2`。已安装数据是官方发布内容的 42 序列代表性子集。数据根 README 与 provenance 保存初始 30 段、补充 12 段的原清单、合并成员、下载路径和任务指标。builder 单序列加载 pickle，默认 CPU MANO batch=512，成功后原子替换完整训练 H5，不生成划分清单。源保持只读。需要子集试建时通过 `build_oakink2_ground_truth` 指定 `sequence_names` 和独立输出目录。标称时间、原生左形状基与指尖约定及独立测试命令见 [OakInk2 契约](groundtruth-h5/OakInk2.md)。

SHOW3D 使用 `PROJECT_PATH_MANAGER.show3d`（`data_root/SHOW3D`），这里只保存从官方 train 挑选的 100 场景代表性子集。数据根 README 记录筛选规则、固定来源快照、完整序列清单、逐场景抽帧相位和复现步骤。`selection.csv`、`scenes.csv` 与 `provenance/` 保留成员、采样设置、原始索引及精确下载清单。十路 JPEG、对齐 JSONL、受试者 profile 和 22 个官方 canonical GLB 已准备完成。物体资产来源与许可保留在 `object_models/ATTRIBUTION.md`。H5 构建和接口读取直接消费该目录。

运行 `data/scripts/build_h5_anno/build_h5_annotations_SHOW3D.py`，文件内配置默认 CPU MANO batch=128、4 threads。逐场景读取准备 JSONL，并将 GLB canonical mm 顶点转换为 m 后嵌入 H5。builder 不联网或重新抽帧，完整 H5 成功后原子替换。图片目录与 H5 不是全局原子切换。小范围 `build_show3d_ground_truth(..., sequence_names=...)` 使用独立 annotation_dir。新契约与消费者一起更新后完整重建，不迁移旧无 mesh H5。真实 timestamp、外参／图片资格、修正左基和 smplx 指尖见 [SHOW3D 契约](groundtruth-h5/SHOW3D.md)。

## EgoEMG packed H5 构建

正式安装使用裁剪后的 JPEG 和配套 packed H5，两者应成对使用。原分辨率构建入口 `data/scripts/build_h5_anno/build_h5_annotations_EgoEMG.py` 需要原分辨率 JPEG、保存源帧映射和原生标注的 `source/selected_clips.h5`，以及 V1 发布数据中的对象清单与网格。输入齐备时可调用 `build_egoemg_ground_truth(dataset_root, release_root, annotation_path, clip_ids=...)`，在独立目录试建原分辨率 H5。

原始视频、JPEG 导出的默认选片清单及一次性裁剪工具已清理。若需从源重建裁剪版，须重新取得原始数据与匹配的选片索引，并恢复同步裁剪 JPEG 与 H5 相机参数的步骤。 [字段与用法](groundtruth-h5/EgoEMG.md)

## Contact4D Exo packed H5 构建

当前安装使用已构建的 `Contact4D_GroundTruth_packed.h5` 和成品 JPEG。源标注可从 `source/Contact4D_Exo_sampled_annotations.tar.gz` 恢复。成品 JPEG 的现有重建入口依赖已清理的一次性工具。 [源标注恢复命令及 H5 契约](groundtruth-h5/Contact4D.md#构建与输入)

## HRDexDB Human packed H5 构建

`build_h5_anno/build_h5_annotations_HRDexDB.py` 以五路 JPEG 的 `frames.csv` 连接源 MANO JSON 和物体位姿，再写入序列标定、手部与物体真值。当前采样的原始标注在数据根 `source/HRDexDB_Human_sampled_annotations.tar.gz` 中，解包后以 `HRDEXDB_HUMAN_ROOT` 指向解出的 `human/`。原版物体 OBJ 由构建器从数据根 `assets/mesh` 读取。 [重建与运行说明](groundtruth-h5/HRDexDB.md#构建与使用)

## TACO packed H5 构建

正式 H5 覆盖[固定子集](#taco-resized-v1-子集准备)的 634 条序列、397,004 行。读取成品只需 H5 和四路 exo JPEG。重建前先按 [TACO 安装记录](groundtruth-h5/TACO.md#安装内容与重建)恢复已清理的源标注和 OBJ，再选择[独立目录试建或正式构建](groundtruth-h5/TACO.md#恢复标注后的正式构建)。构建器核对四路 JPEG 的连续编号、NPY 长度和从 1 开始的 PKL 键，将米制物体网格写入 H5，成功后原子替换目标文件。

## 图像与后处理脚本

### 从视频导出图像

- EgoEMG 图像路径为 `sequences/<clip_id>/rgb/<device>/<frame_id:06d>.jpg`，段内帧号为 `0–449`，三路相机顺序为 ShowEE、D455 2431、D455 1731。正式安装包含 100 个 15 Hz 片段和与裁剪画幅配套的 H5。导出时以 `103_sess_20261016_191913_2276.811s` 替换了静态定位段 `001_sess_20261015_151524_164.837s`。该导出脚本不在当前工作树，不提供自动化回归入口。

- `export_hrdexdb_human_jpeg.py` 读取环境变量 `HRDEXDB_HUMAN_ROOT` 指向的原始 `human/` 目录，将五路 Exo 顺序解码后按源帧号 `0, 2, 4, …` 导出 1024×768、15 fps、JPEG q90。目标为 `PROJECT_PATH_MANAGER.data_root / "HRDexDB/human_jpeg_1024x768_15fps_q90"`。从仓库根用项目 Python 运行该脚本，已完成段在核对后复用。
- HRDexDB 产物中的 `<object>/<sequence>/rgb/<serial>/<video_frame_id:05d>.jpg`、`cam_param/` 和 `frames.csv` 共用序列身份。标定使用 2× 面积缩放的整数像素中心变换 `(u + 0.5) / 2 - 0.5` 及原始世界到相机外参。CSV 按时间点记录 `video_frame_id,annotation_frame_id,timestamp_s`，其中时间是源帧号除以 30 的段内相对秒。重新抽帧时从官方发布恢复原视频和源目录。 [官方数据下载](https://github.com/snuvclab/HRDexDB#dataset-download)

### 转换已有图像并更新图像键

- `convert_oakink_stream_png_to_jpeg.py` 的 `OakInkStreamJpegConversionConfig` 默认质量 95、8 个线程、`overwrite=False`，将 `image/stream_release_v2` 克隆为 `image/stream_jpg`，逐文件原子写入、已有目标跳过，不删除 PNG 源树。
- `convert_oakink2_png_to_jpg.py` 通过 `convert_dataset(source_root, destination_root, max_workers=..., overwrite=...)` 转换已解包的 `data/<sequence>/<serial>/*.png`，保持原尺寸与稀疏 fid，以 quality=95、4:4:4、optimize=True 写入 JPEG。复制五个标注／公共资源目录，已有 JPEG 默认可复用，逐图解码成功后原子提交，源 PNG 与 tar 不删除。调用示例见 OakInk2 数据根 README。
- `migrate_oakink_h5_frame_names_to_jpg.py` 的 `MigrationConfig` 默认处理 annotation 目录全部 H5、`perframe_output_dir` 中名称含 OakInk 的 H5，以及 `_rundir/POEMv2/OakInk` 下 H5/JSON。另改写 annotation 目录的 split TXT。它原地重连 PNG 帧组、改写 `metadata/frame_names` 或 `rows/frame_names`、相关模板属性与文本身份。不会转换图像，不提供整批原子提交。完成后验证残留旧键与默认 64 个代表图像路径。
- ReInterHand 的 PNG 到 JPEG 转换由数据集根内的 `convert_reinterhand_png_to_jpg.ps1` 完成，builder 枚举的 `*.jpg` 即转换后的树（见 [ReInterHand 契约](groundtruth-h5/ReInterHand.md)）。

将旧文件中的 OakInk 图像键从 PNG 改为 JPEG 时，先转换图像，再调整 `MigrationConfig` 确认迁移目标并运行身份迁移，最后用当前 reader/index 验证 JPEG 帧名和清单对齐。重建 GT 可以替代 GT 文件与 split 的迁移，但已有 observation 中的帧名仍需同步处理。JPEG 转换改变像素，身份迁移本身不重做推理。需要按当前 JPEG 像素重新计算的观测应通过所属方法重新导出。完整身份语义见 [OakInk 契约](groundtruth-h5/OakInk.md)。

下面两条入口分别写入 JPEG 树与配置的身份文件。第二条会原地修改多处结果，运行前应逐项确认目标并保留可恢复的副本。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/convert_oakink_stream_png_to_jpeg.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/migrate_oakink_h5_frame_names_to_jpg.py
```

### 生成索引相对时间

`add_frame_timestamps_to_ground_truth_h5.py` 为 DexYCB、HO3Dv3-Mv、Arctic 和 OakInk 的 GroundTruth 原地写入行对齐的 `metadata/frame_timestamps`，并逐文件原子替换独立 `<Dataset>_Timestamp.h5`。时间按 `(frame_indexmap[:,2] - 本序列最小第三列值) / 30` 秒生成，四舍五入为毫秒字符串 `SSS_mmm`。它是标称帧率下的索引相对时间，不是测得的曝光时间。OakInk 第三列为序列内编号，不能据此恢复删除帧之间的物理间隔。temporal 的时间与切段另由适配器的原生身份、连续性轴和 FPS 定义。

## 手部邻近场正式构建

**各命令会替换对应的正式邻近场文件。** 从仓库根只选所需的一条，先核对[各源额外输入与距离布局](interaction-proximity.md)。HO3Dv3-Mv 复用官方 HO3Dv3 的文件。输入为各源已安装的 packed GroundTruth H5、已有 split 清单和路径注册中的 MANO 资产。几何依赖 Open3D，抽查另用 Trimesh 和 Rtree。各入口的 `BuildConfig` 提供数据路径及进程数，默认 4 个单线程工作进程。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_ReInterHand.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_DexYCB.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_Arctic.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_HO3Dv3.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_SHOW3D.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_H2O3D.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_OakInk.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_OakInk2.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_TACO.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_HRDexDB.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_InterHand.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_HOT3D.py
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_field/build_proximity_field_SynGraspXL.py
```

也可以用 [批量脚本](../scripts/build_proximity_field/run_proximity_field_builders.sh) 依次构建 HOT3D 和 SynGraspXL。单个构建报错后继续下一个，最后汇总失败项。只要有失败，批量脚本的退出码为 `1`。

```bash
bash data/scripts/build_proximity_field/run_proximity_field_builders.sh
```

终端会提示元数据读取、物理帧分组、抽查与划分准备、临时 H5 初始化、覆盖核对和正式文件安装。主进度条显示完成数量、耗时和预计剩余时间，每个序列完成距离计算、抽查及临时 H5 写入后更新。HO3Dv3 按图像计数，其余入口按物理帧计数。

每个入口为本数据集生成 `<dataset_root>/H5Annotation/<Dataset>_ProximityField.h5`。源图像由 GroundTruth 的原生图像索引标识，每张图像各有独立有效位。共享物理帧的来源抽查具备所需手部标注的同步视角，几何或距离超差时保留旧文件。原子提交前核对已写入的数值、标记和覆盖。中断后可重新启动对应数据集。若源几何重建，应显式重建对应的邻近场 H5。

## 手部邻近场小样本

从仓库根运行以下命令。需要已安装的 DexYCB、Arctic、ReInterHand packed GroundTruth H5、路径注册中的左右 MANO 资产和项目环境中的 Open3D。直接读取标注，无需解码源图像。入口内列出试验序列、帧数和视角上限。

脚本在 `PROJECT_PATH_MANAGER.cache_root / "proximity_field" / "pilot"` 下按数据集原子写入独立的 `<Dataset>_ProximityField.h5`。每行用 `frame_name` 和原生 `hand_slot` 对应源手，保留原始 MANO 顶点次序。两个 H5 组 `hand_object` 与 `hand_hand` 各有 `distance_m (N,778)`、`valid (N,)` 和 `sign_complete (N,)`。距离单位为米，以 float16 保存并截断到 ±0.25 m。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_proximity_fields.py
```

距离幅值取到目标原始三角面的最短距离。负值表示查询点落在可判定内部的目标中。若部分或全部目标无法可靠判内，`sign_complete=False`，此时非负值仅表示距离大小。目标缺失时对应场写 NaN、两种标记置假。DexYCB 对所有已标物体查询，Arctic 在原网格上应用两部件变换，双手场分别以每只手为查询源。 [几何与 H5 测试](../../tests/docs/data/README.md#手部邻近场)

## 如何验收构建结果

核对输出的成员数和清单范围，从每种标注类型各取一行，检查图像键、视角和原生帧号。对多视角来源，检查同一物理时刻的相机集合和坐标变换。对命名双手分别验证资格和镜像。再用目标模型接口检查张量与掩码。临时数据的测试和资源条件见[构建与转换测试](../../tests/docs/data/groundtruth.md)，它们无法验证本机全部正式标注的质量。

## TACO resized V1 子集准备

当前正式子集为 634 条序列、138 类，固定四台 exo 为 `22139911、22139909、22139946、22139905`。已完成的 JPEG 准备、同类补选和手姿态质量清理以正式数据根 `selection/` 的七份清单／审计文件为来源记录。不重新抽样。原始准备和补选脚本已不在当前工作树，不再作为运行入口。

同类补选阶段删除 30 条、同类补入 26 条。没有候选的 `(empty, cup, kettle)`、`(pour in some, teapot, bowl)`、`(pour in some, teapot, cup)`、`(skim off, bowl, bowl)` 各少一条，其中 teapot→bowl 类不再保留。`replacement_manifest.csv` 保留旧到新及未补齐映射，`excluded_sequences.csv` 记录删除原因，`candidate_audit.json` 记录候选长度检查。`skipped_sequences.csv` 仅记录最初相机级校准排除。

随后删除 `(put out, spoon, bowl)/20231105_024` 与 `(scrape off, knife, box)/20231104_212`，不补选。来源仓库 `taco_analysis/annotations.json` 将两者标为序列级 `bad_hand_pose`，没有定位到相机、手侧或帧。所有视角共享手部世界坐标标注，不能通过只移除某个相机隔离问题。当时每条均删除四路 exo、一路 ego JPEG 与四类原始标注，共 1,640 张 JPEG 和 20 个标注文件。最终已移除所有 ego 观测。

现存 JPEG 为完整原尺寸视频帧，quality=95、4:4:4、optimize=True，文件名是从零开始的六位解码序号。原始 PKL 键从 `00001` 开始。`video_manifest.csv` 和 `preparation_report.json` 保留原始输入、输出、帧数、画幅、FPS、字节数和长度差异等准备记录。长度相等不证明曝光同步。报告中的原下载目录、临时选择目录和 CSV 视频源路径仅表示历史来源，已不再存在。

H5 验收后，安装中的原始标注与 OBJ 副本、下载目录中的 ZIP／解压视频／下载元数据，以及 `_rundir` 中的下载脚本、两序列试建 H5 和重复选择目录已清理。正式 JPEG、完整 H5 和安装清单保留。网页的历史范围见[接口抽查记录](groundtruth-h5/TACO.md#接口验证网页的历史记录)。恢复原始输入须重新下载。具体归档与目录映射见 [TACO 安装与重建](groundtruth-h5/TACO.md#安装内容与重建)。
