# SHOW3D 的图像、手与物体资格

一行代表一张图。要查某只手为何没有进入训练，分别核对 `frame_image_valid`、`frame_camera_pose_valid` 和 `frame_hand_valid`。检查物体时再区分场景是否绑定对象、当帧是否有对象位姿、该对象是否有可用网格。无效外参行仍保留图像身份，不能据此恢复可靠的相机系几何。

## 按手选图并查询物体

从仓库根用项目 Python 运行，读取 `PROJECT_PATH_MANAGER.show3d.root` 下配套的 H5 和 JPEG。左手镜像后按右手解码。`model` 可以为 `None`，时序块通过 `annotation_indices` 回查原始图像。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.SHOW3D import SHOW3DFrameDataset, SHOW3DTemporalChunkDataset

frames = SHOW3DFrameDataset(PROJECT_PATH_MANAGER.show3d.root, hand_type="left",
                           flip_left_hand=True, num_hypotheses=1, augment_pipeline=())
try:
    sample = frames[0]
    print(sample["image"].shape, sample["is_right"].item())
    original_row = frames.index.annotation_index(0)
    native = frames.reader.read_ground_truth(original_row)
    model = (frames.reader.read_object_model(native["object_name"])
             if native["object_name"] is not None else None)
finally:
    frames.reader.close_h5_handle()

chunks = SHOW3DTemporalChunkDataset(PROJECT_PATH_MANAGER.show3d.root, 4, 2,
                                  hand_type="left", num_hypotheses=1)
try:
    sample = chunks[0]
    metadata = chunks.chunk_metadata(0)
    print(sample["ori_ind"], metadata["frame_intervals_s"])
finally:
    chunks.reader.close_h5_handle()
```

frame 使用标准十六键。变长 mesh 与原生相机对象位姿由 reader 提供，temporal 可通过 `chunk_metadata` 中的 `annotation_indices` 逐帧访问。绘制到模型裁剪时应把对象变换到与实际手输出一致的相机旋转和镜像空间，同时调整镜像后的三角面 winding。

## 手部筛选与时间断点

`SHOW3DGroundTruthReader` 提供全局 `read_ground_truth/read_image/get_image_path/frame_name`，句柄按进程延迟打开。`read_ground_truth` 同时返回原生 source flags、时间／agt 和可选 payload。额外的顶层 `object_name/object_mesh_available` 即使没有当帧 pose 也保留场景身份。无对象场景的 `object_name` 为 `None`。灰度 JPEG 通过 `read_image_rgb` 转三通道，不修改源图片。

`read_object_model(object_name)` 从 H5 返回 object_name、只读 float32 verts 与 int32 faces，并按 alias 缓存。五种已知无模型 alias 返回 None，未知 alias 抛 KeyError。对象几何在 H5 内自足，运行 reader 无需原始 GLB。pose 和 mesh 是否存在是两个独立问题。

`SHOW3DDatasetIndex.all(annotation_h5_path)` 读取全部 metadata，`select/decimate/select_valid_hand` 保留源资格和时间。object_names、object_mesh_available、sequence_object_indices、sequence_sampling_phases 为冻结全局表，选择行不会裁掉这些表或改写引用。抽稀选择物理时刻并保留当前已有视角。`multiview_sample_groups` 按真实成员返回变长组。`multiview_sequence_sample_indices` 仅在所选视角集恒定时返回 `(T,V)`，否则抛错而不补视角。

`SHOW3DFrameDataset` 固定一只命名手，构造时选择该手合格行。仅 `mode="train"`。默认 train 图像增强，`augment_pipeline=()` 得到确定性裁剪。`fetch_frame_data(i, get_img=False)` 不读图。输出[单帧字段](../frame.md)，多假设为 GT 重复。原生标注保留左手身份。左手镜像后，模型样本的 `is_right=True`，形状参数保持原值。

`SHOW3DTemporalChunkDataset` 组合共享时序模板，按 subject/scene、view、native hand 分轨。连续边同时要求原视频 index 差 4、实测 timestamp 差与 1/15 s 相符（绝对容差 1e-6 s）。无效手、缺图、无效外参或真实时间缺口断段。两端有效帧仍可作 current。当前三个 0.1 s 间隔位于 `YZH016/balandabowl_lifting-weighing_01d9`、`YQB827/keyboard2_test-keys_6a2b`、`TLI724/waffles_toss-hand-to-hand_2351`，虽然 video 和 agt index 只差 4，仍会断段。

关闭时间增强时 current 覆盖每个合格帧一次，history 来自同段较早观测。padding 的 `ori_ind=-1`。`frame_indices` 保留 video index，metadata 增加 `frame_times_s`、`agt_frame_ids` 和 `sampling_phases`，elapsed intervals 与 effective_fps 来自实际选中时间。每场景固定相位时 `video_index//4` 对四种相位均成立。可启用反向、窗口偏移、history 缩短、随机 stride 和共享几何增强。该固定 60→15 fps 连续性策略适用于当前准备数据。使用场景内部变相位或抖动时间网格时，应调整本地连续性和时间验证。

## 来源、成员和身份

builder 读取已准备的 `scenes.csv`、`scenes/<subject>/<scene>/labels.jsonl`、`profile_mano.json` 和 `object_models/<alias>.glb`，图片路径由 label 给出。逐场景采样方案对应 100 场景、31 名受试者、51,546 个同步时刻、515,460 张原分辨率灰度 JPEG。准备层在原视频 index 的四种固定余数中选择同帧有效物体位姿最多的相位，步长始终为四，名义 15 fps。并列优先相位 0，否则取较小相位。相位 0/1/2/3 的场景数为 48/32/12/8。CSV 与 extract_info 保存 `source_stride=4/source_phase`，H5 保存逐 sequence 相位。builder 不重新解码视频或改写源文件。

这批数据固定用作训练来源，没有 train/val/test 划分。CSV 的源 split 列不参与构建，H5 不写 split 节点或 `train/` 路径，也不安装成员清单。小范围 `sequence_names` 试建写到独立输出目录，仅用于正确性检查。

一个全局 `annotation_idx` 对应一张 JPEG，命名左右手共用该行。帧键是根相对路径，例如 `scenes/PRI519/whiteboardmarker_passing_d6d5/images/rig0/000044.jpg`。行按排序后的 subject/scene、视频 index、view 排列。相机表为 `headset0,headset1,rig0,...,rig7`。`frame_indexmap` 为 `(sequence_idx,view_idx,原视频index)`，`agt_frame_id` 与真实秒时间单独保存。选择视图不改变全局行、原始帧号或时间。

## MANO 与相机几何

- 源 45D finger pose 是相对侧别 mean 的轴角偏移。builder 加回一次 mean，保留 MANO 参数序。源 global transform 的平移为 m，属于 native-model-origin 语义。解码保留原模型根，再把相机系拟合 root 位置写入 `mano_trans`。
- 左右 shapedirs 的 x 切片绝对差和小于 1 时，按照官方 mesher 将左 `shapedirs[:,0,:]` 取反。它作用于全部 beta 分量，beta 本身保持原值。当前受试者一份 beta 供双手使用，修正左模型镜像后与右模型一致。
- 指尖为 smplx/HOT3D 的零基顶点 `(744,320,443,554,671)`，按拇指到小指。`joint3d` 为该 MANO FK 的自然序 21 点。UmeTrack 原始 21 点含掌心，不是可直接重排的同义监督。
- 准备相机 `T_world_from_camera_mm` 的平移由 mm 转 m。`Tcw=inv(Twc)`，`Jc=Jw@Rcw.T+tcw`，根旋转为 `Rcw@Rroot_w`，十五个 finger 局部旋转不变。H5 使用 OpenCV 相机坐标和米制。原图已匹配针孔 K，不再鱼眼重映射或 OpenGL 翻轴。
- 世界坐标系随采集设备移动，同帧多视角共享。跨帧比较时需逐帧读取头戴相机外参，相机系下 root 的位移也包含相机自身的运动。
- 原图尺寸按视角存储。headset0/1、rig3/4 的宽高为 `1024×1280`，其余 rig 为 `1280×1024`。单帧裁剪同步更新关节、内参和根旋转。

## 使用模型复算关节

`joint3d` 与 `joint2d` 使用 `smplx` 指尖。如果训练损失由 `manopth` 解码参数，五个指尖与直接读取的几何目标存在定义差异。镜像左手保留 beta 并走右分支。对未镜像的原生左手，解码器要与修正后的左形状基匹配。

## packed 物理结构

```text
metadata/
  frame_names                 UTF-8 (N,)      相对 JPEG 路径
  frame_indexmap              int64 (N,3)     sequence/view/video index
  sequence_names              UTF-8 (S,)      subject/scene
  view_names                  UTF-8 (10,)
  view_image_sizes_wh         int64 (10,2)
  frame_timestamps_s          float64 (N,)    真实秒时间
  frame_agt_ids               int64 (N,)      原采集身份
  frame_image_valid           bool (N,)       源图片资格
  frame_camera_pose_valid     bool (N,)       源外参资格
  frame_hand_valid            bool (N,2)      left/right 模型资格
  frame_object_valid          bool (N,)       源物体资格
  object_names                UTF-8 (M,)      原 alias，排除 none，可为空
  sequence_object_indices     int64 (S,)      无对象为 -1
  sequence_sampling_phases    int64 (S,)      原视频 index % 4
  object_mesh_available       bool (M,)       H5 内 canonical mesh 可用性
  object_models/<alias>/verts float32 (V,3)   object frame，m
  object_models/<alias>/faces int32 (F,3)      原三角面
  object_models/<alias>/source UTF-8 scalar   官方资产来源
<JPEG frame key>/
  camera                      float32 (25,)
  hand_left                   float32 (127,) 可选
  hand_right                  float32 (127,) 可选
  obj                         float32 (18,)  可选
```

| 向量 | 段布局 |
| --- | --- |
| camera | K 9、camera_to_world 16 |
| hand | is_right 1、accepted 1、confidence 1、joint3d 63、mano_pose 48、mano_shape 10、mano_trans 3 |
| obj | object_index 1、confidence 1、object-to-camera transform 16 |

手向量在源 MANO 参数完整且相机有效时存在。低置信但有拟合的手仍可由 reader 审计，`accepted` 保留准备层的判断。相机无效或源手参数缺失时 reader 返回 `None`，不以全零手补齐。accepted 的准备关节与 builder FK 逐帧对照。原始 UmeTrack 与未保留的源字段仍在 JSONL，不宣称 H5 是原始 JSON 的逐字段备份。

`frame_hand_valid[:,side]` 同时要求 accepted、可解码拟合、有效图片和外参，以及至少一个有限、正深度且投影位于原图内的关节。该资格用于模型索引。模型样本的 `joint_supervision_valid` 检查原图和最终 crop 的投影支持。

H5 保留全部图片身份。新采样网格下各 headset 有 216 个无效外参时刻，rig4 有 53 个源缺图标记。矩阵非空或 JPEG 存在不能替代源有效性。无效相机仍保存原矩阵供检查，但不写该行的相机系手部／物体载荷。源缺图但外参有效时可以保留几何，模型资格为假。

物体 pose 的 t 从 mm 转 m，与相机组合为 `Tcw@Two`。只有源 object_valid 且相机有效才有 obj。空 R/t 或缺失标注返回 `None`，不插值。逐场景相位选择使有效物体时刻由原网格的 18,498 增至 35,521（68.91%）。保留网格上的全部手部来源，不按对象完整性过滤手样本，也不逐帧移动标注来凑齐对象监督。

对象表有 27 个 alias，其中 22 个有官方 canonical GLB。builder 应用 GLB scene 中的几何变换，把源顶点 mm 转 m 后每个 alias 写入一次。不重居中、归一化或改轴，faces 保留原模型三角面。builder 不联网，缺少官方可获得的模型文件直接失败，不静默改成“无模型”。原始资产与 ATTRIBUTION 保存在数据根 `object_models/`，来源及许可见其中的 `ATTRIBUTION.md`。

`cancoke、clock、keyboard2、mug3、windex` 没有当前官方同源 mesh，对应 11 场景也没有本批 v2 位姿。官方 coverage 中前四种对应的九场景为 `object mesh not final`，windex 两场景为 `no object mesh`。另三个 none 场景为 `no object in the recording`。五种合法 alias 保留对象表项、`object_mesh_available=False`，none 的 sequence_object_indices 为 -1。不以相似物体替代。两个混合位姿相位的场景仍使用各自最优固定相位，未回收所有其他相位标签。

## 重建场景与网格

入口使用文件内 `H5AnnotationBuildConfig`，默认 CPU batch=128、4 threads。文件写入临时 H5，成功后原子替换正式目标。失败保留既有完整目标。小范围试建通过直接函数的 `sequence_names` 和独立 annotation_dir 指定，不改源、不生成划分、不把试建覆盖到正式文件。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/scripts/build_h5_anno/build_h5_annotations_SHOW3D.py
```

[场景筛选与几何测试](../../../tests/docs/data/groundtruth.md#show3d)

[读取器](../../SHOW3D/dataset_reader_h5.py) · [单帧实现](../../SHOW3D/dataset_frame.py) · [时序实现](../../SHOW3D/dataset_temporal.py) · [构建器](../../scripts/build_h5_anno/build_h5_annotations_SHOW3D.py)
