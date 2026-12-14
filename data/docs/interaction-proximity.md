# 交互邻近场

给定一张图和一只手，模型需要知道这只手的每个 MANO 顶点离物体或另一只手有多近。训练时先看 `interaction_proximity_valid`。它为真时，全零向量表示所有顶点都在无接触阈值之外或恰好位于阈值上。它为假时，全零只用于组批，该样本不贡献邻近场损失或指标。

## 读取模型监督

通过 `include_proximity_field=True` 启用，覆盖 DexYCB、Arctic、ReInterHand、HO3Dv3、HO3Dv3-Mv、H2O3D、OakInk、OakInk2、TACO、HRDexDB Human、SHOW3D、HOT3D、SynGraspXL 和 InterHand interact。`proximity_thresholds_m=(contact_m, no_contact_m)` 默认为 `(0.0, 0.025)` 米，即 0 mm 为完全接触，25 mm 及以外为无接触。可传入满足 `0 <= contact_m < no_contact_m <= 0.25` 的自定义阈值。

读端从 GroundTruth 所在目录加载正式邻近场 H5，并核对其来源的完整图像键及顺序。HO3Dv3-Mv 打开同目录的官方 HO3Dv3 GroundTruth 与邻近场 H5，再用完整图像键查询官方行。SynGraspXL 使用原生 reader 的有序 JPEG 键核对。OakInk 先把伪帧行解析为原生图像行及 `hand_0` 或 `hand_1`，两个槽可同时为右手。 [正式产物](building.md#手部邻近场正式构建)

读端按图像和原生手槽选择有效的手–物、手–手标注。每个顶点先将有效距离截为非负，再取最小值 `d_m`，并将 `(no_contact_m - d_m) / (no_contact_m - contact_m)` 截到 `[0, 1]`。例如阈值 `(0.002, 0.020)` 将 2 mm 及以内映射为 1、20 mm 及以外映射为 0、11 mm 映射为 0.5。场始终按原生手的 MANO 顶点索引排列，包含对左手做镜像的样本。

| 字段 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| `interaction_proximity_field` | `(778,)` | float32 | 归一化邻近程度，1 为阈值内完全接触，0 为阈值外无接触 |
| `interaction_proximity_valid` | `()` | bool | 至少有一组关系可用 |

两组都缺失时场填全零且有效位为假。H2O3D 的根级 evaluation 行也使用此表示。InterHand 的双手接口将字段分别加到 `hand_left` 和 `hand_right`，按手展开的接口直接在样本顶层返回字段。消费端结合有效位区分无接触与缺少监督。 [时序契约](temporal-chunks.md#张量契约与-padding) · [混合接口](mixtures.md#选择和编辑配方)

时序接口只为实际选择的 current 查询目标，分别返回 `(C,778)` 和 `(C,)`。尾部补齐和缺标均为全零、无效，`ori_ind >= 0` 能进一步区分真实帧。更改阈值只改变[读取时的归一化](../_base/interaction_proximity.py)，不需要重算距离。

## 从原始几何到距离

距离幅值是查询顶点到目标三角面的最短距离，单位为米。可靠判定在目标内部时取负值。`sign_complete=False` 表示有目标不能可靠判内，非负距离本身不足以判断是否在外部。读取监督以关系的 `valid` 为准。手–手关系有方向，交换查询手会改变 778 个距离对应的顶点。

距离分别存入 `hand_object/distance_m` 与 `hand_hand/distance_m`，格式为米制 float32。HO3Dv3 的形状是 `(图像数目, 手槽数目, 778)`，其余来源为 `(物理帧数目, 手槽数目, 778)`。超过 ±0.25 m 的值保存为对应边界并保留有效位。两个关系的 `valid` 与 `sign_complete` 按 `(图像数目, 手槽数目)` 保存。距离和有效位采用 HDF5 默认的连续布局，无压缩和 shuffle。整种关系缺失时，其距离数据集保持未分配，由 HDF5 返回 NaN 填充值。

`metadata/image_to_physical_frame_index` 根据源图像索引给出对应物理帧索引。共享距离的来源用 `metadata/physical_frame_reference_image_index` 记录所用源图像。HO3Dv3 用 `metadata/image_to_distance_index` 把源图像索引映射到距离数组。使用 `data.scripts.build_proximity_field.proximity_field_h5.ProximityFieldReader` 时传入邻近场 H5 和对应 GroundTruth H5，以源图像索引、原生手槽名和关系名称查询。HO3Dv3-Mv 使用官方 HO3Dv3 的两份 H5 初始化读取器，再调用 `read_by_frame_name(mv_reader.frame_name(annotation_idx), "hand", "hand_object")`。 [存储测试](../../tests/docs/data/README.md#手部邻近场)

## 查一张图为什么缺少某种关系

先核对完整图像键、原生手槽和逐图有效位。即使两个视角共享距离数组，同一只手也可能只在其中一个视角有监督。以下是[正式构建](building.md#手部邻近场正式构建)所用的来源条件。

- HO3Dv3 的官方 train 由 MANO 参数恢复手网格，evaluation 使用原生 778 个顶点。两者都使用 H5 内的 YCB 物体网格与位姿。同步视角的原生拟合有可测差异，距离按图像保存。HO3Dv3-Mv 通过同名图像键读取官方原生标注的邻近场，其中 evaluation 图像对应官方原生顶点。
- SHOW3D 用相机坐标的双手 MANO 拟合及 H5 内物体网格，手部有效性来自 `metadata/frame_hand_valid`。缺少物体位姿或网格时，双手均合格的图像仍可读取手–手场。
- H2O3D 用 packed train 手部有效位和双手 MANO，物体网格默认来自 `PROJECT_PATH_MANAGER.dexycb.root / "models"` 下同名物体的 `textured_simple.obj`。evaluation 只有手根和框，对应场读为无效。
- OakInk 沿用 packed H5 的 `frame_hand_mask`、原生 `hand_0`／`hand_1` 和 sp1／sp2 清单。交接图像的两个槽按各自原生右手拟合计算双向手–手场。
- OakInk2 使用每帧全部已标的物体实例及其位姿。TACO 使用四路 exo 中的 tool 和 target，两种角色可以使用同一网格的不同位姿。两者均沿用原生双手有效位和左手形状基。
- HRDexDB 使用 Human 五路 exo 的单右手拟合与内嵌物体网格，生成手–物场。
- InterHand 使用 `InterHand_Interact_GroundTruth_packed.h5` 和 `splits/interact/` 生成双向手–手，使用该 GroundTruth 打开 `InterHand_ProximityField.h5`。每张图像需通过原生手型资格，且每只手至少一个源关节有效。终端会先显示逐图准备有效位的进度。
- HOT3D 在 `train_aria/<clip>/` 读取原生帧的 `*.objects.json`，从数据根 `object_models/` 加载官方完整模型 `obj_<六位 BOP ID>.glb`。同一物理帧保存两只手的手–物及双向手–手距离，逐图有效位沿用 `metadata/hand_availability`。缺少物体标注或位姿的帧仍可保留手–手场。
- SynGraspXL 通过 `metadata/production/` 的任务、场景及完成记录关联每条序列实际使用的 OBJ 或 GLB，并从 `sources/` 复原原生帧物体位姿。部分 GLB 的原渲染导入用线段顶点确定包围盒，构建时根据完成记录中的导入比例恢复对应包围盒，距离查询使用三角面。用源右手 MANO 的 778 个顶点生成手–物场。打开 `ProximityFieldReader` 时额外传入原生 reader 的 `source_frame_names=native_reader.frame_names`，以核对无磁盘 metadata 的 GroundTruth 图像键。 [SynGraspXL 图像键](groundtruth-h5/SynGraspXL.md)

- DexYCB 查询帧内已标物体，Arctic 对铰接物体分别应用两部件的变换，ReInterHand 使用双手之间的距离。

若要复核原始值，先确认打开的是正式文件。试验文件按图像和手槽逐行保存 float16，布局与正式文件不同。见[小样本构建](building.md#手部邻近场小样本)。
