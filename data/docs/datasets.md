# 选择数据集与划分

先按要做的实验选列。**成员**列说明项目安装的划分或已准备的子集，**时序**列说明可用的窗口来源，最后两列分别指[默认配方](mixtures.md)和[独立评估器](../evaluation/README.md)。`train` 等名称是各自数据源的模式。表里的默认测试分支可以来自源数据的 `val` 或 `evaluation`。

## 有划分清单的来源

| 数据源 | 成员与几何 | 时序 | 默认混合训练 / 测试 | 直接评估器 |
| --- | --- | --- | --- | --- |
| [Arctic](groundtruth-h5/Arctic.md) | P1 八视角、P2 单视角，各有 `train/val`，`all` 合并两协议。每图两只命名手 | `train/val` | 两协议双手 / 两协议验证集右手 | `ArcticEvaluator` |
| [DexYCB](groundtruth-h5/DexYCB.md) | `train/val/test`，每图一只手 | 三个划分 | train / test | `DexYCBEvaluator` |
| [HO3Dv3](groundtruth-h5/HO3Dv3.md) | 官方 `train` 有 MANO，`evaluation` 有关节和网格。序列间相机数可变 | 无 | 无 / 无 | `HO3Dv3Evaluator` |
| [HO3Dv3-Mv](groundtruth-h5/HO3Dv3_Mv.md) | 独立 `train/evaluation`，固定五视角，两者都有 MANO | 两个划分 | train / evaluation | `HO3Dv3MvEvaluator` |
| [OakInk](groundtruth-h5/OakInk.md) | SP1、SP2 各有 `train/val/test`，四视角，按图像内手槽展开 | SP2 三个划分 | SP2 train / SP2 test | `OakInkEvaluator` |
| [H2O3D](groundtruth-h5/H2O3D.md) | `train` 有双手 MANO，`evaluation` 只有各手 root 和框。视角集合可变 | train | 双手 / 无 | 无 |
| [InterHand](groundtruth-h5/InterHand.md) | single、interact 各有 `train/val/test`。交互图可选一只手或共用一次裁剪 | 两份文件各有 train 入口 | 单手与交互双手展开 / 无 | 无 |
| [ReInterHand](groundtruth-h5/ReInterHand.md) | 按 capture 分 `train/test`，用相机序列号辨认视角 | train | 双手 / 无 | 无 |
| [HOT3D](groundtruth-h5/HOT3D.md) | `train`，按命名手的虚拟针孔相机可用性选图 | train | 双手 / 无 | 无 |

## 使用已准备成员的训练来源

以下来源都提供单帧和时序接口，纳入默认训练配方。它们没有外置 split 清单、默认测试分支或独立评估器。表中规模描述项目准备的集合，单手训练样本量还取决于图像、相机和选中手的资格。

| 数据源 | 可选成员和视角 | 默认训练分支 | 时间线索 |
| --- | --- | --- | --- |
| [HanCo](groundtruth-h5/HanCo.md) | 八视角，`validated_only` 可缩小成员 | 右手，green 和 homo 两种背景 | 缺失原生帧断段 |
| [SynGraspXL](groundtruth-h5/SynGraspXL.md) | 6,000 条序列，每段四台相机，共 480,000 行 | 右手 | 默认假定 15 FPS |
| [OakInk2](groundtruth-h5/OakInk2.md) | 42 条序列，每段四台相机，含移动视角 | 双手 | 同时看 RGB 序号和动捕帧号 |
| [TACO](groundtruth-h5/TACO.md) | 634 条序列，四路 exo，397,004 行 | 双手 | 视频序号，标称 30 FPS |
| [SHOW3D](groundtruth-h5/SHOW3D.md) | 100 场景，每场景十视角，按手筛选后可缺视角 | 双手 | 固定采样相位和实际时间戳 |
| [HRDexDB](groundtruth-h5/HRDexDB.md) | Human 441 段，五路 exo。`mode="test"` 关闭增强，成员由索引决定 | 右手 | 源帧步长 2，15 FPS |
| [Contact4D](groundtruth-h5/Contact4D.md) | 6 个 session，60 段，五路 exo 鱼眼 | 双手 | 源帧相邻，20 FPS |
| [EgoEMG](groundtruth-h5/EgoEMG.md) | 11 个 session，100 段，三路相机 | 双手 | 15 Hz 目标时钟与相机连续区间 |

## 选择时容易混淆的情况

- 需要五台相机的完整 MANO 时选 HO3Dv3-Mv。它与官方 HO3Dv3 共用 JPEG，标注文件、全局行和成员清单各自独立。
- 需要跨视角同步时，检查[筛选后的视角集合](access-layering.md#按物理时刻取多视角)。支持分组只说明能找到同一时刻的图像，各 benchmark 的可用数据源和相机条件由相应入口决定。
- 需要额外的野外测试时，[WildValidation](wild-validation.md) 有左右手两条独立测试分支，指标只反映与伪标注的一致性。若要读取这些片段的上游实拍录像，使用 [CustomMultiview](../CustomMultiview/README.md)。
