# 直接评估 MANO 预测

当每张图、每只手已有一组确定的 MANO 参数时，选择对应的数据集适配器。适配器负责按指定顺序收集 GT，`ManoEvaluator` 负责解码和评分。若输入还包含多个姿态假设，先在上游完成选择。这里不读取候选分数或预测的 root 平移。

## 输入与行对齐

| NumPy 数组 | 形状和类型 | 内容 |
| --- | --- | --- |
| `pred_pose` | `(N,16,3)`，float32 | 完整轴角，弧度。第一个旋转是原生相机系 root，其余是按 MANO 参数序排列的父相对旋转，已经包含侧别均值 |
| `pred_shape` | `(N,10)`，float32 | 与同一行、同一只手对应的形状系数 |

1. 确认协议、划分、抽稀和手侧。按 frame 数据集的局部顺序排列预测。OakInk 以 `pseudo_frame_table` 展开顺序为准，单靠全局图像行无法区分同图的两只手。见[身份映射](../docs/access-layering.md)。
2. 对照推理时保留的完整图像键和手槽。交换两行仍能通过形状检查，会使正确的预测与错误的 GT 配对。评分接口只有数值数组，无法自动恢复顺序。
3. 将镜像、裁剪旋转或 canonical-right 表示恢复到原生手侧和相机系，再把旋转矩阵转成轴角。评估器按 GT 选择左右手资产。

例如手中已有按 Arctic P1 验证集右手、`decimation=4` 排好的两个数组时，可以运行以下片段。需要项目中的左右 MANO 资产和该协议的 H5、清单、可见性及图像。首次调用可能遍历整个评估视图并写入 GT 缓存，先核对[缓存位置](#重建已有缓存)。

```python
from data.evaluation import ArcticEvaluator

evaluator = ArcticEvaluator(protocol="p1")
metrics = evaluator.evaluate(pred_pose, pred_shape, minimal=True)
print(metrics["RA-JPE"], metrics["PA-JPE"])
```

这两个值是毫米误差。Arctic 和 DexYCB 的 `minimal=True` 返回关节误差及左右手分组后即结束。要计算网格、动态或遮挡指标，保留 `minimal=False` 并选择对应选项。

## 适配器与报告范围

| 适配器 | 默认 GT 成员 | 静态报告 | 动态 / 遮挡 |
| --- | --- | --- | --- |
| `ArcticEvaluator(protocol)` | P1/P2 `val`、`decimation=4`、默认右手 | RA/PA 关节与网格误差，AUC 上限 20 mm，含侧别分组 | 可选 Accel、样本遮挡。序列遮挡需传入对应文件 |
| `DexYCBEvaluator` | `test`，关闭左手镜像，读取 visibility。`dataset_params` 可覆盖成员参数 | 同上，关节/网格 AUC 上限分别可配置，默认均 20 mm | 可选 Accel、样本遮挡和外部序列遮挡 |
| `HO3Dv3Evaluator` | 官方 `evaluation`，原生关节与网格，替换五个指尖 | RA/PA JPE/VPE，关节 AUC 上限 50 mm，PA 网格 F-score@5/15 mm | 不提供动态或遮挡报告 |
| `HO3Dv3MvEvaluator` | 独立 `evaluation`，`dataset_params` 可覆盖成员参数 | `AllViews` 与 `View0..4` 各自的 RA/PA 关节/网格误差，AUC 上限 50 mm | 不提供动态或遮挡报告 |
| `OakInkEvaluator` | SP2 `test`、原生手性，`dataset_params` 可覆盖 protocol 等成员参数 | `Overall`、`SingleHand`、`DualHand` 各自的 RA/PA 关节/网格误差，AUC 上限 20 mm | 不提供动态或遮挡报告 |

[适配器实现](datasets/)决定哪些行进入统计。Arctic 和 DexYCB 的共享评分使用 `GroundTruthData.valid`。OakInk 和 HO3Dv3-Mv 的静态报告直接使用各自的范围掩码，没有额外与 `valid` 求交。HO3Dv3 官方 evaluation 对收集的行求均值。比较分数时要同时说明成员、有效性和阈值。

## 关节真值如何得到

[统一解码器](evaluator.py)对预测和具备完整 MANO 的 GT 使用 `manopth` 指尖。按拇指到小指，右手顶点为 `[745,317,444,556,673]`，左手为 `[745,317,445,556,673]`，对应自然序关节 `[4,8,12,16,20]`。

- Arctic、DexYCB、OakInk 和 HO3Dv3-Mv 均由 GT 参数重建关节和网格。后两者用原生 root 作为共同平移。相同参数经同一套层解码，root 对齐后的误差应接近零。该指标与直接拿源关节比较可能不同。
- [HO3Dv3 官方 evaluation](datasets/ho3dv3.py) 没有 GT 参数，保留官方网格和 16 个非指尖关节，五个指尖从网格顶点取得。
- [HO3Dv3-Mv 适配器](datasets/ho3dv3_mv.py)的类说明仍写原生关节用于评分，实际调用 [collect_frame_mano_ground_truth](ground_truth.py) 重新解码。复现报告时使用后者的口径。

## 如何解释分数

[几何对齐](geometry.py)先分别减去预测和 GT 的 root 得到 RA。PA 在此基础上逐样本拟合旋转、平移和统一尺度，关节和网格分别对齐。若 RA 较大而 PA 很小，应检查方向和尺度。两者都移除了整体平移，无法据此判断绝对 root 定位误差。

[指标实现](metrics.py)将米制几何转换为毫米。JPE、VPE、MPJPE、MPVPE 用毫米。AUC 是给定毫米阈值范围内 PCK 的归一化面积，F-score 也是无量纲比例。HO3Dv3 的 `RA-AUC` 和 `PA-AUC` 键没有阈值后缀，范围为 0–50 mm。

`Accel` 比较序列内 root 对齐关节的二阶差分。当前 `ACCEL_FPS=1`，结果相当于毫米每采样步平方，未使用真实时间戳。抽稀改变每一步的物理时长，不能把不同抽稀设置下的结果直接当成同一秒制加速度误差。

## 重建已有缓存

默认目录为 `PROJECT_PATH_MANAGER.repo_root / "data" / ".asset"`。文件分别为 `Arctic_P1_gts.pkl`、`Arctic_P2_gts.pkl`、`DexYCB_gts.pkl`、`HO3Dv3_Mv_gts.pkl` 和 `OakInk_gts.pkl`。HO3Dv3 官方 evaluation 每次收集，不使用这些文件。

缓存存在时直接读取。文件名没有记录标注路径、成员顺序、抽稀、MANO 资产或几何口径。更改其中任何一项后，为适配器指定新的 `cache_dir`，或移走对应旧文件后重新评估。即使总行数相同也要重新核对。已保存的报告不会随缓存重建更新，横向比较时应按同一口径重新评分。

## 验证

从仓库根运行以下测试。测试工件写入临时目录，不需要真实数据集或 checkpoint。指尖与参数解码测试需要 `PROJECT_PATH_MANAGER.mano_model_dir` 下左右 MANO 资产。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/data/evaluation/test_ground_truth_cache.py tests/data/evaluation/test_fingertip_conventions.py
```

这些测试核对 GT 收集/缓存与统一指尖口径。完整数据集报告仍需用与推理成员及排列一致的实际预测重新评估。
