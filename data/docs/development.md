# 从数据问题定位实现与验证入口

先选一个能复现问题的完整图像键，记下相机、原生帧号、手槽和所用划分。从[读取示例](../README.md#读取一张图和对应的右手标注)开始，比较相同观测在 reader、单帧、时序和混合入口的结果。出现差异的第一步通常能缩小检查范围。

## 按现象定位

| 现象 | 从哪里追踪 | 能区分原因的检查 |
| --- | --- | --- |
| 图像或物体来自另一帧 | [构建器](../scripts/build_h5_anno/) → 对应 `dataset_reader_h5.py` → [索引](../_base/index.py) | 对照帧键、`frame_indexmap`、局部行和全局行。调换两行的选择顺序后，按键查到的图像应不变 |
| 同一时刻相机错位 | 对应的 `dataset_index.py` 和[分组规则](access-layering.md#按物理时刻取多视角) | 用视角数相同但成员不同的两个时刻检查列身份。独立核对真实相机名和帧偏移 |
| 原图正确，裁剪后关节错位 | 来源 `dataset_frame.py`、`frame_ops.py` → [单帧变换](../_base/frame.py) | 关闭随机增强，分别检查源图和模型图投影。再逐项打开旋转、左手镜像，比较非零 beta 的解码结果 |
| 关节可投影却没有监督 | [有效位](../_base/joint_supervision.py) → [混合单帧](../MIXTURE/frame.py) | 对照标注资格、输入及输出画幅支持、热图掩码。检查混合层替换非有限值之前的目标 |
| 历史跨段或重复 | 来源 `dataset_temporal.py` → [切段和选窗](../_base/temporal.py) → [混合时序](../MIXTURE/temporal.py) | 先查无增强 `coverage` 与 `chunk_metadata`，再检查步长、方向、隐藏历史和访问表 |
| 分支覆盖量与权重不符 | [来源绑定](../MIXTURE/recipe.py) → [访问预算](../MIXTURE/sampling.py) → [测试汇总](../MIXTURE/evaluation.py) | 比较 `train_sample_counts`、候选行数和有效项数。时序多查尾部补齐，测试多查单独报告的来源 |
| 顶点监督全零 | [距离存储](../scripts/build_proximity_field/proximity_field_h5.py) → [归一化](../_base/interaction_proximity.py) | 查物理距离行与逐图资格，再看原生槽、两类关系和阈值。用有效零值与缺标各测一次 |
| 预测和 GT 参数一致却有误差 | [适配器](../evaluation/datasets/) → [GT 收集](../evaluation/ground_truth.py) → [解码与对齐](../evaluation/geometry.py) → [评分](../evaluation/metrics.py) | 核对预测顺序、原生侧别、指尖顶点和 GT 缓存。先以同一份参数重算，再按视角或手槽拆开检查 |
| 实拍序列掉帧或相机缺外参 | [统一入口](../CustomMultiview/dataset_reader.py) → [各来源 IO](../CustomMultiview/io/) | 比较时间轴、可用图像行与完整时刻交集。检查所选机位是否绑定固定外参 |

## 新增一个数据源

1. **确定一行代表什么。** 从实际消费者反推需要的图像、相机、手、物体和时间。把根目录注册在 [ProjectPathManager](../../ProjectPathManager.py)。有独立生产者时可以像 [SynGraspXL](groundtruth-h5/SynGraspXL.md) 那样直接从现有文件建立索引。需要转换时，在 `scripts/build_h5_anno` 下提供构建入口，明确源资源、输出和清单安装范围。
2. **建立原生读写对应。** 在数据源包中用 `dataset_reader_h5.py` 解包命名字段。以一条已知标注核对单位、坐标方向、手侧、关节顺序、形状基、姿态均值和指尖，再用另一台相机验证同一物理时刻。[H5 专页索引](groundtruth-h5/README.md)给出了不同载荷的例子。
3. **选择成员和手。** 在 `dataset_index.py` 中保留局部行到全局行的映射，以及随选择同步变化的逐行列。`dataset_frame.py` 组装裁剪前观测，完整 MANO 单手样本可复用 `_FrameDatasetBase`。标注缺项的评估路径可参考 HO3Dv3 和 H2O3D。按需用 `frame_ops.py` 放置投影、网格或候选采样等独立计算。
4. **接入时序或训练。** 时序适配器提供轨迹、连续轴、帧身份、资格和 FPS。用缺一帧的轨迹验证 history 不会越过缺口。要供混合层使用，在 `SOURCES` 绑定构造器，并在[目标配方](mixtures.md#选择和编辑配方)里单独声明训练或测试分支。验证跨来源组批和预算归一化。
5. **决定如何评估。** 直接评分需要确定的 GT 排列、报告范围和有效性规则。多视角 benchmark 另行决定成员、相机条件与时间语义，见 [MultiViewOpt 数据契约](../../MultiViewOpt/docs/data-contracts.md)。

## 改变已有数据时

若修改图像键或顺序，沿着构建器、reader、逐行索引列和下游观测逐一核对。以 OakInk 为例，改变 JPEG 键后即使总行数相同，旧清单和观测也可能仍引用 PNG。若只改变几何，键可以完全相同，此时还需复核邻近场、相机投影和评估缓存。参见[构建与重建](building.md)。

## 选择检查范围

- [共享接口、时序、混合与邻近场](../../tests/docs/data/README.md)覆盖 `_base`、`MIXTURE` 以及距离的构建与读取。窗口测试应区分时间增强前的基础覆盖和增强后的真实观测。
- [逐源 H5 与图像转换](../../tests/docs/data/groundtruth.md)说明哪些检查使用临时数据、哪些要读真实标注或 MANO 资产。修改存储时同时验证写入失败后旧文件可用。
- [实拍采集](../../tests/docs/data/custom-multiview.md)和[直接评估](../evaluation/README.md#验证)各有独立的检查入口。
