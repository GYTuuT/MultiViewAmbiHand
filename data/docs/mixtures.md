# 混合训练与有序测试

`FrameMixtureDataset` 每次取一只手的一帧，`TemporalMixtureDataset` 每次取一块带历史的连续观测。训练时 `len(dataset)` 给出每轮访问次数，`train_sample_counts` 给出每个分支分到的次数。测试时按配方顺序遍历成员，`len(dataset)` 才是拼接后的样本总数。

## 选择和编辑配方

| 训练目标 | 单帧配方 | 时序配方 | 训练 / 测试分支 |
| --- | --- | --- | --- |
| 常规手部监督 | [frame.json](../MIXTURE/recipes/frame.json) | [temporal.json](../MIXTURE/recipes/temporal.json) | 30 / 7 |
| 仅保留有邻近场来源的分支 | [interaction_proximity_frame.json](../MIXTURE/recipes/interaction_proximity_frame.json) | [interaction_proximity_temporal.json](../MIXTURE/recipes/interaction_proximity_temporal.json) | 23 / 5 |

选择配方前可以先核算预算。以下代码从仓库根用项目 Python 运行，只读 JSON，无需安装任何数据集。把文件名和 `epoch_size` 换成时序配方和 `200_000` 即可检查时序默认预算。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from data.MIXTURE.recipe import read_recipe
from data.MIXTURE.sampling import training_visit_counts

branches, include_left = read_recipe("data/MIXTURE/recipes/frame.json", "train")
counts = training_visit_counts(branches, epoch_size=2_500_000, include_left=include_left)
print(len(counts), sum(counts.values()), counts["DexYCB"])
```

默认输出 `30 2500000 250000`。修改时复制对应 JSON，将副本路径传给构造器的 `recipe_path`。直接实例化会创建选中的所有来源，需要相应的 H5、图像、清单及来源特有资源，详见[来源表](datasets.md)和[构建输入](building.md)。仅需单个来源调试时可直接构造对应帧或时序类。

- 顶层 `include_bimanual_left` 是必填布尔值。`train` 和 `test` 分别是有序数组。每个数组内 `name` 唯一，用作预算和报告标签。`source` 在[来源表](../MIXTURE/recipe.py)中绑定构造器与数据根。
- `params` 覆盖传给该来源的通用参数，例如 `protocol`、`mode`、`hand_type` 和 `flip_left_hand`。跨来源组批需要兼容的分辨率、假设数与窗口尺寸。训练行还需有限非负的 `weight`，至少一项为正。
- 两条邻近场专训配方保留相应默认配方中可读正式场的分支及相对权重。构造时另传 `include_proximity_field=True` 才会读出标签。默认配方若开启该选项，HanCo、InterHand single、Contact4D、EgoEMG 和 WildValidation 返回全零场与假有效位。阈值和缺标语义见[交互邻近场](interaction-proximity.md)。

## 一轮访问如何分配

[预算分配器](../MIXTURE/sampling.py)先把每项权重除以总权重再乘总预算，向下取整，剩余名额按小数余量从大到小补齐，余量相同按声明顺序。以总预算 11、分支权重 `2,1,1` 为例，配额为 `5.5,2.75,2.75`，实际访问 `5,3,3` 次。若第三项指定 `transfer_visits_to` 指向第二项并关闭 `include_bimanual_left`，则剩下 `5,6` 次。转移发生在取整之后，目标必须仍启用。测试分支保持原样。

普通分支每次打乱全部候选行，走完一轮才重新洗牌。单帧的 InterHand single、InterHand 交互展开和 ReInterHand 先均分给 `(sequence, source_frame)` 时刻，再在每个时刻内部打乱视角循环取样。这样相机更多的时刻不会仅因行数多就占更多预算。时序来源统一按 chunk 行洗牌。

`train_epoch_size` 默认是单帧 2,500,000 次或时序 200,000 次。默认 `chunk_size=16` 时后者最多给出 3,200,000 个 current 槽，包含尾部补齐和重复访问。增大窗口不会自动降低预算。要估算有效监督，先排除 `ori_ind == -1`，再按任务统计相应有效位。

## 工作机制

[单帧](../MIXTURE/frame.py)和[时序](../MIXTURE/temporal.py)构造时都建立第 0 轮的访问表。自行训练时，在上一轮迭代结束后、下一轮迭代开始前调用 `dataset.set_epoch(epoch)`。它按分支顺序原地填充共享表，持久 worker 能看到更新。访问表本身按来源分段，实际 batch 顺序还取决于外层 sampler。

- 默认 `sampling_seed=3407`。访问表使用 `SeedSequence([sampling_seed, epoch])`。时序分支的增强种子由 `sampling_seed` 和该分支在完整训练数组里的原始序号派生。重排 JSON 可能同时改变调度和增强。窗口选择与回放见[时间增强](temporal-chunks.md#时间增强怎样改变观测)。
- 通用默认值为 `resolution=256`、`num_hypotheses=100`、`bbox_expansion=1.5`，时序另有 `memory_capacity=6`。训练增强依次是 `geometric`、`jpeg`、`illumination`、`color`、`noise`。JPEG 仿真以 10% 概率启用，质量在 85–95 之间采样，光源偏色概率为 20%。时序以首个 current 为参考整窗回放。构建时可能编译[本地 JPEG 内核](../../common/docs/training/dataprocessing.md#工作机制)。
- 来源先计算掩码，[混合层](../_base/joint_supervision.py)再将深度下限设为 `1e-3` 米，并为非有限的手部目标填入可计算的值。历史旋转非有限时对应历史槽和观测一起失效。最后按 `standard_output_keys` 取[单帧字段](frame.md#模型单帧样本契约)或[时序字段](temporal-chunks.md#张量契约与-padding)，来源附带的 `joint_vis` 不随默认混合样本返回。

## 解释测试指标

测试的常规分支依次为 Arctic P1、Arctic P2、DexYCB、HO3Dv3-Mv 和 OakInk。Arctic 单帧验证每四个物理时刻取一组，时序验证保留连续观测。默认配方末尾还有 [WildValidation](wild-validation.md) 的两只手。单帧构造器在 `mode="test"` 时可用 `test_source_names=("WildValidation-right", "WildValidation-left")` 限制来源并指定顺序。

[测试包装器](../MIXTURE/evaluation.py)给样本附上 `dataset_name`，按来源拆开 batch 并为指标加上 `<name>/` 前缀。传入混合数据集的 `separate_metric_sources` 后，野外伪标注只贡献分来源指标。无前缀指标汇总常规来源的分子和计数，不能直接平均各来源的均值。独立的 [MANO 评估器](../evaluation/README.md)使用各自的成员和评分规则。
