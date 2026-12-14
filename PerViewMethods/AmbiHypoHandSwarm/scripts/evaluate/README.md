# 单视角 Swarm 完整权重评估

四个入口分别严格加载一个阶段的 `model_weights.pt`，在指定的单数据集上复用训练期评估 step，输出该数据集的逐来源与总体指标。

从仓库根目录运行：

```bash
PY=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/evaluate/evaluate_heatmap_trans.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/evaluate/evaluate_pose_stage1.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/evaluate/evaluate_pose_sampler.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/evaluate/evaluate_motion.py
```

每个入口顶部的 `EvaluationSettings.dataset` 选择单个数据集，默认 `"DexYCB"`。可选值为 `"DexYCB"`、`"Arctic-P1"`、`"Arctic-P2"`、`"HO3Dv3-Mv"`、`"OakInk"` 和 `"WildValidation"`；`"WildValidation"` 按配方同时包含 right 与 left 两个镜像分支。

数据集按 `data/MIXTURE/recipes/frame.json` 或 `temporal.json` 中对应测试分支的参数构造，保留 Arctic 的等默认抽帧设置。需要覆盖配方文件时替换 `data.recipe_path`，但数据集选择仍由 `EvaluationSettings.dataset` 控制。

默认使用 FP32 和 `cuda:0`。可用 `CUDA_VISIBLE_DEVICES` 为不同入口分配不同 GPU，或直接修改入口中的 `runtime.device`。需要与训练期 BF16 日志对照时，将 `runtime.precision` 改为 `"bfloat16-mixed"`。

指标直接采用 [评估指南](../../docs/evaluation.md) 的口径。WildValidation 是伪标注来源，只产生带来源前缀的指标，不进入无前缀总体结果。Pose sampler 的额外假设使用评估 step 固定的每 batch 采样种子，不同 batch size 会产生不同的随机候选，因此 Oracle@30 不适合跨 batch 配置直接比较。

当前默认权重来自 `checkpoints/PerViewMethods/AmbiHypoHandSwarm-VitBase/`。需要评估其他 epoch 时，先用 [export_epoch_weights.py](../export_epoch_weights.py) 将对应 checkpoint 的 EMA 状态导出为 `model_weights.pt`，或在入口中指定另一份完整导出。
