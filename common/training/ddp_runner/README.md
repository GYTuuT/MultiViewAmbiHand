# 接入单进程和分布式训练

## 先跑通训练和评估

在仓库根目录用项目环境运行[线性回归示例](examples/train_toy.py)。无需数据集和模型权重。每次调用在 `PROJECT_PATH_MANAGER.run_root / "ddp_runner_toy" / <时间戳>` 下写日志、权重和检查点。时间戳精确到秒，分开启动两次运行。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
CUDA_VISIBLE_DEVICES='' "$PYTHON" common/training/ddp_runner/examples/train_toy.py
CUDA_VISIBLE_DEVICES='' "$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=2 common/training/ddp_runner/examples/train_toy.py
```

第二条需本机可启动两个进程并建立 Gloo 通信。示例有 128 个训练样本，每个进程一批 16 个。四轮后单进程应累计 32 次更新，双进程累计 16 次。两者都应产生 `checkpoints/after_epoch_0004.pt`。移除设备屏蔽后，可见 CUDA 时按 `LOCAL_RANK` 选卡，多进程使用 NCCL，需给每个本地进程分配设备。

## 换成自己的任务

按 [train_toy.py](examples/train_toy.py) 构造无参 `build_recipe`，将函数本身传给 `run_training`。每个 rank 选设备并设种子后独立调用一次。模型、数据集和批次计算放在配方中，输出目录和运行参数传给 [run_training](execution/run.py)。公共导入见 [包入口](__init__.py)。

| 对象 | 字段与含义 |
| --- | --- |
| `TrainingRecipe` | `model`、`training_phase`、可选 `evaluation_phase`、可选 `create_optimizer`、可选 `create_learning_rate_scheduler`、`experiment_metadata` |
| `TrainingPhase` | `dataset`、`loader_config`、`training_batch_fn`、可选 `collate_fn`、`drop_last_batch=True` |
| `EvaluationPhase` | `dataset`、`loader_config`、`evaluation_batch_fn`、可选 `collate_fn` |
| `DataLoaderConfig` | `per_process_batch_size`、`num_workers=0`、`pin_memory=None`、`persistent_workers=None` |
| `TrainingBatchOutput` | `loss`（保留梯度图的本地批次平均标量）、`metrics`（`MetricContribution` 映射） |
| `EvaluationBatchOutput` | `metrics`（`MetricContribution` 映射） |

[示例批次函数](examples/toy_task.py)中，训练用 `model(inputs)` 计算平均损失，将仍连着计算图的标量交给运行器。`MetricContribution.from_mean(loss, targets.numel())` 同时记录按元素数加权的指标。评估直接传平方误差之和与元素数。批次函数接收已经迁到设备的 batch，训练时使用传入的模型，反向传播、梯度累积和跨进程归约由运行器执行。

模型移到设备后，`create_optimizer` 接收未包裹的模型。需要不同层使用不同学习率时，见[分层 AdamW](../../docs/training/optimizer.md)。`create_learning_rate_scheduler` 独立可选。成功更新、默认调度和统计口径见[一轮训练的计算](../../docs/training/ddp-runner.md)。

## 主要运行设置

| 设置 | 默认值与作用 |
| --- | --- |
| `output_directory`, `num_epochs` | 必填。epoch 数是含已恢复训练的目标总数 |
| `updates_per_epoch` | `None` 时取最短 rank 的 loader batch 数除以累积步数后向下取整。显式正整数指定每轮成功 update 数并在启动时校验容量 |
| `learning_rate`, `weight_decay` | 均为 `1e-4`，仅供默认 AdamW 使用 |
| `precision` | `float32`。另外支持 CUDA `float16-mixed`、`bfloat16-mixed`，仅 float16 使用 GradScaler |
| `gradient_accumulation_steps`, `maximum_gradient_norm` | `1`、`1.0`。裁剪阈值可设为 `None` |
| `exponential_moving_average_decay` | `None`。提供 `(0, 1]` 的衰减系数时启用 EMA |
| `non_finite_value_action`, `maximum_consecutive_skipped_windows` | `raise`、`10`。`skip-window` 模式允许连续跳过指定窗口数，成功更新后清零 |
| `log_every_n_updates` | `100`，按全局成功 update 数控制训练进度日志 |
| `metric_significant_figures` | `4`。数值格式与显示上限见下文 |
| `resume_from_checkpoint` | `None`。指定完整训练 checkpoint 时恢复到下一个 epoch |
| `process_group_initialization_method`, `process_group_timeout_seconds` | `env://`、`1800`。由外部 launcher 提供 rendezvous 与进程身份 |

<a id="8-观测与产物"></a>

## 观测与产物

| 要回答的问题 | 读取内容 |
| --- | --- |
| 实际启用了哪些参数 | `training_run_config.json` 的 `run_settings` 是入口参数，`experiment_metadata` 由任务填写，`effective_configuration` 记录生效容量、数据量、设备、进程、优化器分组和评估来源。恢复到同一目录会更新快照 |
| 当前执行到哪里 | `training.log` 的启动配置、指标图例和轮末摘要。`M01` 等编号对应图例中的完整指标名 |
| 如何取全局结果 | `metrics.jsonl` 追加写入，按 `run_start` 区分启动与恢复，按 `phase_end` 的 `phase`、`epoch_number`、`update_count` 和 `weight_source` 取 `metrics`。非有限值写成字符串 `"nan"`、`"inf"`、`"-inf"` |
| 哪一份给推理 | `model_weights.pt` 随保存更新，有 EMA 时取 EMA，否则取 raw。它是可交给普通模型的 state dict，未按验证分数筛选 |

### 数值显示

`metric_significant_figures=n` 只影响文本显示。`10^(1-n) ≤ |value| < 10^n` 采用紧凑定点格式，小于 1 时整数位的 `0` 计入 n 位数字，例如 `6.250`、`89.04`、`0.521`。范围外的非零值使用 n 位有效数字的科学计数法。十进制四舍五入后重新计算小数位，进位跨越上界时切换科学计数法。`None` 在 `[0.001, 1000)` 内固定三位小数，范围外采用四位有效数字的科学计数法。

原始值大于 `1000` 时直接显示 `>1000`，使数值列宽度有上界。恰好 `1000` 与负值仍按上述规则渲染。累计值和持久化数值不受影响。

### 从某一轮继续

将 `resume_from_checkpoint` 指向 `checkpoints/after_epoch_0004.pt` 并设置 `num_epochs=6`，会从第 5 轮开始，再训练两轮。`num_epochs` 是含历史的总目标。完整状态见下表。

| 字段 | 含义 |
| --- | --- |
| `next_epoch_index` | 恢复后开始执行的零基 epoch 索引 |
| `update_count` | 已成功提交的 update 总数 |
| `raw_model_state` | raw model 的 state dict |
| `optimizer_state` | optimizer 状态 |
| `learning_rate_scheduler_state` | scheduler 状态，未构建 scheduler 时为 `null` |
| `gradient_scaler_state` | scaler 状态，scaler 未启用时为 `null` |
| `ema_model_state` | EMA 状态，未启用时为 `null` |

恢复时严格加载模型，可选组件的启用情况须匹配。恢复范围限于轮次边界，随机流、预取位置、业务记忆、未提交梯度和连续跳过计数不随文件恢复。各文件独立写入，异常退出后应核对检查点与日志的最后轮次。

`TrainingRunResult` 返回目录、累计轮数与更新数，以及本次调用最后执行的训练和评估指标。若目标已达，本次未执行阶段的指标为空。

## 验证

沿用上面的环境，`CUDA_VISIBLE_DEVICES='' "$PYTHON" -m pytest -q tests/common/training/ddp_runner` 覆盖合成训练、进程信息、预算、恢复及双进程 Gloo。详见[测试要求](../../../tests/docs/common/README.md)和[维护说明](DESIGN.md)。这些检查不覆盖实际 CUDA AMP 或 NCCL。
