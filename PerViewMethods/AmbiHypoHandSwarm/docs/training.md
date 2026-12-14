# 训练入口

四个训练入口与权重合并入口的配置、梯度边界、阶段交接、产物与恢复。各网络机制见 [model.md](model.md)，推理与权重交接见 [inference.md](inference.md)。

训练均从仓库根目录启动，数据、设备与权重路径在各入口文件内设置。运行根目录为 `PROJECT_PATH_MANAGER.run_root / "PerViewMethods" / "AmbiHypoHandSwarm-<Backbone>"`，`<Backbone>` 是入口 `model.backbone_type` 的驼峰写法，例如 `vit_base` 对应 `AmbiHypoHandSwarm-VitBase`。各阶段的运行目录平铺在运行根目录下，命名规则见[运行目录与命名](#运行目录与命名)。

```bash
PY=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python

# HeatmapTrans：单阶段，混合帧数据
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_heatmap_trans.py

# PoseDynamics Stage 1（帧混合）
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_pose_stage1.py

# Pose sampler（需先有 Stage 1 导出）
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_pose_sampler.py

# Motion（需先有同一份 Stage 1 导出；chunk 混合）
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_motion.py

# 合并：Stage 1、Pose sampler 与 Motion 的导出合成一份 PoseDynamics 权重
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/merge_pose_dynamics.py

# 用某一轮 checkpoint 的 EMA 状态替换运行目录的 model_weights.pt（在入口配置中填写轮次）
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/export_epoch_weights.py
```

## 资源与数据来源

正式入口直接构建项目拥有的混合数据集，训练资源通过 [ProjectPathManager](../../../ProjectPathManager.py) 定位。HeatmapTrans、Stage 1 与 Pose sampler 使用 [FrameMixtureDataset](../../../data/MIXTURE/frame.py)，Motion 使用 [TemporalMixtureDataset](../../../data/MIXTURE/temporal.py)。帧数据集参数由 `FrameDataConfig` 描述，时序数据集参数由 `TemporalDataConfig` 描述；两者的 `recipe_path=None` 分别表示使用[单帧配方](../../../data/MIXTURE/recipes/frame.json)与[时序配方](../../../data/MIXTURE/recipes/temporal.json)，来源、预算与调度见[混合数据集整理](../../../data/docs/mixtures.md)。

数据集负责裁剪、图像增广、相机与姿态变换和监督假设构造。模型输入与 GT 使用变换后的同一裁剪与坐标系。评估按来源拆分并归约误差，来源及指标计数见 [evaluation.md](evaluation.md#评估入口与归约)。

## 配置层级与参数流向

四个正式训练入口各自定义冻结的 `RunConfig`。每段配置对应一个消费方。

```text
RunConfig.training -> launch_*_training -> run_training / optimizer
RunConfig.model    -> create_pose_dynamics / create_heatmap_trans
RunConfig.data     -> FrameMixtureDataset / TemporalMixtureDataset
RunConfig.loss     -> 本阶段 training_batch_fn
run_root / resume / stage1_directory / pretrained_backbone_source
                   -> 运行目录、恢复、阶段交接与初始化
```

配置类型见 [training/configs.py](../training/configs.py)。[training/recipes.py](../training/recipes.py) 为每个阶段提供独立的 builder，用具名参数装配模型、数据集和损失。

- HeatmapTrans 与 Stage 1 的 backbone 参与更新；`pretrained_backbone_source` 是入口字段，恢复本阶段 checkpoint 时不再重复加载预训练 backbone。
- 入口的 `run_root` 留空时，新运行写入 `model.backbone_type` 对应的运行根目录；显式填写时直接使用所填目录。
- Pose sampler 与 Motion 冻结 Stage 1 帧网络。新开训练从 `stage1_directory/model_weights.pt` 严格加载完整模型，`stage1_directory` 留空时取运行根目录下唯一的 Stage 1 导出；续训使用对应阶段的 checkpoint。两条路径都跳过单独的 backbone 预训练权重初始化。
- Pose sampler 的 `data.num_hypotheses` 同时决定训练监督姿态数和训练、评估的采样数。
- Pose sampler 用 `PoseDynamicsModelConfig.target_rotvec_noise_std` 配置训练目标残差的旋转向量逐分量高斯噪声，单位为 rad，正式入口沿用默认值 `0.05`。设为 `0` 可训练无扰动对照，或按原目标继续旧的无噪运行。所用值记录在 `training_run_config.json` 的 `experiment_metadata.model` 中。
- Motion 的 builder 使用 `model.memory_capacity` 设置数据集的历史窗口长度。

例如 Stage 1 的入口配置与调用关系如下：

```python
config = RunConfig(
    training=TrainingConfig(
        cuda_devices=(2, 3),
        per_process_batch_size=96,
        num_epochs=15,
        updates_per_epoch=10_000,
        learning_rate=1e-4,
        num_workers=4,
        precision="bfloat16-mixed",
    ),
    loss=PoseStage1LossConfig(weight_pose=1.0),
)
launch_pose_stage1(config)
```

四个正式入口的 `training` 块显式设置 `cuda_devices`、每卡 batch、epoch 数、每轮更新数、基础学习率、DataLoader workers 和精度，其余字段沿用 `TrainingConfig` 默认值。每一段都可以在入口中通过 `dataclasses.replace` 调整。`torchrun` 重新执行入口脚本，因此实验配置需要由该脚本重建。

`TrainingConfig.updates_per_epoch` 是必填的每轮成功更新数。`training/recipes.py` 以 `更新数 × 梯度累积步数 × 每进程 batch size × 实际 world_size` 计算训练态 MIXTURE 的每轮访问数。评估使用选定测试来源的完整划分。

## 默认训练配置

下表汇总四个正式入口的默认配置。模型字段的完整默认值见 `PoseDynamicsModelConfig` 与 `HeatmapTransModelConfig`，数据字段见对应的数据配置。

| 配置 | HeatmapTrans | Pose Stage 1 | Pose sampler | Motion |
| --- | --- | --- | --- | --- |
| 图像分辨率 | 256 | 256 | 256 | 256 |
| backbone 与首次训练权重来源 | `vit_base`，DINOv3 预训练权重 | `vit_base`，DINOv3 预训练权重 | `vit_base`，完整 Stage 1 导出 | `vit_base`，完整 Stage 1 导出 |
| 冻结 backbone | 否 | 否 | 是 | 是 |
| 模型配置覆盖 | 无 | 无 | `flow_steps=3` | 无 |
| epoch 数 | 15 | 15 | 10 | 10 |
| 每轮 / 总成功更新数 | 10,000 / 150,000 | 10,000 / 150,000 | 5,000 / 50,000 | 5,000 / 50,000 |
| warmup 轮数 / 成功更新数 | 3 / 30,000 | 3 / 30,000 | 3 / 15,000 | 3 / 15,000 |
| 训练进度日志间隔 | 100 次成功更新 | 同左 | 同左 | 同左 |
| 每卡 batch | 96 张图像 | 96 张图像 | 128 张图像 | 24 个窗口 |
| 梯度累积步数 | 1 | 1 | 1 | 1 |
| 每轮 MIXTURE 访问数 | 1,920,000 帧次 | 1,920,000 帧次 | 1,280,000 帧次 | 240,000 窗口次 |
| 数据集假设数 N | 1 | 1 | 30 | 1 |
| 姿态假设数 S | 不适用 | 不适用 | 30，训练与评估相同 | 不适用 |
| chunk 长度 / 历史长度 | 不适用 | 不适用 | 不适用 | 19 / 9 |
| 基础学习率 / weight decay | 1e-4 / 0.05 | 同左 | 同左 | 同左 |
| DataLoader workers | 6 | 4 | 6 | 12 |
| 可见 GPU / 精度 | `(2, 3)` / bfloat16-mixed | 同左 | 同左 | `(0, 1)` / bfloat16-mixed |

Motion 配方把数据集的 `memory_capacity` 设为模型的记忆容量，所以训练窗口的历史长度与记忆槽一致。Motion 入口的时间增广设置为：

| 配置键 | 值 | 含义 |
| --- | ---: | --- |
| `chunk_size` | 19 | 当前段长度 |
| `reverse_probability` | 0.2 | 反转窗口采样方向 |
| `history_shortening_probability` | 0.25 | 隐藏较早的历史观测 |
| `window_shift_radius` | 8 | 训练窗口起点扰动半径，以采样步计 |
| `stride_probability` | 0.1 | 以一定概率降低采样率 |
| `stride_min_fps` | 5.0 | 降采样目标下限；本来更慢的来源保持原始速率 |

阶段 builder 用 `RunConfig.loss` 的字段为对应 step 绑定损失权重。`training/steps/` 的默认权重来自同一组配置类型。

| 阶段 | 损失配置 | 字段 |
| --- | --- | --- |
| HeatmapTrans | `HeatmapTransLossConfig` | `weight_heatmap`、`weight_depth_coefficient` |
| Pose Stage 1 | `PoseStage1LossConfig` | `weight_pose`、`weight_shape`、`weight_root_aligned_joints`、`weight_local_finger_joints`、`weight_weak_projection`、`weight_heatmap` |
| Pose sampler | `PoseSamplerLossConfig` | `weight_root_flow`、`weight_finger_flow`、`weight_sample0_rotation`、`weight_sample0_joints`、`weight_best_sample_joints`、`weight_sample0_local_finger_joints`、`weight_best_sample_local_finger_joints` |
| Motion | `MotionLossConfig` | 四项损失权重、`multi_edge_start_fraction`、`multi_edge_ramp_fraction` |

Stage 1 默认以 `0.1` 的权重加入局部手指关节损失。构造 `RunConfig.loss` 中的 `PoseStage1LossConfig` 时，可用 `weight_local_finger_joints` 设置该权重。

Pose sampler 对 sample 0 与 best-of-S 各加入一项单位 root 手指关节损失，默认权重同为 `0.1`，分别由 `weight_sample0_local_finger_joints` 与 `weight_best_sample_local_finger_joints` 设置。两项使用冻结 Stage 1 β 解码，Best-of-S 按该损失自身的误差逐手选最小样本。

模型宽度、层数等构建选项放在 `RunConfig.model`，数据配方和增广放在 `RunConfig.data`，更新预算、优化器与 runner 设置放在 `RunConfig.training`。

## 优化器、调度与启动

优化器为 AdamW。`create_layerwise_adamw` 按 backbone 深度分组：任务头用基础学习率，backbone 自深至浅逐层乘 0.85。至多一维的参数（偏置与归一化的仿射参数）、名称段以 `norm` 开头或以 `_norm` 结尾的参数、名称段为 `embedding` 或以 `_embedding` 结尾的参数，以及名称段为 `cls_token`、`mask_token`、`storage_tokens`、`query`、`queries`、`roles` 的参数不使用 weight decay。每次成功更新使用梯度范数上限 1.0，EMA 衰减 0.999。

四个入口都使用 `TrainingConfig.warmup_epochs` 设置线性 warmup，默认在第 3 轮结束时达到峰值，随后按半余弦衰减到峰值的 0.001。三个帧类入口使用共享 runner 的 scheduler，Motion 使用 `ScheduledMotionStep`。Motion 的多边乘积损失权重在总更新进度达到 10% 前为 0，从 10% 到 20% 线性增至 0.2，此后保持 0.2。梯度累积或失败更新不推进调度。runner 的更新、检查点与恢复机制见 [DDP 训练运行器](../../../common/docs/training/ddp-runner.md)。

`cuda_devices=None` 保留全部可见 GPU。可见设备为零张或一张时在当前进程运行，多张时用 `torchrun --standalone` 每卡启动一个 worker。显式填入元组时，启动器先按当前可见列表的零基索引选择设备，再通过 `torchrun` 重启同一脚本，单元素元组也走这条路径。例如 `(0, 2)` 选择当前可见列表的第一张和第三张卡。各正式入口使用 `bfloat16-mixed`。只用 CPU 调试时设 `cuda_devices=None`、`precision="float32"`，并在无可见 GPU 的进程环境中启动。

脚本自动启动多个本地 rank 时，会在调用 `torchrun` 前为未设置的 `OMP_NUM_THREADS` 提供默认值 `1`。已有的环境设置由各 rank 继承。每个 rank 的 DataLoader 进程数由 `training.num_workers` 单独控制。

## 运行目录与命名

每次新训练的目录名为 `<阶段名>-<本机启动时间>`，阶段名用驼峰命名，时间精确到秒，例如 `HeatmapTrans-261126144534`。同一运行根目录下同一阶段在同一秒再次启动时，目录名依次追加 `-2`、`-3`。DDP 各 rank 共用同一目录，由 rank 0 创建后经 runner 广播。

| 阶段 | 运行目录 |
| --- | --- |
| HeatmapTrans | `<运行根目录>/HeatmapTrans-<时间>` |
| Pose Stage 1 | `<运行根目录>/PoseStage1-<时间>` |
| Pose sampler | `<运行根目录>/PoseSampler-<时间>` |
| Motion | `<运行根目录>/Motion-<时间>` |
| 合并权重 | `<运行根目录>/PoseDynamics-<时间>` |

运行目录不表达权重来源。Pose sampler 与 Motion 从哪一份 Stage 1 导出初始化，记录在该运行的 `training_run_config.json` 中（实验元数据的 `stage1_weights`）；分支运行本身与 Stage 1 运行平级，都建在运行根目录下。

两个下游分支的 Stage 1 目录由入口的 `stage1_directory` 指定；留空时在运行根目录下选择唯一含 `model_weights.pt` 的 `PoseStage1-*` 运行。没有匹配的导出时抛出 `FileNotFoundError`，匹配到多个时抛出 `ValueError` 并列出候选名称。合并入口按同样规则在运行根目录下选择 Stage 1、Pose sampler 与 Motion 各一份导出，存在多个候选时用 `ExportConfig` 的 `stage1_directory`、`sampler_run_name` 和 `motion_run_name` 指定。

## 训练路径与梯度边界

| 阶段 | 优化模块 | 固定模块 | 主要输入与输出 |
| --- | --- | --- | --- |
| HeatmapTrans | backbone、热图头、深度条件器、系数头 | 无 MANO 参与 | 单帧与 GT 2D、深度 → 两项损失 |
| Pose Stage 1 | backbone、角色条件器、五个回归头、小热图头 | `sampler`、`motion` | 单帧与 GT → 八项损失 |
| Pose sampler | 证据编码器与两条残差 Flow | `frame_pose`、`motion` | 单帧与 N 个姿态目标 → 七项损失 |
| Motion | 角色投影、记忆注意、配对解码器、增量与尺度头 | `frame_pose`、`sampler` | 历史与当前窗口 → 四项损失 |

两个下游阶段把 `frame_pose` 的全部参数置为不需要梯度并保持在评估模式。帧网络的输入图像也不需要梯度，所以帧前向不建立 autograd 图，下游损失的梯度只到达本阶段的模块。尺度头的条件另经 detach，尺度 NLL 的梯度只到尺度头。MANO 解码器没有参数，生成姿态经过它解码时仍可获得梯度。

## 从 Stage 1 到两个分支与合并

1. HeatmapTrans 入口直接训练，无需交接；产物 `model_weights.pt` 即完整推理权重。
2. 训练 Stage 1 入口，取得该 run 的 `model_weights.pt`。
3. Stage 1 完成后可以分别启动 Pose sampler 与 Motion，两者互不依赖，但必须使用同一份 Stage 1 导出。新建的下游训练先以 `strict=True` 加载这份完整导出，再选择自己的可训练分支，并把所用路径记入实验元数据的 `stage1_weights`。
4. 分支续训时在入口填写 `resume_from_checkpoint`，权重由该 checkpoint 恢复，不再加载 Stage 1 导出；日志和后续权重继续写入这个 checkpoint 所属的运行。
5. 两个分支都完成后运行合并入口。它在同一个运行根目录下选择 Stage 1、Pose sampler 与 Motion 各一份导出，核对两个分支中冻结的帧网络与 MANO 权重与 Stage 1 导出相同，再按 `flow_steps=3` 与工厂默认的记忆容量构建模型并严格加载合并结果。权重写入运行根目录下的 `PoseDynamics-<时间>/model_weights.pt`，同目录的 `weight_sources.json` 以 `pose_stage1`、`pose_sampler`、`motion` 三个键记录这三份导出的路径。
6. 推理加载合并权重或单个分支导出的构建方式见 [inference.md](inference.md#训练阶段选择与权重交接)。

Motion 的训练与评估都从空状态处理完整窗口。直接调用的参数与边定义见[输入输出契约](io-contracts.md#motion-训练窗口)。Pose sampler 正式入口为训练和评估传入 `S=30`，训练 step 要求 `num_pose_samples > 0`。

## 训练产物与恢复

rank 0 在 run 目录中追加 `training.log` 与逐轮指标的 `metrics.jsonl`，并写入 `training_run_config.json`。`run_settings` 记录入口设置，`experiment_metadata` 记录 recipe 的配置输入，`effective_configuration` 记录实际生效的 loader 与优化配置。训练集每轮访问数见 `effective_configuration.training_loader.samples`，`global_batch_size_per_update` 按满批计算。实验元数据含阶段、模型、数据集、损失配置、学习率与 weight decay，Pose sampler 另含 `num_pose_samples`，新建的下游训练另含 `stage1_weights`。

| 文件 | 内容 | 使用位置 |
| --- | --- | --- |
| `model_weights.pt` | 完整模型的纯 `state_dict`；启用 EMA 时导出 EMA 权重，否则导出原始模型参数 | 阶段交接、合并与完整推理加载 |
| `checkpoints/after_epoch_XXXX.pt` | 模型、优化器、学习率调度器、EMA 与轮次、更新计数等恢复状态 | `RunConfig.resume_from_checkpoint` |

每个成功完成的 epoch 评估一次并保存一次 checkpoint，每次保存同时更新 `model_weights.pt`。`updates_per_epoch` 决定相邻评估和保存之间的成功更新数。评估与模型导出默认使用 EMA，训练损失记录来自原始训练模型。恢复仍走原训练入口并保持结构一致。`num_epochs` 是包含已完成轮次的目标总数。使用不同的每轮预算恢复时，最终更新数等于 checkpoint 的更新数加上剩余轮数乘以新的 `updates_per_epoch`。恢复以完整的轮次边界和已保存的优化器状态为单位，随机数状态不进入 checkpoint，因此续训的随机轨迹可能变化。Motion 的日程状态随学习率调度器一起恢复，多边乘积权重在恢复后立即与更新进度重同步。

要把某一轮的权重作为导出时，在 [export_epoch_weights.py](../scripts/export_epoch_weights.py) 的入口配置中显式填写 `run_directory` 和轮次后运行；未填写 `run_directory` 会直接报错，脚本不会自动搜索 run。脚本读取 `checkpoints/after_epoch_XXXX.pt` 保存的 EMA 状态，替换同一运行目录下的 `model_weights.pt`，轮次与 `metrics.jsonl` 的 `epoch_number` 相同。checkpoint、日志和指标文件不变，因此换成其他轮次后，原来那一轮的导出可以用同一脚本恢复。
