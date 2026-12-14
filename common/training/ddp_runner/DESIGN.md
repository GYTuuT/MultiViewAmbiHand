# 运行器的状态、同步和故障边界

从 [run_training](execution/run.py) 追踪一次调用。对外配方和文件格式见[接入指南](README.md)，预算和指标的数值示例见[更新与统计](../../docs/training/ddp-runner.md)。以下按一轮执行中各进程必须协调的时刻组织。

## 启动时确定哪些事实

[ProcessContext](process.py) 读取外部启动器提供的进程身份，选择设备并在需要时建立进程组。单进程可直接调试。已有进程组和本次创建的组有不同生命周期，退出时只销毁自己创建的组。运行目录以 rank 0 为准。所有 rank 参与进程信息收集，只有主进程写日志。

每个进程独立调用 [recipe](recipe.py) 中的工厂。先构建 loader，再由 [budget.py](execution/budget.py) 以最短分片确定可用完整窗口。这样某个 rank 不会因为本地批次更多而独自进入下一次梯度同步。显式预算超出容量在启动时报错，运行中提前耗尽则检查实际迭代数量与声明长度。

[组件构建](optimization/components.py)使用原模型参数，训练前向可通过 DDP 包装，共享同一批参数。[TrainingState](optimization/state.py) 持有跨轮组件和计数。恢复在组件建好后、执行新一轮之前进行。快照中的运行事实来自 [run_facts.py](run_facts.py) 和入口收集的有效配置。

## 切换轮次时谁还在读数据

[数据加载](execution/data.py)以 `random_seed + global_rank` 播种 loader 生成器，从 `torch.initial_seed()` 派生 worker 的 Python 和 NumPy 种子。`pin_memory=None` 随 CUDA 启用，`persistent_workers=None` 随正 worker 数启用。设备迁移递归处理 Tensor、映射、列表、元组和 namedtuple。样本掩码和时序状态交给任务解释。

达到本轮 update 目标后立即停止取数并推进 sampler 的 `set_epoch`。下一轮丢弃余下数据和旧预取。本轮评估与 checkpoint 仍读取本轮 Dataset 状态。持久 worker 在 reset 时处理完已派发的旧任务，`_TrainingSampler` 在生成新索引时才通知 dataset 已有的可选 `set_epoch`，因此在途任务仍读取原轮次的共享状态。非持久 worker 在下一次训练迭代器创建时复制 dataset，所以 dataset 的 `set_epoch` 在该迭代器创建之前、且仅在该轮实际执行时调用。

## 同一窗口内哪些操作同步

[epoch.py](execution/epoch.py) 把取批、前向、有限性检查和反向组织成完整窗口。中间批次使用 `no_sync()`，最后一批在反向中完成 DDP 平均。任一进程的非有限 loss 都影响整窗。同步前向已经建立 reducer 状态时，即便准备丢弃窗口仍要完成所需反向，否则下一轮同步可能失配。

[commit_window](optimization/update.py) 是成功计数的推进点。先取消梯度缩放，按实际反向批数平均，再以梯度无穷范数检查非有限值并跨进程合并判断。通过后才裁剪、执行优化器步、更新 scaler、清梯度、推进调度与 EMA，最后增加 `update_count`。精度与缩放配置由 [precision.py](optimization/precision.py) 建立。

非有限梯度分支先清梯度，按策略报错或跳过。启用 scaler 时，跳过该次梯度更新仍可能更新缩放因子。检查失败路径要同时看梯度清理、连续跳过计数和本窗指标是否被丢弃。成功窗口的指标才会并入整轮。

## 评估为什么绕开 DDP 包装

[评估](execution/evaluation.py)使用 raw 模型或 `ema_model.module`。开始前从 rank 0 同步缓冲区，在 eval、inference_mode 和对应精度环境中执行。各分片长度可以不同，甚至为空。直接调用普通模型可避免 DDP 前向要求相同的通信次数，任务批次函数也应避免依赖各 rank 有相同步数。

[指标归约](reporting/metrics.py)先取得各 rank 指标名的并集，再按统一顺序用 FP64 汇总每项的 total 和 count。没有该项的进程贡献两个零。若本地进展正常而全局指标缺失，先查该指标的全局分母。

## 退出前哪些状态落盘

[RunLog](reporting/run_log.py) 负责文本和结构化记录，[formatting.py](reporting/formatting.py) 只改变显示。评估结果不会改变保存轮次。[checkpoint.py](execution/checkpoint.py) 将完整状态和普通推理权重分别安装到目标路径，单文件替换不能保证它们与日志同步完成。核对恢复问题应以完整状态里的 `next_epoch_index`、`update_count` 为起点。

修改迭代边界时看 [test_update_budget.py](../../../tests/common/training/ddp_runner/test_update_budget.py) 的短分片、预取、跳步和恢复用例。修改进程收集时看 [test_process_summary.py](../../../tests/common/training/ddp_runner/test_process_summary.py)。修改控制台展示时可在 Linux 仓库根目录以项目 Python 运行 [check_reporting.py](examples/check_reporting.py)，需要伪终端和双进程 Gloo。
