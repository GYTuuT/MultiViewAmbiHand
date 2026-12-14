# 一轮训练到底更新了几次

[运行器](../../training/ddp_runner/README.md)用成功的参数更新计算训练进度。读日志时先分清每个进程取了几批、多少批累积成一窗、其中多少窗真的修改了模型。需要追踪调用顺序和进程同步时查[维护说明](../../training/ddp_runner/DESIGN.md)。

## 从 loader 容量推算更新预算

假设两个 rank 各有 13 批，每批 8 个样本，`gradient_accumulation_steps=4`。每个 rank 有 3 个完整窗口，余下 1 批不参与训练。一窗在满批时含 64 个样本。`updates_per_epoch=None` 时取各 rank 最少的批数除以累积步数，向下取整，所以本轮目标为 3 次更新。

| 设置与事件 | 本轮结果 |
| --- | --- |
| 自动预算，三窗均成功 | 完成 3 次更新，每个 rank 消费 12 批 |
| 自动预算，第一窗因非有限值被跳过 | 只剩两窗，达不到 3 次目标，运行器在耗尽完整窗口时报错 |
| 显式目标 2，第一窗被跳过 | 可用后两窗完成 2 次更新 |
| 显式目标 2，前两窗成功 | 每个 rank 消费 8 批即结束训练阶段，剩余预取不计入下一轮 |

默认 `non_finite_value_action="raise"` 直接报错。要允许丢弃窗口需显式用 `"skip-window"`，连续跳过超过 `maximum_consecutive_skipped_windows` 仍会中止。成功后连续计数清零。预留容量和限制连续失败解决的是两个问题。

## loss 和指标分别怎样平均

`training_batch_fn` 返回保留梯度的本地批次平均标量。设 $R$ 个进程、每窗 $K$ 批，更新使用 $\frac{1}{RK}\sum_{r,k}\nabla L_{r,k}$。保留小尾批时它和满批有相同批次权重。若各批有效关节数不同，按所有关节平均得到的梯度可能不同。

指标通过 `MetricContribution(total, count)` 汇总。假设两个 rank 的有效关节误差总和分别为 6 和 3，数量分别为 3 和 1。全局均值为 `(6+3)/(3+1)=2.25`。先求两地均值再取平均会得到 2.5。全局 count 不为正的指标不出现在结果中。被跳过的窗口也不贡献训练指标。

未显式提供 `training_loss` 时运行器给每个成功窗口中的批次记 `total=loss, count=1`。若关心逐关节误差，另外提供有效关节的分子分母。进度行用于观察本地进展，比较实验时读轮末摘要或 `metrics.jsonl` 的全局结果。

## 学习率和 EMA 何时变化

一次成功更新推进一次 optimizer、scheduler、EMA 和 `update_count`。默认调度以 `scheduler_tick / updates_per_epoch` 表示连续轮次。先从最低比例线性升到峰值，再按半余弦降回最低比例（默认 0.001）。`warmup_epochs=None` 取总轮数的十分之一向下取整，限制在 1 到 5 轮，传 0 可关闭 warmup。自定义调度工厂接收优化器和计划总更新数。分组倍率由[优化器](optimizer.md)控制。

## 如何比较训练和评估

训练使用 `DistributedSampler` 打乱并等长分片，单进程也沿用这套轮次语义。`drop_last_batch=True` 时分片和组批都会丢尾。关闭后可能补齐索引，同一条记录可能计入多次，训练指标对应实际访问。评估按 rank 步长分配，无补齐，保留末尾小批。启用 EMA 时训练统计来自 raw，评估和普通权重导出来自 EMA。评估不选择最佳轮次。核对 `weight_source` 后再比较同一指标。续训保留历史 `update_count`，日志轮次从 1 开始，详见[检查点与恢复](../../training/ddp_runner/README.md#8-观测与产物)。
