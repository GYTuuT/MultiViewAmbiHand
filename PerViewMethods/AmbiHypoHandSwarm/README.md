# AmbiHypoHandSwarm 单视角网络

`PoseDynamics` 用一次图像编码预测 MANO 帧姿态，并按需生成同帧姿态假设和相邻采样步的运动增量。`HeatmapTrans` 独立预测关节热图和单个 root 深度，再把 root 像素样本反投影到同一深度平面。

## 最小推理路径

两张网都接收值域为 `[0,1]` 的 canonical-right RGB crop。`PoseDynamics` 需要样本的 MANO 形状基标记，`HeatmapTrans` 需要与裁剪及镜像匹配的 `proj_K`。加载各自的任务权重后，在 `torch.inference_mode()` 中执行下面两次调用。

```python
frame = pose.predict_frame(crop_rgb, use_native_left_shapedirs, num_pose_samples=4)
root_translation = translation.predict_frame(crop_rgb, proj_K)
```

权重加载、跨 chunk 状态和可独立运行的 CPU 示例见[推理指南](docs/inference.md)。输入字段、单位和掩码见[输入输出契约](docs/io-contracts.md)。

## 训练与每轮评估

从仓库根目录运行所需入口。HeatmapTrans 独立训练。PoseDynamics 先训练 Stage 1，再从同一份 Stage 1 导出分别训练 Pose sampler 与 Motion，最后合并两个分支。

```bash
PY=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_heatmap_trans.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_pose_stage1.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_pose_sampler.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/launch_motion.py
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/launch_training/merge_pose_dynamics.py

# 先在 ExportConfig 中填写 run_directory 与轮次，再用某一轮 checkpoint 的 EMA 状态替换运行目录的 model_weights.pt
$PY PerViewMethods/AmbiHypoHandSwarm/scripts/export_epoch_weights.py
```

正式配方、设备选择、运行目录和续训见[训练指南](docs/training.md)。每轮指标及其来源归约见[评估指南](docs/evaluation.md)。

## 配置与验证

### 原生热图解码

原生解码库在首次真正使用原生路径时自动构建。对应设备的 `.so` 缺失或无法加载时，加载器会按当前环境编译 CPU 和/或 CUDA 后端；DDP 多进程的首次构建会串行执行。自动构建失败时，`auto` 后端回退到 PyTorch，`native` 后端报错。

也可以从仓库根目录用项目环境手动预构建。仅构建 CPU 时加 `--cpu-only`。

```bash
PATH=/home/gyting/miniconda3/envs/env_Pytorch_213/bin:$PATH \
python -m PerViewMethods.AmbiHypoHandSwarm.HeatmapTrans._decode.build
```

共享库安装在 [`HeatmapTrans/_decode`](HeatmapTrans/_decode)。工具链要求及重新加载步骤见[开发指南](docs/development.md#原生热图解码)，后端选择见[推理指南](docs/inference.md#热图解码后端)。

### 测试

```bash
OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/PerViewMethods/AmbiHypoHandSwarm
```

资源要求和覆盖范围见[仓库测试指南](../../tests/docs/PerViewMethods/AmbiHypoHandSwarm.md)。

## 阅读导航

| 目标 | 入口 |
| --- | --- |
| 两张网络的结构、坐标约定与各阶段监督 | [网络机制](docs/model.md) |
| 帧 batch、Motion 窗口与流式状态 | [输入输出契约](docs/io-contracts.md) |
| 权重装配、推理调用与解码后端 | [推理指南](docs/inference.md) |
| 训练配置、阶段交接、产物与恢复 | [训练指南](docs/training.md) |
| 每轮指标、归约与评估范围 | [评估指南](docs/evaluation.md) |
| 源码职责和修改起点 | [代码地图](docs/code-map.md) |
| 文档联动和验证命令 | [开发指南](docs/development.md) |
