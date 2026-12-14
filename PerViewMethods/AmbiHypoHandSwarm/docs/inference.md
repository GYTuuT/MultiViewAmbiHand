# 权重装配与推理

训练阶段选择、权重交接与合并，以及两张网络的推理接口。各网络机制见 [model.md](model.md)，训练入口与产物见 [training.md](training.md)。

## 训练阶段选择与权重交接

PoseDynamics 的 `set_training_stage(stage, *, freeze_backbone=True)` 用于训练装配，须在构建 DDP 与优化器之前调用。`stage` 取 `"stage1"`、`"pose_sampler"` 或 `"motion"`。

| 阶段 | 可训练参数 | 处于训练模式的子树 |
| --- | --- | --- |
| `stage1`，`freeze_backbone=False` | backbone、角色条件器、五个回归头、小热图头 | 整个 `frame_pose` |
| `stage1`，`freeze_backbone=True` | `frame_pose` 中除 backbone 以外的参数 | 同上，backbone 保持在 eval |
| `pose_sampler` | `sampler` | `sampler`；`frame_pose` 在 eval 下提供条件 |
| `motion` | `motion` | `motion`；`frame_pose` 在 eval 下提供条件 |

未被选中的分支不参与优化并处于评估模式。`train(mode)` 会保持这一划分：进入训练模式时只打开当前阶段的子树，并在 backbone 的 `cls_token` 不需要梯度时把 backbone 留在 eval。MANO 解码器只有 buffer、没有参数，不参与优化。HeatmapTrans 是单阶段网络，没有阶段选择，用 `train()` / `eval()` 切换执行模式；训练入口以 `freeze_backbone=False` 构建，端到端更新。

首次训练 Pose sampler 或 Motion 时，先用 `strict=True` 加载 Stage 1 的完整 `model_weights.pt`，再选择可训练分支。Stage 1 实例化完整模型，导出也包含尚未训练的两个下游分支。同阶段续训由 runner 恢复完整 checkpoint。阶段入口和产物见 [training.md](training.md#从-stage-1-到两个分支与合并)。

`training.checkpoints.merge_pose_dynamics_state_dicts(stage1, pose_sampler, motion)` 把三份 `state_dict` 合成一份：`frame_pose.` 与 `mano.` 取自 Stage 1，`sampler.` 取自 Pose sampler，`motion.` 取自 Motion，返回的张量直接引用源张量。合并入口在调用它之前，还会逐一比较两个分支导出中冻结的帧网络与 MANO 权重和 Stage 1 导出是否相同，从而识别 Stage 1 续训之前留下的旧分支。合并结果用 `model.load_state_dict(merged, strict=True)` 加载。合并后的目录只有两个文件：`model_weights.pt` 与 `weight_sources.json`，后者以 `pose_stage1`、`pose_sampler`、`motion` 三个键记录这三份导出的路径。

按对应训练配方还原模型配置。正式配方的 Pose sampler 用 `flow_steps=3`，Motion 沿用工厂默认的记忆容量 9，合并模型同时采用这两项设置；积分步数的工厂默认值是 10。即使严格加载通过，也要从构建参数恢复积分步数和记忆槽数。加载完整任务权重时可传 `pretrained_backbone_source=None`，省去单独读取 backbone 预训练权重。

## 构建与推理示例

以下使用默认正式配方的 ViT-Base 权重。`pose_weights_path` 指向合并导出的 `model_weights.pt`，`heatmap_trans_weights_path` 指向 HeatmapTrans 导出的同名文件。输入为 `[B,3,H,W]`、值域 `[0,1]` 的 canonical-right RGB crop。`use_native_left_shapedirs` 和 `proj_K` 与图像位于同一设备。

```python
import torch

from PerViewMethods.AmbiHypoHandSwarm.factory import (
    create_heatmap_trans,
    create_pose_dynamics,
)

pose = create_pose_dynamics(pretrained_backbone_source=None, flow_steps=3)
pose.load_state_dict(
    torch.load(pose_weights_path, map_location="cpu", weights_only=True), strict=True
)
pose.to(crop_rgb.device).eval()

translation = create_heatmap_trans(pretrained_backbone_source=None)
translation.load_state_dict(
    torch.load(heatmap_trans_weights_path, map_location="cpu", weights_only=True),
    strict=True,
)
translation.to(crop_rgb.device).eval()

with torch.inference_mode():
    frame = pose.predict_frame(crop_rgb, use_native_left_shapedirs, num_pose_samples=4)
    root_translation = translation.predict_frame(
        crop_rgb, proj_K, num_wrist_samples=3
    )
```

`frame["mano_pose"]` 为 `[B,16,3,3]`，包含相机系 root 朝向和父关节相对手指旋转。`num_pose_samples=S>0` 追加 `pose_samples` 与 root 对齐的 `joint_samples_m`，样本 0 从先验均值积分。`proj_K` 是与裁剪及镜像匹配的 `[B,3,3]` 针孔内参。`root_translation["pred_trans"]` 为 `[B,U,3]`，单位 m，U 个样本共用 `pred_depth`，第 0 个对应 root 热图均值。其余输出见[网络机制](model.md)。

### 跨 chunk 推理

```python
with torch.inference_mode():
    state = None
    for crops, basis_flags, real_steps, observed, continuous in track_chunks:
        frames, motion, state = pose.forward_chunk(
            crops, basis_flags, real_steps, observed, continuity=continuous, state=state
        )
        usable_global_delta = motion["global_delta"][motion["pair_valid"]]
```

每行跨 chunk 保持同一条轨迹。读取帧观测时使用 `real_steps & observed`，读取运动边时使用 `pair_valid`。更换轨迹时重新设 `state=None`。形状、掩码和状态推进见 [io-contracts.md](io-contracts.md#流式接口与-motionmemory)。

## 常用调用选择

| 目的 | 调用 | 特点 |
| --- | --- | --- |
| 只取确定性帧姿态 | `pose.predict_frame(crop_rgb, use_native_left_shapedirs)` | 不消耗随机数 |
| 帧姿态加同帧假设 | `pose.predict_frame(..., num_pose_samples=S)` | 样本 0 确定；`S>1` 时消耗 CPU 上的随机数 |
| 流式运动边 | `pose.forward_chunk(..., state=state)` | 状态跨 chunk 延续 |
| 运动边加同帧假设 | `pose.forward_chunk(..., num_pose_samples=S)` | 复用同一次帧前向 |
| Motion 训练窗口 | `pose(crops, flags, step_valid=..., observation_valid=...)` | 从空状态处理整窗，返回帧与边的合并字典 |
| 确定性 root 平移 | `translation.predict_frame(crop_rgb, proj_K)` | `U=1`，取热图 root 均值像素 |
| root 平移多样本 | `translation.predict_frame(crop_rgb, proj_K, num_wrist_samples=U)` | 样本 0 为均值；`U>1` 时消耗裁剪所在设备的随机数；全部样本落在同一深度平面 |

`predict_frame` 与 `forward_chunk` 自身不关闭梯度，上面的示例用 `torch.inference_mode()` 包住。重复调用多样本推理会消耗随机数，样本 0 的结果不受影响。

## 热图解码后端

HeatmapTrans 的 `heatmap_decode_backend` 选择矩解码的执行实现，可以在同一实例的前向之间修改；FramePose 的小热图固定使用 `auto`。

| 后端 | 行为 |
| --- | --- |
| `"auto"`（默认） | eager 下优先使用输入设备支持的原生库；库缺失或无法加载时首次调用会尝试编译，编译失败或输入超出支持范围时使用 PyTorch。`torch.compile` 跟踪时使用 PyTorch |
| `"python"` | 直接执行 `joint_heatmaps.py` 中的 PyTorch 实现 |
| `"native"` | 要求输入设备的原生实现可用；库缺失时会尝试编译，构建失败或输入不受支持时抛出 `RuntimeError`；可用于推理对照和计时 |

原生库位于 `HeatmapTrans/_decode/`，CUDA 库依赖 CPU 库的算子注册。首次使用时，加载器在库缺失或无法加载的情况下按当前环境构建对应后端；构建过程在库目录上加进程间锁，DDP 多进程只有一个 rank 执行编译。首次前向可能因编译停顿，后续进程直接加载已有库。原生路径支持 eager 模式下的 FP32、BF16 和 FP16 热图，CUDA 热图每边最多 128 格且总计最多 8192 格。输出为输入设备上的 FP32 统计量。重建失败时 `auto` 回退到 PyTorch，`native` 报错；原生运行期错误仍向调用方报出。构建方法和工具链要求见 [development.md](development.md#原生热图解码)。

CUDA 库与构建时的 CUDA toolkit、驱动和目标 GPU 架构绑定。未设置 `TORCH_CUDA_ARCH_LIST` 时，PyTorch 默认按可见 GPU 架构构建并为最后一项附带 PTX；显式限制架构时，如需跨代复用请加入 `+PTX`。混合架构机器共享同一 checkout 时，建议显式设置覆盖所有目标架构的 `TORCH_CUDA_ARCH_LIST`（含 `+PTX`），或为不同架构使用独立 checkout。在另一架构上复用后若报 `no kernel image is available for execution on the device`，在目标 GPU 上手动重新构建，或删除对应 `.so` 后让 `auto` 重建。

触边恢复模式由构建时的 `heatmap_edge_mode` 决定，默认 `"analytic"`，可传 `"fit"`。对缓存的原始热图（`pred_hm` 或 `joint_heatmaps`）可以按次调用 `decode_heatmap_moments(heatmaps, (H, W), edge_mode="fit", backend="python")` 切换模式和后端。

## 可独立运行的 CPU 接口示例

从仓库根目录执行以下代码。使用随机 ViT-Small、32 像素合成输入，不加载 backbone 或训练 checkpoint；PoseDynamics 的构建仍需 `PROJECT_PATH_MANAGER.mano_model_dir` 中的双侧 MANO。此例验证接口与张量形状，输出不代表训练后的质量。

```python
import torch

from PerViewMethods.AmbiHypoHandSwarm.factory import (
    create_heatmap_trans,
    create_pose_dynamics,
)

torch.set_num_threads(2)
torch.manual_seed(3407)
crop_rgb = torch.rand(2, 3, 32, 32)
use_native_left_shapedirs = torch.tensor([False, True])

pose = create_pose_dynamics(
    backbone_type="vit_small", pretrained_backbone_source=None, flow_steps=3, memory_capacity=2
).eval()
with torch.inference_mode():
    frame = pose.predict_frame(crop_rgb, use_native_left_shapedirs)
    sampled = pose.predict_frame(crop_rgb, use_native_left_shapedirs, num_pose_samples=4)
    frames, edges, state = pose.forward_chunk(
        crop_rgb[:, None].expand(-1, 3, -1, -1, -1),
        use_native_left_shapedirs,
        torch.ones(2, 3, dtype=torch.bool),
        torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.bool),
    )
assert frame["mano_pose"].shape == (2, 16, 3, 3)
assert frame["joint_heatmaps"].shape == (2, 21, 4, 4)
assert sampled["pose_samples"].shape == (2, 4, 16, 3, 3)
assert edges["global_delta"].shape == (2, 3, 16, 3, 3)
assert edges["pair_valid"].tolist() == [[False, True, True], [False, False, False]]

translation = create_heatmap_trans(
    backbone_type="vit_small", pretrained_backbone_source=None, heatmap_decode_backend="python"
).eval()
proj_K = torch.tensor([[[200.0, 0, 16], [0, 200, 16], [0, 0, 1]]]).expand(2, -1, -1)
with torch.inference_mode():
    translation_frame = translation.predict_frame(crop_rgb, proj_K, num_wrist_samples=3)
assert translation_frame["pred_hm"].shape == (2, 21, 8, 8)
assert translation_frame["pred_trans"].shape == (2, 3, 3)
print(frame["mano_joints_m"].shape, edges["pair_valid"])
```

第二条轨迹在第 2 步没有观测，所以到该步和到下一步的入边都无效，`pair_valid` 的第二行全为 False。
