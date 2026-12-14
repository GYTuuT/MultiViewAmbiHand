# DualHandPostProc：单人双手 bbox 离线后处理

`PerViewMethods.HandDetection.DualHandPostProc` 在“同一张图片中每个手性至多一个目标”的前提下，将逐图 WiLoR 检测整理为固定左、右槽位的离线 bbox。输入和输出都使用源图像素；手性校正、RTS 平滑和短缺口补齐可以使用未来观测。

## 公开入口

```python
from PerViewMethods.HandDetection.DualHandPostProc import (
    DualHandBoxResult,
    postprocess_dual_hand_detections,
)
```

`postprocess_dual_hand_detections` 接收逐图 `WiLoRDetections | None`、`(N, 3)` 原生地址、源秒、源图尺寸以及可选相机标定。空检测表示有图但未检出，`None` 表示缺图。缺图行没有有效框，在同一平滑段的两个实测端点之间仍保留在 RTS 时间轴中。`DualHandBoxResult` 按输入行返回左右槽位的框、来源、检测地址、补缺端点、局部段 ID、RTS 协方差和手性票。

## 处理阶段

```text
WiLoRDetections[]
    → 检测展平与逐图重复组代表
    → 原生相机流关联与时间手性票
    → 同步多视角手性共识
    → 左右槽最高分实测接纳
    → RTS 平滑与内部短缺口补齐
    → 双侧补框冲突协调
    → DualHandBoxResult
```

检测展平、重复组候选和原生相机流关联位于 `association.py`；同步视角的标定跨视角共识位于 `multiview.py`；`evidence.py` 组合上述两层，补充时间票和短时翻转校正；左右槽选择、RTS、补缺和冲突回滚位于 `boxes.py`；`pipeline.py` 只按固定顺序组合阶段并分配局部段 ID。

`segment_id` 只表示同一序列、同一相机的局部几何连续段，不是跨时间保持的物理身份。补框被取消后保留拟议端点，便于诊断；原始检测数组不被修改。

## 规则边界

- 浮点精度由检测数组决定：全部不高于 float32 时按 float32 计算，任一检测数组为 float64 时按 float64 计算；该精度用于视图内选择、RTS 与结果浮点数组，整数帧号和图像尺寸不参与。源时间戳、跨视角对应与 20 px 门限保持 float64，RTS 的时间差转换到工作精度。
- 每帧每手性只接纳分数不低于 `min_score` 且与图像相交的最高分代表。
- 手性证据依次来自重复组票、原生时间票和可用的跨视角共识；没有最终票时退回组票分槽。
- 平滑和补缺只在无原生断帧、中心跳变或尺寸跳变的几何段内进行。
- 只对有图且缺少有效实测框的行补框。前后实测端点的时间差须在 `max_gap_s` 内，预测框须与源图相交并通过协方差门限。两端点之间可以包含缺图行。
- 不输出 pose、身份轨迹、裁剪或持久化文件。

## 测试

规则测试只使用 CPU：

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/PerViewMethods/HandDetection/DualHandPostProc/test_postprocessing.py
```
