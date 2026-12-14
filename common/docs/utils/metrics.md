# 选择姿态和时序指标

从 [common.utils.metrics](../../utils/metrics/__init__.py) 导入。先确认预测和真值属于同一物理帧、手侧和参考系，再决定要消去平移、旋转或尺度中的哪些差异。通用函数不会替调用方识别序列断点或单位。

## 同一帧测什么

[点指标](../../utils/metrics/points.py)接收 NumPy 坐标 `(N,J,3)`。`valid (N,)` 大于零的样本参与统计，不能用它表示逐关节可见性。没有有效样本时这些汇总可返回零，报告时另查有效数量。

| 函数 | 配对和阈值 | 如何解释结果 |
| --- | --- | --- |
| `compute_procrustes_aligned_euc` | 按下标配对，每帧拟合平移、旋转和尺度 | 第二项是对齐后的平均距离，沿用输入长度。只有 `return_aligned=True` 才读取第一项的对齐坐标，否则为未初始化占位 |
| `compute_points_pck_auc` | 默认分别减去第 0 点，按对应点误差 `≤` 阈值计数，默认 0 到 50 共 100 个阈值 | 对 PCK 曲线做梯形积分后除以阈值跨度。默认按毫米设计，函数直接比较数值，米制输入要转毫米或把上限改成 0.05 |
| `compute_points_fscore` | 每个样本内双向最近邻，严格小于阈值才命中。默认 `threshold=0.01`，单位与坐标一致 | 以 FP32 计算，返回各样本 F、precision、recall 的平均。点序颠倒仍可能得到高分，无法单独验证关节身份 |

如果整只手平移了 0.1 米，默认 PCK 的 root 对齐会消去差异。要评价绝对位置用 `align_root=False` 并保持单位一致。PA 还会消去整体旋转和尺度误差。

[RotationDistance](../../utils/metrics/rotation.py) 接收 Torch 张量，用 `"aa"`、`"rmt"`、`"quat"` 指定轴角、矩阵或实部在前的四元数。返回最短旋转的弧度距离。四元数内积取绝对值，`q` 和 `-q` 等价。反余弦前的 epsilon 裁剪使相同旋转也可能有小的非零距离。

## 缺失一帧会去掉几个窗口

[时序函数](../../utils/metrics/temporal.py)接收逐序列的 `(T,J,3)` 数组列表。换手、换参考系或采样不连续时切段。保留失败行，用同长度布尔向量标记，删除中间一行会让差分错误地跨过缺口。下面在仓库根目录用项目环境运行。

```python
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from common.utils.metrics import compute_points_jitter

points = np.zeros((6, 2, 3))
points[:, 1, 0] = np.arange(6) ** 3
valid = np.array([True, False, True, True, True, True])
print(compute_points_jitter([points]))
print(compute_points_jitter([points], valid=[valid]))
```

结果为 `(3.0, 3)` 和 `(3.0, 1)`。非 root 点的三阶差分恒为 6，root 为零，两点均值为 3。下标 1 无效后，三个四帧窗口只剩 2–5。Jitter 用 FP64 差分，统计预测自身的 jerk 幅值，不与真值作差。跨序列按窗口内的关节样本汇总，第二项只数窗口。无窗口时返回 `(None,0)`。

`compute_points_acceleration_error([pred], [gt], valid=[valid])` 比较预测与真值的二阶差分，要求三帧全有效，返回平均误差，无有效窗口时返回 0.0。两者默认逐帧减 root，仅去平移。不给 `fps` 时单位分别为长度每帧³、长度每帧²，给定等间隔采样率后分别乘 `fps³` 和 `fps²` 换算到秒。详见[解析轨迹测试](../../../tests/docs/common/utils.md)。
