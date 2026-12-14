# 从相机像素恢复三维点

从 [common.utils.geometry](../../utils/geometry/__init__.py) 导入相机、三角化和对齐工具。先核对同一时刻、同一只手、同一个关节在每个视角的像素，再按同一视角顺序准备内外参。若像素来自裁剪图，要么还原到原图，要么使用[更新后的内参](../training/dataprocessing.md)。

## 用两台相机复核外参方向

在仓库根目录用项目环境运行。两台相机平行，第一台位于世界原点，第二台在其右侧 0.2 米。输入要求世界到相机的变换，因此第二台的 x 平移是 −0.2 米。焦距 500 像素，视差 50 像素，预期深度为 `500×0.2/50=2` 米。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.utils.geometry import triangulate_points_dlt

intrinsics = torch.tensor([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]]).repeat(2, 1, 1)
world_to_camera = torch.eye(4).repeat(2, 1, 1)
world_to_camera[1, 0, 3] = -0.2
pixels = torch.tensor([[[320., 240.]], [[270., 240.]]])
points_world_m, valid = triangulate_points_dlt(pixels, world_to_camera, intrinsics)
print(valid.tolist())
torch.testing.assert_close(points_world_m, torch.tensor([[0., 0., 2.]]), atol=1e-5, rtol=1e-5)
_, reduced = triangulate_points_dlt(pixels, world_to_camera, intrinsics, torch.tensor([[1.], [0.]]))
print(reduced.tolist())
```

应得到 `[True]` 和 `[False]`。第二次把一个视角的权重置零，剩下的射线只能限定方向。若外参平移仍为 0.2 但实际单位是毫米，输出也是毫米。把外参按错误顺序传入即使能求解也不保证对应正确。

## 怎样使用投影掩码

[相机模型](../../utils/geometry/camera_models.py)的 `project(points_camera, parameters)` 返回像素和模型有效掩码，`unproject(pixels, parameters)` 返回单位射线和有效掩码。点轴为 `(...,N,3)` 或 `(...,N,2)`，标定按前置批次轴广播。使用相同的 FP32 或 FP64，Torch 输入放在同一设备。NumPy 入口在类名末尾加 `Numpy`。

| 模型 | 参数 | 如何判读 |
| --- | --- | --- |
| `PinholeCamera` | 完整 `(...,3,3)` 内参 K，末行为 `[0,0,1]` | 相机 Z 正才有效。无效点会用替代深度计算，坐标本身不能判定有效性 |
| `DoubleSphereCamera` | `(...,6)`，按 fx、fy、cx、cy、xi、alpha 排列 | 按双球模型有效域判断，可能包含负 Z。无效位置输出零，零像素本身也可能有效 |

模型掩码不检查画幅、遮挡和关节置信度。[首页](../../README.md)演示了超出图像的点。[候选评分](../../../MultiViewTrajSelect/ops/projection_score.py)还会将像素变换到热图并检查范围。

若单位射线为 $d$，已知沿射线的距离 $s$ 时点为 $sd$，已知相机 Z 时为 $(Z/d_z)d$（要求 $d_z\ne0$）。例如射线 `(0.6,0,0.8)` 在 Z=2 米处距相机 2.5 米。[inverse_perspective_projection](../../utils/geometry/camera_projection.py) 使用 `(B,N,1)` 的 Z 和 fx、fy、cx、cy，适用于无斜切的针孔模型。同文件 `perspective_projection` 对 `(B,N,3)` 输入以 `Z+epsilon` 作除数，默认 epsilon 为 1e−5，只返回像素。

## 哪些视角进入三角化

[DLT](../../utils/geometry/triangulation.py) 接收校正后的针孔像素 `(V,N,2)`、世界到相机外参 `(V,4,4)`、内参 `(V,3,3)` 和可选权重 `(V,N)`。普通 DLT 还支持在最前添加 B，标定和权重可跨批共享。原生双球像素需先使用相应射线模型，不能把六个参数当作 K。

像素先转到归一化相机坐标，每个点的多视角约束组成齐次方程，用加权 SVD 求解。非正或非有限置信度排除该观测。少于两个有效视角或系统退化时结果为 NaN 且 valid 为 False。基线很短时，即使有效，像素误差也会放大为深度误差。

`triangulate_points_ransac_dlt` 处理单个视角集合。`reprojection_error_threshold` 以像素计，可逐视角设置。默认最多 128 对，组合较少时穷举，否则无放回抽取。先比较内点数，再比较内点置信度和，最后选阈值归一化平均误差较小者。内点参与加权重拟合。默认至少 3 个内点视角，两台相机时需显式改成 2，也就缺少第三视角来检验假设。第三个返回值为 `(V,N)` 内点掩码。

## 外参估计与点集对齐

- 已知两台相机的世界到相机变换 A、B 时，`compute_relative_camera_transform(A,B)` 返回 `B @ inv(A)`，把 A 系坐标送到 B 系。
- 已知两组内参和像素对应点时，从 [essential_estimator](../../utils/geometry/essential_estimator.py) 导入 `EssentialMatrixEstimator`。`solve` 分解本质矩阵，按正深度选择相对位姿，报告 Sampson 残差和内点质量。平移只有方向，恢复物理尺寸还需要尺度信息。
- 已知 3D 与像素对应点时，[标定工具](../../utils/geometry/camera_calibration.py)可估计透视参数，弱透视拟合返回 `[scale,tx,ty]`。
- [apply_procrustes_alignment](../../utils/geometry/spatial_alignments.py) 按对应行对齐 `(B,N,P)` 点集，返回 `(aligned,(R,s,t))`。此处返回的 R 已是行向量右乘矩阵，复算用 `s[:,None,:] * (src @ R) + t[:,None,:]`。`exclude_R=True` 输出只应用尺度与平移，R 为 None，尺度仍来自同一套 SVD 计算。消去这些差异后能评价的量见[指标](metrics.md)。

## 旋转表示与四元数运算

[rotation_conversions](../../utils/geometry/rotation_conversions.py) 采用 `p_out = R @ p`，按行存点则用 `P_out = P @ R.transpose(-1,-2)`。四元数实部在前 `wxyz`，轴角模长是完整转角，`matrix_to_rotation_6d` 和 `rotation_6d_to_matrix` 按矩阵前两行编码和解码。`RotationCvt.orthogonalize_r6d_tensor` 按前两列解释并返回两个三维向量。将修复后的两列直接当作两行解码会得到转置矩阵。转换函数从所属模块导入，`RotationCvt` 也由包导出。随机旋转和四元数见 [rotation_sampling](../../utils/geometry/rotation_sampling.py)。

[QuaternionOperations](../../utils/geometry/quaternion_ops.py) 先实例化，再调用 `hamilton_product`、`geodesic_distance` 或均值方法。`quaternion_logarithm` 的向量部分和 `quaternion_exponential` 的输入向量用半角。绕 Z 转 90° 对应轴角 z 分量 π/2，单位四元数对数的向量 z 分量为 π/4。[旋转滤波器](filtering.md)的左误差采用全角。独立的乘法、求逆、旋转点等函数有各自的输入要求。

## 原生推理入口

- [rotation_conversions_native.py](../../utils/geometry/rotation_conversions_native.py) 提供独立的推理入口，例如 `from common.utils.geometry.rotation_conversions_native import RotationCvt`。10 个转换函数和 `RotationCvt` 的转换、正交化方法均接受浮点 NumPy 数组或 Tensor。NumPy 和 CPU Tensor 使用 C++，CUDA Tensor 使用当前设备流。结果保留输入容器、设备和精度。Tensor 支持 FP16、BF16、FP32、FP64，NumPy 支持 FP16、FP32、FP64。低精度输入的逐步运算结果按输入 dtype 舍入，三角函数和归约在内部使用 FP32。普通 6D 转换取矩阵前两行，FP16 全零输入会因归一化下限 `1e-12` 舍入为零而产生 NaN。需要修复退化基时可显式调用 `RotationCvt.orthogonalize_r6d_tensor`，矩阵修复方法则从前两列重建右手基。
- `_rotation_native/` 存放旋转转换的源文件和环境绑定的 `rotation_conversions_native_{cpu,cuda}.so`。首次推理优先加载已有库，缺库或无法加载时按后端重建。CUDA 首次使用先加载 CPU 库中的算子签名。按[首页](../../README.md)设置 `PYTHON` 后可从仓库根目录运行 `"$PYTHON" -m common.utils.geometry._rotation_native.build` 预编译，`--cpu-only`、`--cuda-only` 分别选择设备，`--output-dir` 指定生成目录。构建需要 Ninja 和支持 C++20 的编译器，CUDA 构建另需兼容的 CUDA 工具链。更新原生源码后重新运行预编译命令，并在新进程中使用。

- [quaternion_ops_native.py](../../utils/geometry/quaternion_ops_native.py) 提供显式启用的 C++/CUDA 入口。用 `from common.utils.geometry.quaternion_ops_native import QuaternionOperations` 创建实例，也可直接导入五个独立函数。Tensor 在原 CPU 或 CUDA 设备计算，NumPy 数组在 CPU 计算并返回 NumPy。所有浮点输入均为 FP64 时使用 FP64，其余组合使用 FP32，均值的权重也参与此规则。逐元素调用的张量输入须在同一设备，均值的权重依照原接口转换到四元数所在设备。反向或前向自动微分、`vmap` 和 `torch.compile` 使用 PyTorch 表达式。序列前缀积、权重归约和 Markley 特征分解沿用 ATen。左 Jacobian 在 `‖φ‖ < 0.05` 弧度使用 Taylor 展开以抑制低角度的浮点消减误差。

两种原生入口各有独立库。详见[四元数构建](../../utils/geometry/_quaternion_native/README.md)及[几何测试](../../../tests/docs/common/utils.md)。
