# 按时间和缺测方式选择滤波器

从 [common.utils.filtering](../../utils/filtering/__init__.py) 导入。每段保持同一手、同一参考系和固定的 J 条轨道。位置为 `(T,J,3)`，旋转为 `(T,J,4)` 的 wxyz。时间用严格递增的采集秒。先决定输出时能否看到未来观测，再决定缺测时需要预测还是保留空行。

| 观察条件 | 在线 | 离线 |
| --- | --- | --- |
| 希望在短暂缺测时继续估计 | 位置 KF、旋转 UKF，按预测年龄限制可用性 | 位置 RTS、旋转 URTS，短缺口插值后再平滑 |
| 用固定秒数平滑，不需要后验方差 | 单边高斯，缺失当帧不可用 | 双边高斯，可补短内部缺口，首尾不外推 |
| 连续观测，运动快时希望减少滞后 | One Euro，调用方在缺测处切段 | 可按时间顺序重放，仍为因果结果 |

## 同一个空行为什么会得到不同结果

在仓库根目录用项目环境运行，显式选 Torch，无需编译。第 2 行缺失，左右真实观测只相隔 2/30 秒。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.utils.filtering import PositionKalmanFilterRTS, RotationUKFStream

seconds = torch.arange(5, dtype=torch.float64) / 30
position = torch.zeros(5, 1, 3, dtype=torch.float64)
observed = torch.tensor([True, True, False, True, True])
position[~observed] = torch.nan
result = PositionKalmanFilterRTS(backend="torch").filter_offline_trajectory(
    position, seconds, observed,
    initial_velocity_variance=0.25, initial_acceleration_variance=4.0,
    measurement_noise=torch.full((5, 1), 2.5e-5, dtype=torch.float64),
)
print(result.source.tolist())
stream = RotationUKFStream(
    backend="torch",
    initial_angular_velocity_variance=1.0,
    initial_angular_acceleration_variance=9.0,
)
first = stream.advance(torch.tensor([[1., 0., 0., 0.]]), 0.0)
predicted = stream.advance(None, 1 / 30)
print(predicted.source.item())
```

位置离线输出 `[1,1,2,1,1]`，中间行由两端插值。在线旋转只见过首帧，下一步返回 3，表示惯性预测。`source` 描述该行的观测来源，平滑后即使来源为 1，结果也可能有别于原始值。

| source | 含义 | 随结果检查 |
| --- | --- | --- |
| 0 | 不可用 | 不参与下游计算。逐帧接口还可能返回 None |
| 1 | 真实观测 | Kalman 的 `measurement_variance` 是实际使用的测量方差 |
| 2 | 时间插值 | `interpolation_endpoints` 记录两端输入行号，其他来源为 −1 |
| 3 | 惯性预测 | 无测量，测量方差为 NaN |

## 在完整时间轴上运行 Kalman

| 模式 | 位置 | 旋转 |
| --- | --- | --- |
| 在线 `filter_online_trajectory` | `PositionKalmanFilterKF` | `RotationKalmanFilterUKF` |
| 离线 `filter_offline_trajectory` | `PositionKalmanFilterRTS` | `RotationKalmanFilterURTS` |
| 逐帧 `advance` | `PositionKalmanStream` | `RotationUKFStream` |

序列接口使用 `seconds (T,)` 和 `observed (T,)`，同一时刻的观测掩码由 J 条轨道共享，缺测行可填 NaN。首次真实观测确定位置或姿态，速度与加速度均值为零。调用方提供正的初始导数方差。不要在同一流上交替使用管理时间的 `advance` 和底层 `initialize/step/predict`。

### 量测方差和过程噪声

`measurement_noise (T,J)` 存每次观测的方差。若位置以米为单位，5 mm 的标准差要传 `0.005²=2.5e-5` 平方米。可选 `process_noise=(q_v,q_a)` 各为 `(T-1,J)`，给相邻时刻之间的速度与加速度噪声密度。时间不均匀时应提供真实间隔，过程协方差由密度按间隔积分。`PositionEstimate.variance` 和 `RotationEstimate.covariance` 描述估计的不确定性，与输入测量方差的作用不同。

[位置 KF](../../utils/filtering/position3d_kalman.py) 的状态 `(J,3,3)` 按位置、速度、加速度和 xyz 排列。三个坐标轴共用每条轨道的 3×3 协方差。[旋转 UKF](../../utils/filtering/rotation3d_kalman.py) 用四元数、角速度、角加速度共 10 个分量，旋转误差只有三个自由度，因此协方差为 9×9。左误差按 `R_true = Exp(delta) @ R_est` 定义，delta 为全角弧度，角速度和角加速度在输出参考系中。

旋转传播使用 19 个 sigma 点（α=1、β=2、κ=0）和四阶 Magnus 模型。测量更新时对已含过程噪声的先验重新采样。URTS 用前向保留的跨时间协方差向后平滑。主值 Log 无法从两个离散姿态还原超过 π 的真实转动圈数。

### 0.3 秒的限制从哪里起算

在线的 `max_prediction_age_s` 从最近一次真实观测开始计时。缺测时状态和协方差继续前进，超时后输出不可用，下一次真实观测重新初始化。

离线的 `max_interpolation_span_s` 按两端真实观测的间距判断。若两端相隔 0.4 秒，中点距离各端只有 0.2 秒，按默认 0.3 秒上限整个内部缺口仍不可用，状态在此断开。末尾没有右端时可按预测年龄外推。首个真实观测之前没有估计。

短内部缺口按时间做位置线性插值或旋转 SLERP。插值参与测量更新，随后 RTS 或 URTS 还可修正首帧。设 u 为缺口中已经过的时间比例，默认伪观测方差为 `max(R_left,R_right)+4u(1-u)*B_gap`。`B_gap` 由整段间隔及匀加速模型噪声密度积分得到，旋转采用同量纲近似。中点附加方差最大。也可用 `interpolation_noise (T,J)` 指定。插值点与端点相关，这个方差用于调节权重，不能解释为独立标定的观测精度。

### 三次观测初始化的接口

使用 `PositionKalmanStream.step` 或 `RotationKalmanStream` 等既有轨迹入口时，先区分其三观测初始化与上例的首观测初始化。完整观测序列接口返回 Tensor。旋转误差态 `RotationKalmanFilterEKF` 和 `RotationKalmanFilterRTS` 与 UKF、URTS 是不同入口。

`PositionKalmanStream.predict(seconds)` 在三次真实观测初始化后只传播状态和协方差，不添加测量信息。`filter_masked_timestamps(measurements, seconds, observed, measurement_noise, smooth=...)` 接收 `(T,J,3)` 位置与共享 `(T,)` 观测掩码，返回 `PositionFilterResult(position, variance, valid)`。缺失占位值不参与运算。`smooth=True` 在完整初始化后时间轴上做 RTS，允许未来观测修正内部缺口。初始化前的缺失保持不可用，已观测行直通。此接口使用调用内恒定过程密度。身份分段、外推时限与质量到方差映射由调用方决定。

## 高斯滤波

[位置高斯](../../utils/filtering/position3d_gaussian.py) 提供 `PositionGaussianFilter` / `PositionGaussianStream`，[旋转高斯](../../utils/filtering/rotation3d_gaussian.py) 提供 `RotationGaussianFilter` / `RotationGaussianStream`。序列布局分别为 `(T,J,3)` 和 `(T,J,4)` wxyz。运行张量保留输入 dtype/device，时间戳使用 float64 采集秒。`sigma_s` 是秒单位的标准差，离线核支持 `[-3σ,+3σ]`，在线核只取 `[-3σ,0]`，两者在实际支持范围内重新归一化。在线核使用相同σ，会产生平滑滞后。

完整轨迹使用 `filter_offline_timestamps(values, seconds)` 或 `filter_online_timestamps(values, seconds)` 返回 Tensor。等间隔轨迹用固定采样窗口，非等间隔轨迹按真实时间差加权。旋转累计 `qqᵀ` 后求 4×4 矩阵最大特征向量，保持 Markley 均值及 q/−q 不变性。原生推理内核直接计算各输出窗口，可微路径使用张量线性代数。特征值重合时不保证特征分解梯度。

带缺观测时调用 `filter_offline_trajectory(values, seconds, observed, max_interpolation_span_s=0.3)`。位置线性插值、旋转 SLERP，只补两端真实观测跨度不超过上限的内部缺口。长缺口断段，首尾不外推。插值只补显式时间轴上的缺观测行，不在输入时间轴外生成新行。返回 `PositionEstimate` 或 `RotationEstimate`，source=0/1/2 表示不可用/真实/插值，端点为输入行号。高斯没有概率噪声模型，variance/covariance 和 measurement_variance 均为 NaN。不能作为 Kalman 后验置信度使用。`smoothed=True` 表示离线平滑。

`filter_online_trajectory` 与 `Stream.advance(value_or_none, seconds)` 都只使用截至当前帧的信息。缺失当帧不可用。右端观测到达后，短缺口的插值样本只影响该帧及后续真实输出，不回改已输出帧。流式接口保存核时间范围、插值上限及额外左锚点所需的有限历史。更换手、位置轨道集合或参考系前调用 `reset()`。分段与 MANO 局部/累计旋转转换由调用方拥有，公共工具不依赖 MANO 或 benchmark。

## One Euro 滤波

`PositionOneEuroFilter` 和 `RotationOneEuroFilter` 分别接收 `(T,J,3)` 坐标和 `(T,J,4)` `wxyz` 四元数。`filter_online_timestamps(measurements, seconds)` 对一段完整轨迹做因果滤波，`seconds` 是有限且严格递增的 `(T,)` 采集秒。`PositionOneEuroStream` 和 `RotationOneEuroStream` 通过 `step(measurement, seconds)` 接收一帧 `(J,3)` 或 `(J,4)`，与序列入口逐帧等价。首帧以观测初始化，导数初值为零。旋转首帧归一化，输出保留输入的 dtype 和 device。观测应为有限浮点值，四元数应可归一化。调用方负责缺测分段，轨道身份、顺序或参考系变化时调用 `reset()`。

位置残差为当前观测减去上一滤波位置。旋转残差为 `Log(R_measured @ R_previous.T)`，使用输出参考系中的全角弧度。更新沿 SO(3) 最短弧，四元数符号变化保持姿态等价。相对上一滤波姿态的真实转动超过半周时，主值残差可能选择另一方向。两组滤波器都以残差除以实际采样间隔，再低通速度向量，按每条轨道的速度模长设置 `cutoff = min_cutoff_hz + beta * speed`。[Casiez 参考实现](https://github.com/casiez/OneEuroFilter/blob/main/cpp/OneEuroFilter.cpp)

`min_cutoff_hz` 和 `derivative_cutoff_hz` 均默认 `1.0 Hz`，分别控制低速时的平滑强度和速度估计的响应。`beta` 默认 `0.0`，此时使用固定截止频率。设 `beta > 0` 后，运动越快，截止频率越高。位置 `beta` 的单位为 `Hz/(坐标单位/s)`，例如从米切换到毫米时将其除以 1000。旋转 `beta` 的单位为 `Hz/(rad/s)`，应单独调参。逐帧推理状态只随轨道数 `J` 增长。

## 后端与复核

滤波器与 Stream 构造器接受关键字参数 `backend`，默认 `"native"`，也可显式选择 `"torch"`。例如 `RotationGaussianFilter(sigma_s=0.03, backend="torch")` 使用 PyTorch 参考实现。两种后端沿用相同的设备、返回值和流式重置约定。浮点输出用数值容差比较，Markley 最大特征值重合时允许取主特征空间内的不同向量。

首次使用时，`common/utils/filtering/native/` 优先直接加载同目录的 `temporal_filtering_cpu.so` 或 `temporal_filtering_cuda.so`。CUDA 先加载注册算子的 CPU 库，再加载 CUDA 实现。已安装的库可以在没有 Ninja 和编译器的环境中加载。缺少对应库或动态加载失败时，会自动构建并安装该库，构建错误会直接报出。CUDA 计算使用输入设备的当前 stream。

按[首页](../../README.md)设置 `PYTHON` 后从仓库根目录运行 `"$PYTHON" -m common.utils.filtering.native.build` 提前安装两份库，或用 `--cpu-only`／`--cuda-only` 选择其中一份。`--output-dir` 可将产物写到打包目录，部署时将 `.so` 放在 `filtering/native/` 下。构建需要 Ninja 和 C++20 编译器，构建 CUDA 库还需要与项目 PyTorch 匹配的 CUDA 工具链。`TORCH_EXTENSIONS_DIR` 控制编译中间产物的位置。修改原生源码或切换 PyTorch、CUDA、编译器、GPU 架构后，请重新执行构建命令。

[原生目录](../../utils/filtering/native/)中 fixed 放单轨道数学，tensor 负责 ATen 和时间轴规划，fused 负责融合内核绑定。FP32、FP64 推理和需要梯度的调用可能经过不同实现。对照时先检查来源码和时间轴，再比较位置与旋转，详见[定向验证](../../../tests/docs/common/utils.md)。
