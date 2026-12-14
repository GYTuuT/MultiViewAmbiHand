# common 共享库

在不同数据集和方法之间复用手部几何、网络组件、训练流程和评估工具时，从这里选择入口。库接收调用方提供的姿态、相机、时间或数据批次。要确定某个字段来自哪一帧、哪个视角，查阅[数据访问](../data/docs/access-layering.md)、导出方法的观测契约或[多视角实验](../MultiViewOpt/README.md)。

## 把相机系的手部关节投到图像上

从仓库根目录使用项目 Python 环境运行。示例只用 CPU 和三个合成点，无需数据集、模型或图形窗口。即使使用 NumPy 接口，导入 `common.utils` 也会加载项目的 Torch 和可视化依赖。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" - <<'PY'
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from common.utils.geometry import PinholeCameraNumpy

intrinsics = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
points_camera_m = np.array([[0., 0., 1.], [1., 0., 1.], [0., 0., -1.]])
pixels, valid = PinholeCameraNumpy.project(points_camera_m, intrinsics)
inside = ((pixels >= 0) & (pixels < [640, 480])).all(axis=-1)
print(valid.tolist())
print(pixels[valid & inside].tolist())
PY
```

应得到 `[True, True, False]` 和 `[[320.0, 240.0]]`。第二个点在相机前方，横坐标却是 820 像素，超出了 640 像素宽的画幅。第三个点在相机后方，即使返回值落在画面中心，也要丢弃。接入裁剪图时，先把像素变换到目标画幅，再判断边界。双球相机的有效域另见[投影与三角化](docs/utils/geometry.md)。

## 按任务查找

| 当前任务 | 从这里开始 |
| --- | --- |
| 从手型和姿态得到网格或关节 | [MANO、手侧和指尖](docs/mano.md) · [ARMANO 前臂与 UV](docs/armano.md) · [NIMBLE 三组织与表面拟合](docs/nimble.md) |
| 对齐不同视角的点、旋转和时间序列 | [几何](docs/utils/geometry.md) · [滤波与缺帧](docs/utils/filtering.md) · [协方差、KL 和密度](docs/utils/statistics.md) |
| 读取或生成样本文件 | [HDF5 写入与多进程读取](docs/utils/h5-store.md) · [图像、数组、检查点和 GIF](docs/utils/io-misc.md) |
| 准备网络输入和监督 | [裁剪、增广、热图与时序回放](docs/training/dataprocessing.md) |
| 从图像特征产生多组候选 | [骨干和权重](docs/modules/backbones.md) · [可复用层](docs/modules/layers.md) · [扩散、Flow Matching 和 Glow](docs/modules/generators.md) |
| 组织训练、比较日志、恢复运行 | [分层 AdamW](docs/training/optimizer.md) · [更新与指标](docs/training/ddp-runner.md) · [接入训练运行器](training/ddp_runner/README.md) |
| 量化误差和时序抖动 | [旋转、关节与轨迹指标](docs/utils/metrics.md) |
| 检查网格投影、遮挡和序列 | [选择渲染器](docs/utils/renderers.md) · [导出网页或交互查看场景](docs/utils/visualization-plot.md) |

## 验证安装

沿用上面的 `PYTHON`，运行 `OMP_NUM_THREADS=2 "$PYTHON" -m pytest -q tests/common/utils/geometry/test_camera_models.py -m 'not cuda'`。这些用例用合成点检查投影与射线恢复。模型资产、编译器或 GPU 要求按任务查[运动学](../tests/docs/common/kinematics.md)、[训练与生成器](../tests/docs/common/README.md)和[公共工具测试](../tests/docs/common/utils.md)。
