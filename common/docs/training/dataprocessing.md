# 从原图到训练窗口

[SingleWarp](../../training/dataprocessing/single_warp_augmentation.py) 处理一张 RGB 图和同一画幅下的标注。[热图处理器](../../training/dataprocessing/heatmap_processor.py)接收目标网格的坐标。视频还需要区分两件事，哪些时刻进入窗口，以及这些帧共享哪些图像变换。

## 从一个已知像素检查裁剪

从仓库根目录在项目环境运行。不给关键点时 `CropResizeOp` 缩放整图。例中输入宽 80、高 40，输出宽 40、高 20。

```python
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from common.training import KeypointHeatmapProcessor, SingleWarpAugmentPipeline, SingleWarpAugmentState
from common.training.dataprocessing.single_warp_augmentation import CropResizeOp

state = SingleWarpAugmentState(
    image=np.zeros((40, 80, 3), dtype=np.uint8),
    cam_K=np.array([[60, 0, 40], [0, 60, 20], [0, 0, 1]], dtype=np.float32),
)
pipeline = SingleWarpAugmentPipeline([CropResizeOp(target_size=(40, 20))])
result = pipeline.run(state)
print(result.image.shape, result.cam_K[:2, 2])
```

应输出 `(20,40,3)` 与 `[20,10]`。`target_size` 的顺序是宽、高，数组轴则是高、宽、通道。有 `pts2d (N,2)` 时根据点集扩张正方形框，默认扩张倍数 1.2。传入真值关节或检测框角点会得到不同裁剪。该算子不消耗随机数，变换记录在 `extras["crop_transform"]`。

<a id="工作机制"></a>

## 旋转图像后如何保持投影一致

`SingleWarpSpatialOp` 始终执行裁剪缩放 $C$，再按概率加入几何变换 $G$。一次性按 $GC$ 从源图采样，所以旋转后可见原裁剪框外的真实像素，越出源图才补黑。更新后的内参满足 $GCK=K'R_z$。给出相机系 `pts3d (N,3)` 和 `global_rotation (3,3)` 时它们也随 $R_z$ 旋转。检查投影时用更新后的点和 $K'$，再次旋转会导致重复变换。

`build_single_warp_pipeline()` 默认依次处理空间、颜色和噪声，默认启用概率分别为 0.5（随机几何）、0.5、0.25。[混合训练](../../../data/docs/mixtures.md)另行组装，默认框扩张 1.5，在几何之后插入 JPEG 和光源偏色。排查差异先确定调用的是哪条管线。

### 启用 JPEG 前

在 x86-64 Linux 上，构建启用 JPEG 的管线时会加载源码旁的本地共享库。库缺失、无法加载或缺少必要符号时，自动调用 GCC 和 Make 编译，因此首次构建需要该目录可写。内核需要 AVX2 和 FMA。浮点量化表和色度插值会使重建像素与实际 JPEG 编解码存在差异。需要逐像素复现某个编码器时，应以对应编码器的实际编解码为基准。

`SingleWarpJpegOp` 对空间变换后的 RGB uint8 图像仿真 JPEG 压缩。算子默认触发概率为 30%，数据集训练管线配置为 10%。触发时在 `[85.0, 95.0]` 均匀采样浮点质量并保存以供回放。OpenCV 处理颜色转换和 4:2:0 色度采样，AVX2/FMA 内核对 8×8 块执行 DCT、浮点步长量化与重建。边长不足 16 的倍数时复制边缘补齐，重建后裁回原尺寸。该算子接收已解码的 PNG 或 JPEG 像素，只更新图像。

### 复现颜色和噪声

`sample` 从状态的 `rng` 取参数，`apply` 用参数回放。`clone` 复制元数据映射，未替换的数组和生成器仍共享。保存参数可重放一次增广，单纯复制状态不会复制随机流。

- `SingleWarpIlluminationOp` 默认以 20% 的概率给整张图施加连续光源偏色。方向在红蓝与绿—品红构成的对数增益平面上均匀采样。触发时，强度以 80% 的概率在 `[0.05, 0.30]` 均匀采样，其余在 `[0.30, 0.60]` 均匀采样。增益在线性 sRGB 中按中性灰亮度归一化，裁切后重新编码。每次采样生成一张三通道查找表，时序窗口共享该表。该算子近似 JPEG 中的全局色偏，强窄谱光源下的颜色与细节需要实拍验证。
- `SingleWarpColorOp` 通过 8 位查找表施加 RGB 对比度与 HSV 色相、饱和度和亮度抖动，沿用 OpenCV 的 RGB↔HSV 转换和每个阶段的取整规则。
- `SingleWarpNoiseOp` 从 Gaussian、salt-pepper 和 Poisson 中采样一种噪声。像素实现由参数内保存的本地种子决定，`reseed` 可在保持采样语义的同时更换像素实现。
- Gaussian 用 NumPy 向量化 Box–Muller 生成当前图像的正态噪声。Poisson 用 SciPy 在进程首次采样时构建 256 KiB 只读别名表，再用 NumPy 按输入强度采样除以 64、截断和饱和后的 uint8 值。这两种实现均可按保存的种子重放，使用旧采样器和相同种子会产生不同的噪声像素。

## 从点到热图再到点

沿用首例导入的库。以下输入已经是 32×32 热图上的像素。

```python
points = torch.tensor([[[10., 7.], [33., 7.]]])
maps, sigma = KeypointHeatmapProcessor.construct_target_heatmaps(32, points)
print(sigma, maps[0, 0, 7, 10].item(), maps[0, 1].max().item())
```

结果为 `1.28 1.0 0.0`。坐标按 `(x,y)` 输入，热图按 `[B,J,y,x]` 索引。默认 `sigma=max(1,0.04R)`，高斯使用欧氏距离平方，Laplacian 使用曼哈顿距离。默认容差 0.5，每个坐标需满足 `-0.5 ≤ x < R+0.5`，超出时整张图清零。非有限坐标会报错。返回的监督热图已脱离梯度图。

构造默认用像素，`normalize_coords=True` 才会乘 `R-1`。`extract_keypoints_dark_udp` 用保持峰值的模糊和局部细化，`extract_keypoints_with_confidence` 还提供置信度和协方差。两者默认返回归一化坐标，需要像素时显式设 `normalize_coords=False`。方法侧若按网格间距缩放，先在调用方核对端点。

## 整窗回放与改变时间

[时序数据集](../../../data/_base/temporal.py)通过 `SingleWarpSequenceAugmentor.run` 在首个 current 帧采样，向 history 和 current 回放。直接调用时 `reference_index` 默认 0。共享参数允许各帧按自己的点集裁剪，检查同一物理帧时仍需保留各自的裁剪变换。数据侧的反转、偏移和降采样见[时序分段](../../../data/docs/temporal-chunks.md)。

独立的 [TemporalWindowAugmentor](../../training/dataprocessing/temporal_window_augmentation.py) 以排序时间戳生成 `plan`，分开记录目标与观测索引、时间、方向和 `observation_new`。例如 stall 保持旧观测而目标继续前进，latency 整体延后观测。其余模式为 identity、reverse、low_fps 和 speed_up。`sample_forward_mode` 排除反转，`augment_frames` 应用帧变换。不要用这些模式的默认概率推断数据集实际采样比例。

[定向测试](../../../tests/docs/common/README.md)覆盖裁剪、参数回放、噪声和 JPEG 构建。
