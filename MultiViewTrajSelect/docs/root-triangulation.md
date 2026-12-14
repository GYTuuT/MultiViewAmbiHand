# 从多视角二维 root 得到米制平移

当各视角给出同一只手的二维 root 和标定时，可在调用选择器之前逐行运行 [triangulate_root_observations](../root_triangulation/root_observations.py)。它估计该时刻的三维测量和重投影质量，不读取邻帧。已有可靠的三维测量时可以直接按[入口契约](data-contracts.md#各入口的根时间和-motion)装配。单视角入口使用源相机的预测平移。

## 准备同一时刻的射线

`T` 表示时间行，`V` 表示固定排列的物理相机。所有输入放在同一设备。先确认同一行对应同一时刻、同一只手，再检查图像裁剪和相机模型。相机平移以米计，输出才能按米解释。

| 输入 | 形状与语义 |
| --- | --- |
| `joint2d`、`confidence` | 热图坐标 `(T,V,21,2)` 与置信度 `(T,V,21)`，按 MANO 自然顺序。三角化取第 0 个关节 |
| `image_to_heatmap` | `(T,V,2,3)`，原图像素到热图坐标。函数逆变换回原图再做几何计算 |
| `camera_parameters` | 针孔内参 `(T,V,3,3)` 或 Double Sphere 参数 `(T,V,6)`，与 `projection_model` 指定的[相机类](../../common/utils/geometry/camera_models.py)一致 |
| `camera_to_reference` | 静态 `(V,4,4)` 或逐行 `(T,V,4,4)`，从相机系到参考系。传给轨迹选择器时使用逐行布局 |
| `input_valid` | `(T,V)`，该时刻可用的二维 root 来源。按 root 本身的观测条件填写，可与整手 `observation_valid` 不同 |

注意变换的执行顺序。函数先对整批仿射和外参求逆，再逐行选取 `input_valid` 为真的相机。即使某相机没有观测，把对应仿射填成全零矩阵仍会导致求逆失败。[工作台](../../MultiViewWebStudio/backend/inference/selection.py)对无效裁剪先给出可逆的占位变换，再用掩码排除观测。

## 两种相机如何确定内点

两条路径都在原图像素中判断重投影残差，阈值为 20 像素，至少需要两个内点。把同一个阈值应用在裁剪后的热图上会改变容许的原图误差。

- **针孔相机**使用[共享 RANSAC-DLT](../../common/utils/geometry/triangulation.py)。由相机对构造三维假设，最多取 128 对。按内点数、内点置信度和、归一化重投影误差依次择优，再用置信度加权重拟合。相机对超过 128 对时会随机抽取，候选重采样的种子不控制这里。
- **Double Sphere** 使用[射线共识](../root_triangulation/double_sphere_rays.py)。把像素逆投影成射线，枚举相机对，按置信度加权最小化三维点到射线的垂直距离平方和。检查模型有效域、正向距离和像素残差，优先选内点多、置信度和高、残差平方和小的共识，再按内点重拟合。两条平行射线无法约束深度，奇异布局会失败。

### 有效性和质量各说明什么

返回的 `roots_reference (T,3)` 是 float64 参考系米制坐标。`root_valid (T,)` 为布尔值，仅为真时才能消费对应位置。`root_quality (T,)` 与 `joint2d` 同浮点类型，失败为 0。三者保留输入设备。

用最终内点的原图重投影距离中位数 $e$（像素）计算质量 $c$。偶数个内点取中间两个距离的均值。正质量随后由 [root 滤波](../steps/root_filtering.py)换成各向同性测量方差 $R$。

$$
c=\frac{1}{1+(e/8)^2},\qquad R=\frac{2.5\times10^{-5}}{c}\ \mathrm{m}^2.
$$

例如，两个内点的误差分别为 6 和 10 像素，得到 $e=8$、$c=0.5$，对应测量标准差约 7.1 毫米。零残差时标准差为 5 毫米。质量衡量各相机观测的投影一致性，不能据此保证三维误差就在这一范围内。质量为零时跳过测量更新，能否补出平移由轨迹滤波决定。

## 把测量交给选择器

接续 [README 的两台针孔相机](../README.md#运行一条三帧轨迹)。焦距为 32 像素、基线为 0.1 米、深度为 1 米，水平视差应为 3.2 像素。这里单独合成两路二维 root，三行均有测量，即使中间行的第二路没有整手假设也能提供 root。

```python
from dataclasses import replace

from MultiViewTrajSelect.root_triangulation.root_observations import (
    project_root_observations,
    triangulate_root_observations,
)

joint2d = torch.zeros(3, 2, 21, 2)
joint2d[:, :, 0] = torch.tensor([[16., 16.], [12.8, 16.]])
roots_reference, root_valid, root_quality = triangulate_root_observations(
    joint2d=joint2d,
    confidence=inputs.joint_heatmap_confidence,
    image_to_heatmap=inputs.image_to_heatmap,
    camera_parameters=inputs.camera_parameters,
    camera_to_reference=inputs.camera_to_reference,
    input_valid=torch.ones(3, 2, dtype=torch.bool),
)
roots_camera = project_root_observations(
    roots_reference, inputs.camera_to_reference, dtype=joint2d.dtype
)
measured = replace(
    inputs,
    root_translation_camera=roots_camera.cpu(),
    root_observation_quality=root_quality.cpu(),
)
print(root_valid.tolist(), roots_camera[0].round(decimals=3))
```

预期三行有效，首行两台相机得到约 `(0,0,1)` 和 `(-0.1,0,1)` 米。`project_root_observations` 执行三维坐标系转换，返回 `(T,V,3)`，不生成像素，也不根据有效位填补缺测。

- **离线**调用 `select_offline_track(measured, hand)`。质量随原测量传入，物理相机 0 的表达用于恢复参考系 root。
- **在线**可每次用 `T=1` 的批次三角化，将 `roots_reference[0].cpu()` 与 `root_quality[0].cpu()` 分别传给 `root_reference` 和 `root_observation_quality`，省去转回相机系的步骤。

若把 `input_valid` 改成示例里的 `inputs.observation_valid`，中间行就只剩一条射线，`root_valid[1]` 为假、质量为零。保留该行和原采集秒，再执行离线选择，`root_estimate.source` 会从 `[2, 2, 2]` 变成 `[2, 4, 2]`。中间行的平移由[插值和平滑](temporal-offline.md#读懂滤波诊断)恢复。
