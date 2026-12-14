# 渲染手部网格并检查遮挡

先将同一帧所有物体变换到同一个 OpenCV 相机系，X 向右、Y 向下、Z 向前，统一长度单位。三个后端都从 [common.utils.visualization](../../utils/visualization/__init__.py) 导入。`render_size=(H,W)` 在构造时确定，每次调用通过 `render_types` 选择输出。

| 后端 | 如何组织同一画面 | 适用场景 |
| --- | --- | --- |
| [Pytorch3DRenderer](../../utils/visualization/renderers/p3d_renderer.py) | 批量 Tensor，每个批次项各自进行深度比较 | 同时渲染多帧，或要复用光栅化结果 |
| [Open3DRenderer](../../utils/visualization/renderers/open3d_renderer.py) | 同一场景的 `Open3DMeshInput` 列表，各对象面索引独立 | 顺序复用离屏渲染器，多对象合成 |
| [MitsubaRenderer](../../utils/visualization/renderers/mitsuba_renderer.py) | 同一场景的 `MitsubaMeshInput` 列表，各对象面索引独立 | 需要路径追踪着色或单独控制 RGB 采样数 |

## 用已知深度验证相机

从仓库根目录在项目环境运行，需 CPU 可用的 PyTorch3D。下面的三角形位于 Z=1 米，跨过画面中心。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.utils.visualization import Pytorch3DRenderer

renderer = Pytorch3DRenderer(render_size=(64, 80))
vertices_m = torch.tensor([[[-0.2, -0.2, 1.], [0.2, -0.2, 1.], [0., 0.2, 1.]]])
faces = torch.tensor([[[0, 1, 2]]])
intrinsics = torch.tensor([[[100., 0., 40.], [0., 100., 32.], [0., 0., 1.]]])
maps = renderer.render_perspective_view(["depth"], vertices_m, faces, intrinsics)
depth = maps["depth"]
print(depth.shape, depth[0, 32, 40, 0].item())
```

应得到 `(1,64,80,1)`，中心深度约为 1。换成实际手部时，先用[针孔投影](geometry.md)核对几个顶点。手与物体分属两个批次项时，各自有独立深度缓冲。要让它们互相遮挡，将顶点拼入同一项，再给物体的面索引加上手的顶点数。例如手有 778 个顶点，物体的 `[0,1,2]` 应变为 `[778,779,780]`。NumPy 后端直接传两个对象，无需改编号。

## 画幅和相机参数

透视相机按 `u = fx * x / z + cx`、`v = fy * y / z + cy` 把相机空间点映射到像素，其中 `fx`、`fy` 为焦距，`cx`、`cy` 为主点。缩放正交相机改用 `u = scale * x + tx`、`v = scale * y + ty`。`scale` 的单位是每个几何单位对应的像素数，`(tx, ty)` 是相机空间原点在图像中的像素位置，而深度仍保留输入的正向 `Z`。

`render_perspective_view` 用目标画幅的内参。`render_orthographic_view` 用 `scale` 和 `translation`，裁剪图中的参数要先换到所渲染的画幅。PyTorch3D 的正交入口会发出尚未验证的警告，使用前应以已知点核对。`normalize_points_to_ndc` 按每批包围盒中心和最长边归一化，改变了几何尺度，不适合保留原相机标定的叠图。

- Torch 路径的顶点、面、内参分别为 `(B,V,3)`、`(B,F,3)`、`(B,3,3)`，正交参数分别为 `(B,1)`、`(B,2)`。逐顶点颜色 `textures` 为 `(B,V,3)`，背景参数名为 `backgrounds`。
- NumPy 路径每个对象有 `(V,3)` 顶点和 `(F,3)` 整数面，颜色可统一或逐顶点提供，取值在 [0,1]。每次传一组相机参数和可选的单张 `background`。同场景所有对象参与可见性判断。

## 从结果取前景和法线

| 键 | 单场景形状 | 数值含义 |
| --- | --- | --- |
| `rgb` | `(H,W,3)` | 光照后的颜色。背景使用 [0,1] 浮点 RGB |
| `normal` | `(H,W,3)` | 可见法线从 [−1,1] 映射到 [0,1]。先取前景再用 `2*normal-1` 解码 |
| `depth` | `(H,W,1)` | 正向深度或最前层深度缓冲，背景图不改变该值 |
| `mask` | `(H,W)` | Open3D 和 Mitsuba 的布尔命中图，背景深度为 −1 |

Torch 的前三项多一个批次轴。正 Z 场景可用 `depth[...,0] > 0`，已有 fragments 时用 `pix_to_face` 的 −1 识别背景。背景替换同时影响 rgb 和 normal。即使只请求 rgb，NumPy 后端也可能为合成背景额外计算深度。

## 同一几何在不同后端显示不一致

### PyTorch3D 的面编号和颜色

内置相机旋转处理屏幕轴方向。网格与纹理转为 FP32，光栅化时关闭混合精度。`rasterize` 产生面编号、重心坐标和 zbuf，`render_from_fragments` 可复用它们。`restore_face_indices` 减掉批次中前面网格的累计面数，保留背景 −1。平滑着色插值顶点法线，平面着色取面法线。透视与正交缺省纹理分别为 1 和 0.9，比较颜色时显式提供相同纹理、光照和材质。

### Open3D 的深度和离屏环境

构造时加载可选 Open3D，Linux 默认设置 `EGL_PLATFORM=surfaceless`。同进程顺序复用活动渲染器，每次替换场景几何。`enhanced_rendering=True` 会改变光照、材质、阴影和抗锯齿。颜色与法线经过 8 位目标，除以 255 后仍有量化误差。透视以有限的视空间深度判定命中。正交以 `raw_depth < 1` 判定，按 `near + raw_depth * (far - near)` 恢复 Z。

### Mitsuba 的焦距和采样

构造时加载可选 Mitsuba 并选择进程级 `variant`。同一进程保持一种变体。透视以 fx 建传感器，内部将顶点副本的 Y 乘 fy/fx，法线做对应补偿再归一化。前景由射线命中决定，返回交点 Z，离光轴越远它与射线距离差别越明显。`rgb_samples_per_pixel` 只控制路径追踪颜色。深度和法线用独立的 AOV，增加颜色采样不能消除几何边缘的采样差异。
