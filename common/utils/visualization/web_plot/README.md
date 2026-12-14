# WebPlot 图像叠加和三维对照

在同一张 Plotly 图里检查观测像素和三维几何。需要动态修改命名节点或捕获浏览器渲染时看 [ViserPlot](../viser_plot/README.md)。

## 在一页中检查两个坐标系

从仓库根目录用项目环境运行，需 NumPy、Plotly 和项目可视化依赖。示例将文件写到项目缓存中新建的目录，打印页面路径，不启动浏览器。

```python
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from common.utils.visualization import WebPlot

image = np.zeros((240, 320, 3), dtype=np.uint8)
pixels = np.array([[160., 120.], [200., 120.]])
points_world = np.array([[0., 0., 1.], [0.2, 0., 1.]])
intrinsics = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
plot = WebPlot(rows=1, cols=2, title="投影检查")
plot.add_image(image, pos=(1, 1), panel_title="图像")
plot.add_skeleton(pixels, [(0, 1)], pos=(1, 1), space="image", name="关节")
plot.add_points3d(points_world, pos=(1, 2), panel_title="世界坐标", name="三维点")
plot.add_camera_frustum(np.eye(4), intrinsics, image_size=(240, 320), depth=0.25, pos=(1, 2))
cache = PROJECT_PATH_MANAGER.cache_root
cache.mkdir(parents=True, exist_ok=True)
folder = Path(mkdtemp(prefix="web_plot_", dir=cache))
print(plot.write_html(folder / "inspection.html"))
```

左侧两点从画面中心向右相距 40 像素。右侧两点深度均为 1，与相机 X 轴平行排列。焦距 200 像素乘以 0.2 的横向间距正好得到 40。离线移动页面时带上同目录的 **`plotly.min.js`**，多个页面可共用这份文件。

## 确定面板类型

[WebPlot](plot.py) 的 `pos` 从 `(1,1)` 开始。首次绘图决定面板类型、`panel_title` 和 `colspan`。例如跨度为 2 的第一列占用前两列，第三列才可新建面板。图层冲突时检查第一个调用，即使它只画了几个点。

| 首次内容 | 坐标约定 | 可继续添加 |
| --- | --- | --- |
| `add_image`、`add_heatmap` 或 `space="image"` 的二维图元 | 左上角原点，x 向右、y 向下 | 同高宽的图像与热图、图像坐标的二维点线和骨架 |
| 默认二维点线 | 笛卡尔坐标，y 向上 | `space="xy"` 的二维图元 |
| 三维点线、网格、相机 | 场景使用输入的三维坐标 | 同一参考系和单位的三维图元 |

输入图像支持 `(H,W)` 和带 1、3、4 通道的数组，彩色图按 RGB 或 RGBA 解释。RGB 编码为 JPEG，RGBA 编码为 PNG。逐像素数值比较应回到原始数组。多张热图可分别指定 colorscale。

## 选择点、线和网格

- `add_points2d` 与 `add_points3d` 接收 `(N,2)` 或 `(N,3)`。设置 `max_points` 时，大点集按输入顺序等间距抽取，孤立点可能被略过。
- `add_line2d` 和 `add_line3d` 依次连点。独立线段用 `add_segments2d` 或 `add_segments3d`，形状为 `(N,2,2)` 或 `(N,2,3)`。
- `add_skeleton` 由 `(J,2)` 或 `(J,3)` 决定维度。骨连线用零基关节对，骨和点分别形成图层。按自然关节序提供[手部连接](../../../modules/layers/gcn.py)。
- `add_mesh3d(vertices, faces)` 使用 `(V,3)` 顶点与 `(F,3)` 整数索引。`flat_shading=True` 显示面法线，默认平滑。`lighting` 可设置法线 epsilon，大尺度相机阵列中小网格的法线显示会受场景缩放影响。透明三角面排序不可靠，比较两个表面时可用不透明网格叠点线。
- `add_camera_frustum` 使用 `(4,4)` 世界到相机刚体变换、正焦距的 OpenCV 内参和 `(高,宽)`。`depth` 是绘制视锥的正距离。变换会被求逆后用于世界场景，详见[两种查看器的相机方向](../../../docs/utils/visualization-plot.md)。

## 导出和进一步编辑

至少添加一个图层后再导出。`write_html` 自动创建父目录，路径无扩展名时补 `.html`，同名页面会被覆盖。`show()` 需要可用浏览器。若另行修改图例或布局，用 `figure = plot.to_figure()` 后编辑并保存该 Figure，`plot.write_html` 会重新组装图。
