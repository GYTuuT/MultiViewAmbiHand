# ViserPlot 三维场景检查

用 [ViserPlot](viewer.py) 把网格、点云和相机放在同一场景中。构造时先在内存记录场景，可直接导出。需要持续更新或捕获浏览器画面时再启动服务。二维面板与像素叠加见 [WebPlot](../web_plot/README.md)。

## 离线导出一个可旋转的场景

从仓库根目录在项目环境运行。需要 NumPy、Trimesh 和 viser。封装使用的私有消息接口按 `viser==1.1.0` 验证，其他版本在构造时会警告并继续运行，接口差异可能在后续操作时报错。示例写入新的项目缓存目录，不开端口。

```python
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from common.utils.visualization import ViserPlot

vertices = np.array([[0., 0., 0.], [0.2, 0., 0.], [0., 0.2, 0.]], dtype=np.float32)
faces = np.array([[0, 1, 2]], dtype=np.int64)
points = np.array([[0., 0., 0.], [0.1, 0.1, 0.15]])
cache = PROJECT_PATH_MANAGER.cache_root
cache.mkdir(parents=True, exist_ok=True)
folder = Path(mkdtemp(prefix="viser_plot_", dir=cache))
with ViserPlot(label="三维检查", preset="studio") as plot:
    plot.add_mesh("/scene/surface", vertices, faces, color=(56, 189, 248, 255))
    plot.add_point_cloud("/scene/points", points, (251, 191, 36), point_size=0.008)
    plot.fit_camera()
    print(plot.save_html(folder / "scene.html"))
    print(plot.save_viser(folder / "scene.viser"))
```

应生成 HTML 和原生记录两份文件，场景含一个三角形和两个点。HTML 保留视角交互，离线页面无法执行 Python 回调或接收后续修改。两种保存方法均创建缺失的父目录，省略后缀时自动补齐，再次写同一路径会覆盖文件。退出 `with` 后释放记录器和活动服务。

## 把设备、关节和物体放到正确位置

`scale_to_meter=1.0` 表示输入为米，毫米输入设为 0.001。顶点、位置、点大小、图像平面尺寸、视锥、坐标轴、雾距离、场景字号、相机边界和背景深度一起换算。`scale` 是无量纲正缩放，线宽按屏幕空间处理。`up_direction` 默认 `"+z"`，显示 Y 向下的相机系时可选 `"-y"`。

名字按绝对路径规范化，`scene/hand` 与 `/scene/hand` 是同一名字，每个节点名唯一。`/__viser_plot__` 预留给查看器。`/rig/camera` 的姿态相对 `/rig`。使用 `position` 和实部在前的 `wxyz`，或给 `transform` 传局部到父级的齐次刚体矩阵。二者不能混用。列向量满足 `p_parent = R @ p_local + t`，R 正交、行列式为 +1。两种姿态都可配合缩放。

`add_camera_frustum(name, intrinsics, image_size=(H,W), transform=camera_to_world)` 适用于父级为世界的相机。若传了 `image` 可推导图像大小，同时传入的尺寸必须匹配。视锥只使用 fy 和宽高比，无法表达独立 fx 和主点偏移。对照[相机方向](../../../docs/utils/visualization-plot.md)检查外参。

## 选择可以更新的节点

| 场景内容 | 创建和更新方式 |
| --- | --- |
| 静态带材质表面 | `add_mesh` 接收 `(V,3)` 顶点、`(F,3)` 整数面和 0–255 的 RGBA，生成不透明材质。改变几何或材质时移除重建 |
| 含纹理的资源 | `add_pbr_asset` 接收自包含的二进制 glTF 2.0 `.glb` 文件、GLB 字节或 Trimesh。外部图片和缓冲 URI 不可用，传入的 Trimesh 会被复制 |
| 连续形变 | `add_dynamic_mesh` 建立拓扑，`update_mesh_vertices(name, vertices)` 保持顶点数、面和样式。要改拓扑需重建 |
| 点和独立线段 | `add_point_cloud` 接收 `(N,3)` 点，`add_line_segments` 接收成对端点。点大小随单位换算，线宽不随单位变 |
| 骨架 | `add_skeleton` 用 `(J,3)` 关节和 `(E,2)` 整数边。在指定路径下创建 `bones`、`joints` 两个子节点，分别控制或删除 |
| 图像平面 | `add_image_plane` 放在局部 XY，按宽度和图像比例定高。RGB 或 RGBA 用整数 0–255 或浮点 0–1，`update_image` 保持原形状 |
| 视口背景 | `set_background_image` 接收 RGB 和可选 `(H,W)` 有限非负深度。清除时传 None，不再给深度。渲染器的 −1 背景深度不能直接传入 |
| 坐标和注释 | `add_frame`、`add_label`。标签大小用 `font_screen_scale` 或 `font_scene_height` 设置 |

以命名节点调用 `set_node_pose`、`set_node_visible`、`on_node_click` 和 `remove_node`。移动整个物体只需改变姿态。每帧形变且面连接不变时，在上例的 `with` 内、导出前可加入以下片段。

```python
plot.add_dynamic_mesh("/scene/hand", vertices, faces, color=(90, 200, 255))
plot.update_mesh_vertices("/scene/hand", vertices + np.array([0., 0., 0.01]))
```

## 画面过暗或目标被裁掉

`analysis` 用默认灯光检查几何，默认 `studio` 用隐藏的环境光和阴影，`pbr` 显示仓库环境。`set_render_preset` 重置灯光、网格、环境与雾。先切预设，再调用 `set_environment` 选择内置环境或传 None 关闭。可用 apartment、city、dawn、forest、lobby、night、park、studio、sunset 和 warehouse。`set_fog` 的远端要大于近端，`clear_fog` 清除雾。

`fit_camera` 取可见网格、点云、线段、图像平面的包围盒，不计标签、坐标架和视锥。自动范围仅应用节点自身姿态。如果父节点也有变换，或只想看一组相机，传入 `(2,3)` 的世界系最小和最大坐标。垂直视场角用弧度。调用会更新初始视角和已连接客户端的视角。

## 需要在线回调或截图时

在 `with` 内构建好场景后调用 `url = plot.start_server()`，在浏览器打开实际返回地址。默认只绑定 `127.0.0.1`，远程使用可通过 SSH 隧道访问。重复启动返回活动地址。`plot.wait()` 等待关闭，Ctrl-C 会清理服务。`wait(timeout=...)` 超时时返回 False。

`plot.capture_render(width=1280, height=720)` 需要已经连接的浏览器，多个客户端时指定 `client_id`，因为每个客户端的视角可能不同。只有文件导出需求时跳过启动和等待。离线状态由 [记录器](_offline.py)维护，输入检查见[数组与变换](_validation.py)。

在仓库根目录运行 `/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/common/utils/visualization/test_viser_plot_offline.py` 可验证无监听导出和版本提示，不能验证浏览器截图。
