# NIMBLE 资产准备和可选工具

已有运行时文件时直接使用[解码示例](../../../docs/nimble.md)。只做几何解码无需纹理、碰撞和表面对应文件。

## 从原始包生成运行时文件

[准备脚本](prepare_assets.py)反序列化 [NIMBLE](https://github.com/reyuwei/NIMBLE_model) 资产，只使用可信来源。先核对 `_RunConfig.archive_path`，默认在 `PROJECT_PATH_MANAGER.cache_root / "nimble_downloads"` 下读取 `assets-20261110T085217Z-1-001.zip`，压缩包应含 `assets/`。从仓库根目录运行会**逐个覆盖** `PROJECT_PATH_MANAGER.nimble_model_dir` 下的五个文件。需要保留旧文件时先另选输出目录。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" common/kinematics/nimble/tools/prepare_assets.py
```

| 文件 | 内容与消费者 |
| --- | --- |
| `NIMBLE_GEOMETRY.pkl` | 米制模板、形状与姿态基、PCA 统计、骨骼关节回归、蒙皮权重、三组织面与切分边界。由运动学层和姿态 PCA 层读取 |
| `NIMBLE_TEXTURE.pkl` | diffuse、specular、normal 的纹理 PCA 基、均值、标准差。由独立纹理生成器读取 |
| `NIMBLE_SKIN_UV.pkl` | `5330` 个 UV 顶点和与皮肤 `9984` 个三角面对应的 UV 索引 |
| `NIMBLE_COLLISION.pkl` | 米制皮肤测地距离、表面掩码及皮肤/肌肉面。仅碰撞工具加载，原始距离矩阵约 `287 MB` |
| `NIMBLE_MANO_VREG.pkl` | `20` 组 MANO 顶点对应的三角顶点索引和重心权重。由拓扑映射、表面传递和参数拟合工具读取 |

准备工具将原始 CUDA tensor 映射到 CPU，保留原始顶点次序、权重与回归值，把模板、形状位移基、姿态位移基和碰撞距离转换为米。形状系数的统计保持不变，因此参数到几何的关系与原始毫米模型一致。`jreg_bone` 行和约 `0.994～1.021`，不进行归一化。原始 `skin_v_sep=-5990` 转换为正向起始位置 `8980`。

## 给皮肤贴图

从仓库根目录在项目环境运行，需纹理和 UV 两份资产。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from common.kinematics.nimble import NimbleTextureGenerator
from common.kinematics.nimble.tools.generate_texture import load_skin_uv

model_path = PROJECT_PATH_MANAGER.nimble_model_dir
textures = NimbleTextureGenerator(model_path / "NIMBLE_TEXTURE.pkl")
diffuse, specular, normal = textures(torch.zeros(1, 10))
verts_uv, faces_uv = load_skin_uv(model_path)
print(diffuse.shape, verts_uv.shape, faces_uv.shape)
```

[生成器](generate_texture.py)按 `texture_ncomps` 取前若干维，默认 10。归一化纹理码乘标准差、投影到各自的基并加均值，截断至 `[0,1]` 后从 BGR 转为 RGB。三张贴图各为 `(B,1024,1024,3)`。用 9984 个 UV 面索引 5330 个 UV 顶点，按面序与皮肤三角形配对。

## 修正局部穿透

安装 trimesh、rtree 和 PyTorch3D 后，从 [correct_skin_muscle_collision.py](correct_skin_muscle_collision.py) 导入 `SkinMuscleCollisionCorrector`。把米制的 `output.skin_vertices` 和 `output.muscle_vertices` 传给 `SkinMuscleCollisionCorrector(model_path)` 实例。碰撞距离矩阵约 287 MB，包含判定和射线查询涉及 CPU。

工具根据首个交点和法线把目标向外移 2 mm，组合 70% 直接位移和 30% 邻域位移。测地邻域截止 30 mm，衰减尺度 50 mm，权重按 L2 归一化。结果是新的、与梯度图分离的皮肤张量。原始输出保持不变。一次处理后仍可能有深穿透或擦边穿透，手指自交和手物接触需单独判断。

## 核对拓扑和拟合结果

[正向映射](map_to_mano_topology.py)可在 778 个点上比较表面。[反向工具](fit_to_mano_vertices.py)提供平滑位移传递和参数拟合。[输入限制与目标函数](../../../docs/nimble.md#从-mano-顶点恢复-nimble)解释了为什么只传递表面时内部节点不能当作恢复结果。

沿用上面的 Python 环境，运行 `OMP_NUM_THREADS=2 "$PYTHON" -m pytest -q tests/common/kinematics/nimble/tools`。准备脚本测试使用临时 ZIP，完整工具测试需准备好的资产及碰撞依赖。只检查反向路径可指定 `tests/common/kinematics/nimble/tools/test_fit_to_mano_vertices.py`，需要几何和对应文件。
