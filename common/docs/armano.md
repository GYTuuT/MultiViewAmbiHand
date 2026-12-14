# 用 ARMANO 给右手加上前臂

需要手与前臂连续的网格时，使用 [RotVectorArmanoLayer](../kinematics/armano/layers.py)。它以右手 MANO 的 15 个手指旋转和 10 个形状系数为输入，另接收整条前臂的扭转。只需双侧手部或只算关节时，选 [MANO](mano.md)。

## 分清整手旋转和前臂扭转

从仓库根目录在项目环境运行。`PROJECT_PATH_MANAGER.armano_model_dir` 要同时包含 `ARMANO_RIGHT.pkl` 和 `ARMANO_UV.pkl`，即使暂时不贴纹理也需要 UV 文件。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from common.kinematics.armano import RotVectorArmanoLayer

layer = RotVectorArmanoLayer(str(PROJECT_PATH_MANAGER.armano_model_dir))
root = torch.zeros(1, 1, 3)
fingers = torch.zeros(1, 15, 3)
twist = torch.tensor([[[0., 0., torch.pi / 2]]])
vertices, joints = layer(root, fingers, twist, torch.zeros(1, 10))
print(vertices.shape, joints[:, :21].shape, joints[:, 21:].shape)
```

默认得到 922 个顶点、21 个自然序手部关节和沿前臂从 root 向肘排列的 4 个节点，均以米计。`set_root_as_origin=True` 时可选第五个参数 `trans (B,3)` 给出 root 位置。全局旋转会带动手和前臂。例中 `wrist_rvc` 只控制前臂链，绕 Z 的 90° 在转成矩阵前均分，每段 22.5°，末段相对 root 累积 90°。关节位置还受骨段偏移影响。

已有分段旋转时直接用 [ArmanoBasic](../kinematics/armano/model.py)。传入 `(B,1,3,3)` 全局矩阵和 `(B,19,3,3)` 局部矩阵，后者先放 MANO 资产序的 15 项，再放四段前臂。每段填相同的 90° 会累积整圈。姿态均值由调用方按来源决定。

## 手部对照与细分

20 个骨架关节沿父节点累积变换，手指和前臂分别从 root 出发。蒙皮后追加五个右手 `manopth` 顶点并重排。手部输出能按相同下标与 MANO 比较，接缝使两套资产的坐标有差异。[回归测试](../../tests/common/kinematics/armano/test_armano.py)分别比较手部、前臂链与全局变换。

渲染时用 `faces` 索引几何，用 `faces_uv` 索引 `verts_uv`，通过面和面内角对应。未细分时有 1840 个三角面和 1105 个 UV 顶点。接缝可以让同一个几何点有多个纹理坐标，因此不能共用顶点编号。纹理生成见 [NIMBLE 工具](../kinematics/nimble/tools/README.md)。

`mesh_interp_times` 默认为 0。每轮[细分](../kinematics/armano/subdivision.py)给每条唯一边追加中点，每个三角形变为四个，几何与 UV 各算各的边。形状基、姿态基和蒙皮权重线性插值，只有网格模板接受 Taubin 平滑。关节回归仍使用最初的 922 行。原指尖编号仍可用，坐标可能随平滑改变。做数值对照时记录细分次数并使用相同设置。
