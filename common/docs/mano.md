# 从 MANO 姿态得到顶点和关节

只计算关节误差时调用 `forward_joints`。需要轮廓、接触点或渲染时调用完整层，返回 `(vertices, joints)`。两者使用同一套手侧、指尖和坐标约定。需要带前臂的右手见 [ARMANO](armano.md)，需要区分皮肤、肌肉和骨骼见 [NIMBLE](nimble.md)。

## 先验证 root 和单位

从仓库根目录在项目 Python 环境中运行，需 `PROJECT_PATH_MANAGER.mano_model_dir` 下的 `MANO_RIGHT.pkl`。给平展手一个沿相机 Z 轴 0.6 米的平移。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from common.kinematics.mano import RotVectorManolayer

layer = RotVectorManolayer(str(PROJECT_PATH_MANAGER.mano_model_dir), "right")
root = torch.zeros(1, 1, 3)
fingers = torch.zeros(1, 15, 3)
shape = torch.zeros(1, 10)
translation_m = torch.tensor([[0., 0., 0.6]])
vertices, joints = layer(root, fingers, shape, translation_m)
torch.testing.assert_close(joints[:, 0], translation_m)
torch.testing.assert_close(joints, layer.forward_joints(root, fingers, shape, translation_m))
print(vertices.shape, joints.shape)
```

应得到 `(1,778,3)` 和 `(1,21,3)`。默认 `set_root_as_origin=True` 在形状混合之后减去当前手型的 root，再施加旋转和平移。此时 `trans` 是目标系中的 root 坐标，省略时为零。关闭中心化时，`trans` 是加到模型几何上的位移。若手型一变整只手就平移，先核对来源平移采用哪种定义。

## 把输入转成局部旋转

从 [common.kinematics.mano](../kinematics/mano/__init__.py) 导入下列层。前三种接口按顺序接收全局 root、相对父节点的手指旋转、`shape (B,10)` 和可选 `trans (B,3)`。

| 接口 | root | 手指 | 输入约定 |
| --- | --- | --- | --- |
| `RotMatrixManolayer` | `(B,1,3,3)` | `(B,15,3,3)` | 调用方提供旋转矩阵，普通前向不会主动正交化 |
| `RotVectorManolayer` | `(B,1,3)` | `(B,15,3)` | 轴角向量，模长为弧度 |
| `RotQuaternionManolayer` | `(B,1,4)` | `(B,15,4)` | 单位四元数，实部在前 `wxyz` |
| `AnatomicalManoLayer` | `(B,1,3,3)` | `(B,22)` | [按可动轴给角度](#22-维解剖角输入) |

**输入和输出的手指顺序不同。** 15 个局部旋转按食指、中指、小指、无名指、拇指排列，每指由近至远三个关节。输出下标 0 是 root，1–4、5–8、9–12、13–16、17–20 依次属于拇指、食指、中指、无名指、小指，各组最后一点是指尖。

[姿态工具](../kinematics/mano/pose.py)中的 `convert_finger_order` 通过 `"mano2nature"` 和 `"nature2mano"` 重排长度为 5 的轴，可先把 15 项拆为 5 组，每组 3 项。`mano_local_to_global_rotations` 和 `mano_global_to_local_rotations` 使用 root 在前、自然指序的 `(...,16,3,3)`。从全局还原局部时，用同一帧父节点全局矩阵的转置左乘子节点矩阵。送入解码器前还要恢复资产指序。

[ManoPcaLayer](../kinematics/mano/pca.py) 需要双侧 pkl。`rotvec2pca` 将 45 维手指轴角乘对应侧成分矩阵的逆，保留前 k 个系数。`pca2rotvec` 用前 k 行重建，截断后通常无法精确还原。投影和解码均不自动补姿态均值。先确认源数据保存的是残差还是完整轴角，只有残差需要按来源约定补均值。`Mano_Rotvec_Mean_Right` 和 `Mano_Rotvec_Mean_Left` 各含 root 在内的 48 项。

## 为什么只算关节也需要网格信息

[矩阵解码](../kinematics/mano/model.py)中，形状基先产生静息顶点 $V_s=V_0+B_s\beta$，关节回归得到 $J=J_{reg}V_s$。手型会改变骨架和旋转中心。局部姿态修正再按 15 个手指旋转相对单位阵的差生成 $V_p=V_s+B_p\,\mathrm{vec}(R_f-I)$，root 旋转只改变整体朝向。开启中心化时，后续计算使用同时减去 root 的顶点和关节。

沿父子链累积局部旋转和静息关节偏移得到 $G_j$。它的平移部分给出运动后的骨架关节。顶点需先相对各自静息关节定位，再按蒙皮权重混合，即 $v'_i=\sum_j w_{ij}G_j[v_{p,i}-J_j,1]^T$，取前三个分量并加 `trans`。

`forward_joints` 预先回归模板与形状基，直接算出 16 个骨架关节，只对指尖需要的顶点执行姿态修正和蒙皮。Torch 载入状态后重建这些派生缓冲区。若仅指尖不一致，对照[顶点表](../kinematics/mano/topology.py)检查 `finger_tips_mode`。

| 模式 | 从拇指到小指的取点方式 |
| --- | --- |
| `manopth`（默认） | 745、317、右 444 或左 445、556、673 |
| `smplx` | 744、320、443、554、671 |
| `center` | 每指取八个顶点的均值 |
| 五元组 | 按自然指序显式指定顶点 |

## 镜像后仍要选择解码资产

[双侧解码器](../kinematics/mano/bilateral.py)接收已统一为右手的 `pose (B,16,3,3)`、`shape (B,10)` 和 `is_right (B,)`，返回 FP32、米制、以 root 为原点的右手规范关节。设 $M=\mathrm{diag}(-1,1,1)$。

- `True` 直接用右手资产解码。
- `False` 用 `flip_mano_pose` 逐关节求 $MRM$，以左手资产解码，再把输出点的 x 取反。对应轴角变换为 `(x,-y,-z)`，四元数变换为 `(w,x,-y,-z)`。镜像姿态不会改变形状系数。

左侧 `fix_left_shapedirs=True` 会把 `shapedirs[:,0,:]` 反号，默认关闭。镜像后的图像方向相同，监督使用的形状基仍可能不同。例如 [data 的手侧表](../../data/docs/frame.md)中 DexYCB 镜像左手保留 False，InterHand 可用 True。Swarm Ambiguity 还将这个标签交给[手侧嵌入](../../PerFrameMethods/AmbiHypoHandSwarm/Ambiguity/model/stage1.py)和[关节解码](../../PerFrameMethods/AmbiHypoHandSwarm/Ambiguity/model/estimator.py)。恢复到原图应查来源手槽。

排查时固定非零形状、姿态和指尖定义，比较两路相对 root 的关节与镜像监督。零形状会掩盖形状基差异。若仅第 12 点不同，先核对左右中指尖 444 与 445 的取点差别。

## 22 维解剖角输入

`AnatomicalManoLayer` 使用对应手性的平展、平均形状模板定轴。每个手指关节的扭转轴指向父关节，参考上方向与扭转轴确定张合轴和屈伸轴。解剖角按 `XYZ` 顺序合成为 `R_x(twist) @ R_y(spread) @ R_z(bend)`，再换回 MANO 局部坐标系。左右手共用右手角度符号约定，同一组手指角在两侧表达镜像动作。解剖轴在模型状态重载时由模板重新派生。

`finger_angles` 为 `(B, 22)`，单位是弧度，与 MANO 矩阵解码的手指输入采用相同的资产顺序。每个关节只接收下表列出的控制角，其余轴角度固定为零。角度范围由调用方控制。

| 下标（从 0 开始） | 手指 | 输入顺序 |
| --- | --- | --- |
| 0–3 | 食指 | MCP 张合、屈伸，PIP 屈伸，DIP 屈伸 |
| 4–7 | 中指 | MCP 张合、屈伸，PIP 屈伸，DIP 屈伸 |
| 8–11 | 小指 | MCP 张合、屈伸，PIP 屈伸，DIP 屈伸 |
| 12–15 | 无名指 | MCP 张合、屈伸，PIP 屈伸，DIP 屈伸 |
| 16–21 | 拇指 | CMC 扭转、张合、屈伸，MCP 张合、屈伸，IP 屈伸 |

沿用首例中的 `torch`、`shape` 和 `translation_m`，以下调用用零角度构造平展手。

```python
from common.kinematics.mano import AnatomicalManoLayer

anatomical = AnatomicalManoLayer(str(PROJECT_PATH_MANAGER.mano_model_dir), hand_type="right")
root_matrix = torch.eye(3).reshape(1, 1, 3, 3)
angles = torch.zeros(1, 22)
joints_only = anatomical.forward_joints(root_matrix, angles, shape, translation_m)
```

### 3D 姿态输入对照

若需保留已有对照页，先更换输出路径以免覆盖。从仓库根执行 `/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python common/kinematics/mano/visualize_pose_comparison.py`。脚本使用右手 MANO 资产和 Plotly 生成可离线旋转、缩放的 HTML。上排展示同一食指 PIP 屈伸在两种接口中的输入值，下排展示常规 MANO 在屈伸基础上额外施加扭转后的结果。默认写入 `PROJECT_PATH_MANAGER.cache_root / "mano_pose_comparison/compare_pose.html"`，角度与输出路径在脚本的 `RunConfig` 中设置。

## 选择运行方式

训练和拟合优先用 Torch。只用 NumPy 时从同一包导入前缀为 `Numpy` 的三种适配器，准备对应侧 `MANO_RIGHT.npz` 或 `MANO_LEFT.npz`。该路径在 CPU 上独立计算，不提供梯度和模块状态。比较两种实现请用相同资产、指尖模式和数值容差。

## 原生推理后端

`ManoBasic(model_path, backend="native")` 和三种 Torch 旋转适配器均可显式选择原生后端。默认 `backend="torch"`。在 `torch.no_grad()` 或 `torch.inference_mode()` 下，原生后端接受模型设备上的 FP32（IEEE 精度）或 FP64 计算。公开入口继续按模型 buffer 转换输入，返回单位为米的顶点及自然序关节。启用梯度、前向自动微分、autocast、`torch.compile` 或降低矩阵乘法精度时，解码使用现有 Torch 路径。仅调用 `.eval()` 仍保留梯度模式。

完整路径从当前形状顶点回归静息关节，仅关节路径读取模块已有的关节与指尖派生基。CPU 与 CUDA 共享三级手指 FK 和 `3×4` 蒙皮公式。批量稠密形变使用设备上的矩阵乘法，CPU 的单手完整网格使用单线程矩阵向量乘法。CUDA 在当前设备的当前 stream 上生成每次调用独立的输出。

首次调用原生推理时，CPU 加载 `common/kinematics/mano/native/mano_lbs_cpu.so`，CUDA 先加载该库注册算子，再加载同目录的 `mano_lbs_cuda.so`。所需库缺失或无法加载时，当前 Python 环境自动编译对应库并原子替换到 `native/`，后续进程直接复用。Git 忽略本地库与临时构建目录。自动编译需要该目录可写、C++ 编译器和 Ninja，CUDA 编译还需要匹配的 CUDA Toolkit。修改原生源码后，按[首页](../README.md)设置 `PYTHON`，在仓库根目录执行 `"$PYTHON" -m common.kinematics.mano.native.build cpu` 或 `"$PYTHON" -m common.kinematics.mano.native.build cuda`，然后启动新的 Python 进程。[构建脚本](../kinematics/mano/native/build.py)直接读取位置参数 `cpu` 或 `cuda`，没有 `--help` 选项。

[运动学测试](../../tests/docs/common/kinematics.md#mano)覆盖双侧、解剖角与原生路径。

## 身体姿态接口

[SMPL](../kinematics/smpl/model.py) 人体模型提供 24 关节与 6890 顶点的 PyTorch 线性混合蒙皮。通过 `common.kinematics.smpl` 导入 `RotMatrixSmplLayer`、`RotVectorSmplLayer` 或 `RotQuaternionSmplLayer`。矩阵层接收根旋转 `(B,1,3,3)`、身体旋转 `(B,23,3,3)`、形状参数 `(B,10)` 以及可选平移和缩放。设置 `return_lsp=True` 且资产目录含 `J_regressor_lsp.npy` 时，返回 14 个 LSP 关节。构造器会发出未测试警告，使用前请独立核对所用资产和坐标约定。
