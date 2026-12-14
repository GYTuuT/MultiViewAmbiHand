# 用 NIMBLE 解码右手骨骼、肌肉和皮肤

同一次前向可以得到三套几何，适合比较皮肤表面与内部骨架的位置。肌肉形变由形状、姿态修正和蒙皮决定，没有独立激活输入。[运动学层](../kinematics/nimble/model.py)只提供右手。若要对齐 MANO，先决定需要[表面顶点、完整模型参数还是可重用的参考皮肤](#从-mano-顶点恢复-nimble)。

## 生成一只参考手

从仓库根目录在项目环境运行，只需 `PROJECT_PATH_MANAGER.nimble_model_dir` 下的 `NIMBLE_GEOMETRY.pkl`。缺少文件时先看[资产准备](../kinematics/nimble/tools/README.md)。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from ProjectPathManager import PROJECT_PATH_MANAGER
from common.kinematics.nimble import NimblePcaLayer, RotVectorNimbleLayer

model_path = PROJECT_PATH_MANAGER.nimble_model_dir
layer = RotVectorNimbleLayer(model_path)
pca = NimblePcaLayer(model_path, pose_ncomps=30)
output = layer(
    torch.zeros(1, 1, 3),
    pca(torch.zeros(1, 30)),
    torch.zeros(1, 20),
    torch.tensor([[0.0, 0.0, 0.6]]),
)
skin_vertices = output.skin_vertices
joints = output.joints
print(skin_vertices.shape, joints[0, 0])
```

`NimbleBasic(model_path, shape_ncomps=20, set_root_as_origin=True)` 接收 root 旋转 `(B,1,3,3)`、`19` 个非 root 骨段局部旋转 `(B,19,3,3)`、归一化形状参数 `(B,shape_ncomps)` 和可选平移 `(B,3)`。`RotVectorNimbleLayer` 的旋转为弧度轴角 `(B,1,3)` 与 `(B,19,3)`。`RotQuaternionNimbleLayer` 为非零、实部在前的 `wxyz` 四元数 `(B,1,4)` 与 `(B,19,4)`。所有输入采用同一 batch 大小，浮点输入转换到模型 buffer 的 device/dtype，保持梯度。

矩阵遵循列向量 `p_out = R @ p`，行存储点采用 `P @ R.T`。默认在形状混合后、姿态修正前减去当前手型的 root 坐标，因此输出以 root 为原点，再加 `trans`。此时 `trans` 就是 root 在外部坐标系中的位置。`set_root_as_origin=False` 保留模板 root，`trans` 为附加位移。全局 root 旋转不进入姿态修正。

`NimbleOutput` 包含 `skin_vertices (B,5990,3)`、`muscle_vertices (B,5635,3)`、`bone_vertices (B,3345,3)`、`joints (B,21,3)` 和 `bone_joints (B,25,3)`，所有几何单位为米。三组织三角面分别通过层的 `skin_faces`、`muscle_faces`、`bone_faces` buffer 获取。

例中应得到一批 5990 个皮肤节点，root 约为 `[0,0,0.6]`。其中只有 4994 个节点被皮肤三角面引用。做碰撞、形变或拓扑映射时保留全部节点和原始编号。

## 零参数和零旋转的区别

形状解码使用 `coeff = shape * shape_coeff_std + shape_coeff_mean`，再以 `shapedirs` 生成三组织形变。形状基提供 `20` 维，可显式取前若干维。零形状系数保留学习到的系数均值贡献，不等于省略形状混合。

`NimblePcaLayer` 默认取 `30` 维，支持 `1～57` 维。归一化姿态系数先乘系数标准差、加系数均值，投影到姿态基后再加轴角姿态均值，输出 `19` 个非 root 轴角。root 旋转始终由调用方独立指定。零 PCA 系数是学习到的参考姿态。完整零轴角表示静息姿态，二者不同。

模型含 `20` 个旋转骨段和 `25` 个 FK 节点。root 后依次是拇指骨链、食指、中指、无名指、小指。旋转节点索引为 `[0,1,2,3,5,6,7,8,10,11,12,13,15,16,17,18,20,21,22,23]`，五个末端节点使用单位局部旋转。姿态修正由 `19×9=171` 维 `vec(R_nonroot-I)` 驱动，蒙皮则使用全部 `25` 个节点变换。

关节从已完成形状混合的骨骼顶点回归，再参与 root 中心化和 FK。三组织共用这套关节、姿态修正与 LBS。自然 `21` 点通过原生节点 `[0,1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24]` 选择，顺序为 root、拇指、食指、中指、无名指、小指。该顺序方便与仓库其他手模型对应，但解剖关节和骨端点不等同于 MANO 的回归关节与皮肤指尖。

要生成静息姿态，在上例中将 `pca(torch.zeros(1, 30))` 换成 `torch.zeros(1, 19, 3)`。要核对 [MANO](mano.md) 表面误差，先用下面的映射统一拓扑，直接比较两套模型的 `joints` 会同时计入关节定义的差异。

## 在 MANO 拓扑上比较皮肤

沿用首例，另需 `NIMBLE_MANO_VREG.pkl`。

```python
from common.kinematics.nimble.tools.map_to_mano_topology import NimbleToManoTopology

mapping = NimbleToManoTopology(model_path)
mano_vertices = mapping(output.skin_vertices)
print(mano_vertices.shape)
```

每个目标顶点有 20 组皮肤三角形与重心权重。各组分别插值后取平均，得到 `(B,778,3)`。映射与输入需在同一设备，保留输入坐标系、单位、dtype 和梯度。所得顶点遵循 MANO 编号，形状系数和旋转仍属于 NIMBLE。[纹理、UV 与碰撞](../kinematics/nimble/tools/README.md)单独加载和调用。

## 从 MANO 顶点恢复 NIMBLE

[拟合工具](../kinematics/nimble/tools/fit_to_mano_vertices.py) 提供两条离线路线，输入均为 `(B,778,3)`、米制、右手、原生 MANO 顶点次序的表面。输入已经完成必要的左右手和单位转换。工具只估计刚体位姿，不拟合全局尺度。两条路线都复用现有 `20` 组对应的平均重心映射 `A`，没有唯一逆映射的假设。

### 表面形变传递

`ManoToNimbleSurfaceTransfer(model_path, reference_skin_vertices, smoothness=0.01)` 接收固定参考皮肤 `(5990,3)`，先用参考 MANO 与目标 MANO 的对应点进行无尺度 Kabsch 刚体对齐，再在原生皮肤三角网格的 4994 个表面节点上求解位移 D。

$$
\min_D \|A_sD-(V_{\mathrm{MANO}}-A V_{\mathrm{ref,aligned}})\|_F^2
+\lambda_{\mathrm{smooth}}\|LD\|_F^2.
$$

$L=I-D_{\mathrm{degree}}^{-1}W$ 是均匀随机游走 Laplacian，`A_s` 是 `A` 的表面列。两个损失使用未除节点数量的平方和，默认权重 `0.01`。连接的原生表面与位置观测共同确定解。CPU SciPy 稀疏分解在构造时完成，后续目标共享分解。方法采用 Laplacian 位移平滑，不包含局部旋转优化或完整 ARAP，不能保证较大手指弯曲时仍保持局部细节和无自交。Laplacian 表面编辑的背景见 [Sorkine 等，2004](https://igl.ethz.ch/projects/Laplacian-mesh-processing/Laplacian-mesh-editing/)。

调用 `transfer(mano_vertices)` 返回输入 device/dtype 的 detached `(B,5990,3)` 皮肤。只有 `surface_vertex_indices` 对应的 `4994` 个节点获得非刚体位移。其余 `996` 个内部皮肤节点只携带参考手的全局刚体变换，不能作为恢复的内部解剖结构使用。若需要骨骼、肌肉或可重用的姿态和形状参数，选下面的参数拟合。

### NIMBLE 参数拟合

`NimbleManoVertexFitter(model_path, pose_ncomps=30, shape_ncomps=20)` 作为 `nn.Module` 持有可微几何层、姿态 PCA 与映射，可用 `.double()`、`.to(device)` 配置计算。`fit(mano_vertices, max_iter=300, pose_prior_weight=1e-4, shape_prior_weight=1e-4)` 从归一化姿态/形状零码开始，Kabsch 初始化 root 旋转，随后用带 strong-Wolfe 线搜索的 PyTorch L-BFGS 最小化以下目标。

$$
\min_{c,\beta,R,t}
\frac{1}{778}\sum_i\left\|1000\,[A S(c,\beta,R,t)-V_{\mathrm{MANO}}]_i\right\|_2^2
+\lambda_{\mathrm{pose}}\operatorname{mean}(c^2)
+\lambda_{\mathrm{shape}}\operatorname{mean}(\beta^2).
$$

数据项单位为平方毫米，先验权重也采用平方毫米。每次目标计算通过加权最小二乘精确消去平移，权重保留资产的重心行和，包括其浮点舍入误差。旋转使用无尺度、无反射的刚体变换。零先验权重可用于无噪声实验，默认弱先验允许小量残差。每个 batch 成员分别拥有形状、姿态和 root 参数，优化其平均目标。该接口不共享跨帧身份形状。

返回 `NimbleFitResult`，包含 `output: NimbleOutput`、`pose_code`、`shape`、`global_rotvec`、`translation`、映射回 MANO 的 `mano_vertices`、逐样本 `data_rmse_mm`、迭代及函数求值次数。结果可由返回参数重新解码，张量全部 detached，不对优化过程反向传播。工具是固定初始化的局部优化，没有多起点搜索或收敛保证，不执行碰撞修正。骨骼/肌肉是 NIMBLE 先验下的预测，不能由外部表面唯一确定。

以下片段沿用上面的映射结果，先构造参考皮肤，再分别执行两条路线。

```python
from common.kinematics.nimble.tools.fit_to_mano_vertices import (
    ManoToNimbleSurfaceTransfer,
    NimbleManoVertexFitter,
)

fitter = NimbleManoVertexFitter(model_path).double()
reference = fitter.layer(
    torch.zeros(1, 1, 3),
    fitter.pca(torch.zeros(1, 30)),
    torch.zeros(1, 20),
)
transfer = ManoToNimbleSurfaceTransfer(model_path, reference.skin_vertices[0])
transferred_skin = transfer(mano_vertices)
result = fitter.fit(mano_vertices)
fitted_skin = result.output.skin_vertices
fitted_muscles = result.output.muscle_vertices
```

用上例的参考手做往返时，目标来自同一模型族。检查 `result.data_rmse_mm` 时不要再乘 1000，也不要把该结果当成真实扫描或独立 MANO 模型的拟合精度。对照[运动学测试](../../tests/docs/common/kinematics.md)可进一步检查非刚体形变、重解码和梯度。
