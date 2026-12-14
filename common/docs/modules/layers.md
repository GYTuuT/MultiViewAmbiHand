# 从特征布局选择网络层

以下公共类和工厂从 [common.modules.layers](../../modules/layers/__init__.py) 导入。先确定哪一轴表示图像网格、关节或查询，再决定要保留哪一组位置。

## 把低分辨率特征变成热图

从仓库根目录在项目环境运行，输入为合成特征。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from common.modules.layers import build_upsample

upsample = build_upsample("lightweight", 64, 21, scale_factor=2)
print(upsample(torch.randn(1, 64, 12, 16)).shape)
```

输出 `(1,21,24,32)`。通道数等于关节数仍需由训练监督建立通道与关节的对应。像素位置还要按[热图坐标](../training/dataprocessing.md)解释。

| [工厂键](../../modules/layers/upsample.py) | 空间分辨率怎样改变 |
| --- | --- |
| `lightweight` | 插值，按需用 1×1 投影调整通道 |
| `bilinear` | 双线性插值后用局部卷积细化 |
| `pixelshuffle` | 把通道重排到子像素位置，使用 ICNR 初始化 |
| `deconv` | 使用转置卷积或按设置先缩放再卷积 |

保持空间布局时使用[卷积残差块](../../modules/layers/convolution.py)。`ResidualConvBlock` 支持激活放在卷积前或后。`CBAMResidualConvBlock` 加入通道和空间注意力，随机深度在训练中按样本作用于残差分支。

## 让查询从图像取信息

[注意力层](../../modules/layers/attention.py)中，`SelfRoPEAttentionBlock` 在一个序列内交换信息。构造 `CrossRoPEAttentionBlock` 实例后调用 `block(query, key_value)`。输入分别为 `(B,Nq,D)` 和 `(B,Nk,D)`，结果沿用查询的 `Nq` 个位置。长方形空间序列可用 `query_hw` 和 `key_value_hw` 各自给出高宽。要使用普通多头注意力或独立正弦位置编码，选 `Attention` 或 `PositionalEmbedding`。

[条件线性层](../../modules/layers/linear.py)中，`AdaptiveLayerNorm` 计算 `LayerNorm(x) * (1 + gamma) + beta`。两项调制量都为零时仍会归一化。`ConditionalResidualBlock` 由调用方给调制量，`QueryEmbeddingLinearRegressor` 从 context 生成调制量并更新可学习查询。

## 关节特征沿哪些边传播

[图卷积](../../modules/layers/gcn.py)的 `SemanticGraphNetwork` 接收 `(B,节点数,特征数)`，返回相同节点顺序的特征。手部可用 `compute_adjacency_matrix_from_skeleton(21, get_hand_skeleton_connections())`，默认添加自环并对称归一化。边表按 [MANO 自然 21 点](../mano.md) 编号。把 15 个局部旋转的资产指序直接套到这里会连接错误的手指。身体骨架另用 `get_body_skeleton_connections`。

## 给已有模型加入 LoRA

1. 创建优化器前调用 `inject_lora(model, rank=16, alpha=16.0, target_layers=["query"])`。它原地替换名称含指定子串的 Linear 和 Conv2d 子层，空目标会匹配全部这两类层。检查返回的替换数量和实际参数名。
2. 被包装的基础权重被冻结。若只训练增量，用 `get_lora_params(model)` 选参数。其他未匹配的层是否训练仍由调用方决定。单独存取增量从 [LoRA.py](../../modules/layers/LoRA.py) 导入 `save_lora_state_dict`、`load_lora_state_dict`。前者返回增量字典，写入文件由调用方负责。恢复时配套相同底模和注入位置。
3. 推理时 `enable_runtime_lora_merge` 缓存融合权重，`disable_runtime_lora_merge` 关闭缓存。`merge_lora` 会把增量写入基础层并移除适配器。若还需继续分开训练，合并前保留原始权重和增量。
