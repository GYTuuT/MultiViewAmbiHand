# 从图像取空间特征和条件 token

从 [common.modules.backbones](../../modules/backbones/__init__.py) 导入工厂。输入按 `(B,C,H,W)` 排列，图像归一化、裁剪和取哪些层由方法的特征提取器决定。接网络头之前先确认输出是否仍有空间轴。

| 要取的特征 | 入口 | 读取方式 |
| --- | --- | --- |
| patch 序列、任务条件或中间层 | [ViT 工厂](../../modules/backbones/vit.py) | 调用模型得到结构化输出，按 `patch_grid_size` 恢复网格。多层用 `get_intermediate_layers` |
| 分阶段卷积特征 | [ConvNeXt V2](../../modules/backbones/convnext.py) 的 `convnextv2_tiny` 或 `convnextv2_base` | 调用 `forward_features` 取特征列表 |
| 保持并行分辨率 | [HighResolutionNet](../../modules/backbones/hrnet.py) | 前向返回多分辨率分支列表。宽度参数用 `cfg_type="W18"`、`"W32"`（默认）或 `"W48"`。`cfg=` 会落入额外参数，无法切换宽度 |
| 只需前几段残差特征 | [resnet50](../../modules/backbones/resnet.py) | `depth=1` 到 `4` 选择阶段数。直接前向取最后输出，`forward_features` 取分阶段列表 |

## 验证空间轴

在仓库根目录用项目 Python 运行，无需权重。32×48 的图像以 16 为边长切成 2 行 3 列。两个任务 token 各自汇聚全图信息，不能当成额外的两个 patch。

```python
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from common.modules.backbones import vit_small_16

torch.manual_seed(7)
model = vit_small_16(pretrained_backbone_source=None, n_condition_tokens=2).eval()
images = torch.rand(2, 3, 32, 48)
with torch.inference_mode():
    features = model(images)

assert features.patch_grid_size == (2, 3)
assert features.patch_tokens.shape == (2, 6, 384)
condition = features.condition_tokens
assert condition is not None and condition.shape == (2, 2, 384)
assert not torch.allclose(condition[0], condition[1])
feature_map = features.patch_tokens.transpose(1, 2).reshape(2, 384, 2, 3)
print(feature_map.shape)
```

输出 `(2,384,2,3)` 可直接送给[上采样层](layers.md)。恢复长方形网格时使用实际高宽，单独的序列长度无法区分 2×3 和 3×2。

## DINOv3 条件 token

通过 ViT 工厂传入 `n_condition_tokens=K`，即可创建 `K` 个可学习的任务 token。每张图像共享同一组初始参数。序列顺序为 `[CLS, storage, condition, patches]`，所有 token 参与每层自注意力，二维 RoPE 作用于 patch 部分。`forward()` 和 `get_intermediate_layers()` 的层输出分别提供 `condition_tokens`，形状为 `[B, K, D]`。启用时，`forward_features()` 还提供 `condition_tokens` 和 `condition_tokens_norm`，分别对应归一化前后的条件特征。

默认 `K=0`，结构化输出的条件 token 轴为空，预训练加载使用原有的模型参数键。用旧预训练权重初始化 `K>0` 的模型时，工厂只为缺失的 `condition_tokens` 保留初始化值，其余权重严格加载。完整任务 checkpoint 按训练时的 `K` 构建模型后严格恢复。

## 选择权重文件

[路径表](../../modules/backbones/checkpoint_paths.py)从 `PROJECT_PATH_MANAGER` 解析本地文件。ViT 默认 `pretrained_backbone_source="dinov3"`，可用 small、small_plus、base、large、huge_plus，工厂名如 `vit_small_16_plus`。名称含 `_plus` 的工厂使用 SwiGLU 前馈层。`"lingbotvision"` 只登记 small、base、large，加载字典中的 `model`。`None` 跳过加载。模型实现见[本地 DINOv3](../../modules/thirdparty/Dinov3/model.py)。

ConvNeXt 和 HRNet 默认 `pretrained=True`，ResNet 默认关闭。HRNet 路径表只登记 W32，构造成功不能证明加载了期望权重。排查时先核对来源、工厂名、实际文件和初始化警告，再对照任务 checkpoint 的层宽和条件数。
