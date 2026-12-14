# 检查 ViT 的分层学习率

先看 [TrainingRecipe](../../training/ddp_runner/recipe.py) 的 `create_optimizer`。留空时[运行器](../../training/ddp_runner/optimization/components.py)使用默认 AdamW，按名称包含 `bias`、`norm`、`bn`、`ln` 分出免衰减参数。指定工厂时学习率和权重衰减取自工厂，入口同名默认值不会覆盖它。

## 用参数名推算初始分组

[create_layerwise_adamw](../../training/optimizer.py) 先跳过冻结参数，再从参数全名去掉 `backbone_prefix`。例如 [InteractionProximity](../../../PerViewMethods/InteractionProximity/training/recipes.py) 根据模型层级使用 `extractor.backbone.` 或 `frame.extractor.backbone.`，并由 `len(extractor.backbone.blocks)` 取块数。前缀含末尾的点。写错后参数可能全部按基础学习率训练。

令块数为 $N$，基础学习率为 $b$，`layerwise_decay_factor` 为 $d$，默认 0.85，范围为 $(0,1]$。每组学习率为 $b d^{N+1-i}$。假设两块、$b=10^{-4}$、$d=0.5$，在调度器生效前会看到以下结果。

| 去掉前缀后的名字 | 层号 i | 学习率 |
| --- | --- | --- |
| `patch_embed.proj.weight`、`pos_embed`、`rope_embed.` 下的参数、`cls_token`、`storage_tokens`、`mask_token` | 0 | 0.0000125 |
| `blocks.0.attn.qkv.weight` | 1 | 0.000025 |
| `blocks.1.attn.qkv.weight` | 2 | 0.00005 |
| 其他骨干参数、骨干外的预测头 | 3 或单独分组 | 0.0001 |

每层再分有、无权重衰减两组。维数不超过 1、以 `.bias` 结尾、名称分段满足 norm 或 embedding 规则的参数免衰减。`no_decay_name_parts` 匹配小写并按点拆分后的完整字段，例如 `query` 不会匹配 `query_proj`。是否衰减和学习率层级是两个独立判断。

## 对照运行快照

分组按层号递增，同层先有衰减再无衰减，空组省略，最后放骨干外参数。改变冻结范围、模块名或参数顺序后，恢复前对照旧分组与当前模型。在 `training_run_config.json` 的 `effective_configuration` 中核对工厂来源、组数和各组学习率。若各层比例对、整体偏低，检查[调度器的 warmup](ddp-runner.md)。
