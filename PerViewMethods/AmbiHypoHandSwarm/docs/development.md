# 开发指南：联动清单与验证

本页列出单视角 Swarm 的改动联动与验证入口。仓库级约束见[根目录 AGENTS.md](../../../AGENTS.md)。

## 修改联动清单

- 网络结构、损失或监督语义变化时更新 [model.md](model.md)。batch 字段、坐标系和流式状态有变化时同步 [io-contracts.md](io-contracts.md)。
- 训练入口、默认配置、运行目录和恢复方式变化时更新 [training.md](training.md)。阶段冻结、权重加载或合并契约变化时同步 [inference.md](inference.md)。
- 指标键、计数掩码或归约变化时更新 [evaluation.md](evaluation.md)。
- 文件职责或源码位置变化时更新 [code-map.md](code-map.md)。测试布局、命令和资源要求变化时同步[仓库测试指南](../../../tests/docs/PerViewMethods/AmbiHypoHandSwarm.md)与受影响的入口说明。
- 热图解码策略变化时同步模型或推理说明，并使用相同输入对照 PyTorch 与原生实现。涉及原生源码、构建方式或 PyTorch/CUDA 环境变化时按下文重新构建。

## 依赖与导入边界

- 库模块通过相对导入引用包内实现，通过绝对导入使用 `common`、`data` 和 `ProjectPathManager`。`scripts/` 和 `HeatmapTrans/_decode/build.py` 从仓库根目录运行，入口先把工作目录加入 `sys.path`，再使用绝对导入。
- 两网共用 `feature_extractor.py` 和 `HeatmapTrans/joint_heatmaps.py` 的实现，各自实例化 backbone 与热图头。子包通过模块级 `__getattr__` 按需从 `factory.py` 解析构建函数，避免工厂与子包之间的循环导入。
- 数据、共享组件和多视角 benchmark 的职责及导入边界见[本包 AGENTS.md](../AGENTS.md#边界)。

## 验证

### 自动化测试

```bash
# 包级测试（双侧 MANO 资产，原生对照视设备与扩展而定）
OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/PerViewMethods/AmbiHypoHandSwarm

# 仅训练入口与配方测试
OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/PerViewMethods/AmbiHypoHandSwarm/training/test_recipes.py

# 类型检查
PATH=/home/gyting/.nvm/versions/node/v24.19.0/bin:$PATH pyright PerViewMethods/AmbiHypoHandSwarm tests/PerViewMethods/AmbiHypoHandSwarm
```

`test_networks.py` 验证两网前向、几何、流式状态与阶段梯度。`test_heatmap_decode.py` 验证解码数值、后端对照及首次使用时原生库的构建、重建与回退。`training/test_recipes.py` 验证配置接线、GPU 选择、运行目录及恢复。资源要求和完整覆盖见[仓库测试指南](../../../tests/docs/PerViewMethods/AmbiHypoHandSwarm.md)。

### 原生热图解码

正常使用时，加载器在首次原生解码时自动构建缺失或无法加载的库；按 [README 的构建命令](../README.md#原生热图解码)可以手动预构建。CPU 扩展由项目 PyTorch 环境下的 C++ 工具链和 ninja 构建，CUDA 扩展还需要 CUDA toolkit 与目标 GPU 架构。构建过程使用源码旁的临时目录，完成后将 `heatmap_decode_cpu.so` 与 `heatmap_decode_cuda.so` 写入 [`HeatmapTrans/_decode`](../HeatmapTrans/_decode)。构建中的编译器、架构列表或工具链失败会归一化为加载失败，`auto` 回退到 PyTorch，`native` 报出原始原因；重建失败不会删除已有 `.so`。自动构建会在库目录上加进程间锁，避免 DDP 多进程同时编译。已运行的进程需要重启才能重新加载手动替换的共享库。后端选择和输入限制见[推理指南](inference.md#热图解码后端)。

### 合成输入 CPU 示例

单帧形状、流式缺观测与边掩码可运行[合成输入 CPU 示例](inference.md#可独立运行的-cpu-接口示例)，需要项目双侧 MANO 资产。
