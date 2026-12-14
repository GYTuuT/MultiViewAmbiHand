# 代码地图

文件职责与按阅读目的的源码落点。修改某行为时从这里选择起点；分层机制见 [model.md](model.md)。

## 文件职责

```text
__init__.py                家族包边界；公共面为空，网络由子包与 factory 导出
factory.py                 create_pose_dynamics 与 create_heatmap_trans：两套网络的构建函数与模块装配
feature_extractor.py       DinoV3FeatureExtractor 与 ImageFeatures：归一化、选层、tokens 与空间 maps
PoseDynamics/
  __init__.py              导出 PoseDynamics、MotionMemory 与按需解析的 create_pose_dynamics
  estimator.py             训练阶段选择、单帧前向、窗口前向与流式前向
  pose_queries.py          13 个角色 query、图像交叉注意与角色交互；运动角色选择
  frame_pose.py            帧姿态、五个回归头、弱相机解析、MANO 与 global 两套姿态
  pose_sampler.py          关节分歧、可靠证据编码与姿态残差合成
  pose_flow.py             root 专用与五指共享的两套条件残差 Flow
  motion.py                相邻步配对、增量与尺度头、相机系增量合成
  memory.py                MotionMemory 状态、因果记忆注意与状态推进
HeatmapTrans/
  __init__.py              导出 HeatmapTrans 与按需解析的 create_heatmap_trans
  estimator.py             热图、深度与 root 平移的单帧前向
  joint_heatmaps.py        关节热图 FPN 与去背景矩解码的 PyTorch 参考实现
  depth.py                 深度 query、系数回归、焦距读取与米制深度换算
  translation.py           root 像素采样与相机系反投影
  _decode/                 原生解码库加载、构建入口与 CPU/CUDA 源码
training/
  objectives/support.py    掩码归约、GT 姿态与关节解码、旋转误差与热图监督
  objectives/heatmap_trans.py  HeatmapTrans 损失与评估指标
  objectives/pose_stage1.py    Stage 1 损失与评估指标
  objectives/pose_sampler.py   Pose sampler 损失与评估指标
  objectives/motion.py         Motion 目标、四项损失与评估指标
  steps/                   四阶段 runner step：batch 适配、损失权重与评估绑定
  configs.py               训练、模型、数据与损失的类型化配置
  recipes.py               四个阶段的独立 recipe builder 与共享装配
  launch.py                可见 GPU、运行目录与阶段级启动入口
  run_directories.py       backbone 运行根目录、运行目录命名与按阶段选择导出
  schedule.py              Motion 学习率与多边乘积权重调度
  checkpoints.py           PoseDynamics 三份权重的合并
scripts/
  launch_training/         四个训练入口与权重合并入口
  export_epoch_weights.py  用某一轮 checkpoint 的 EMA 状态替换运行目录的导出
```

`training/steps/` 按 `heatmap_trans.py`、`pose_stage1.py`、`pose_sampler.py`、`motion.py` 各导出一对训练 step 与评估 step；`_shared.py` 提供 DDP 包装下的模型解包。`HeatmapTrans/_decode/` 中 `__init__.py` 负责加载原生库、首次使用时构建缺失或无法加载的库并决定是否回退，`build.py` 提供构建与安装入口，`cpu.cpp`、`cuda.cu` 与 `decode_common.h` 是算子源码；构建出的 `heatmap_decode_{cpu,cuda}.so` 是被忽略的本机产物，不进入版本库。

网络构建从 `factory.py` 的 `create_pose_dynamics` 和 `create_heatmap_trans` 进入。也可从对应子包导入同一个构建函数，子包通过模块级 `__getattr__` 按需解析。`PoseDynamics` 子包还导出 `PoseDynamics` 和 `MotionMemory`，`HeatmapTrans` 子包导出 `HeatmapTrans`。包根 `__all__` 为空，各子包与模块的公共面见各自的 `__all__`。

## 按阅读目的定位源码

| 阅读目的 | 文件 |
| --- | --- |
| 特征层选择、归一化与一次前向接口 | [feature_extractor.py](../feature_extractor.py) |
| 两套网络的默认构建参数与模块装配 | [factory.py](../factory.py) |
| 13 个角色 query 与图像交叉注意 | [PoseDynamics/pose_queries.py](../PoseDynamics/pose_queries.py) |
| 帧姿态五个回归头、弱相机解析与两套姿态 | [PoseDynamics/frame_pose.py](../PoseDynamics/frame_pose.py) |
| 关节分歧判定与可靠证据编码 | [PoseDynamics/pose_sampler.py](../PoseDynamics/pose_sampler.py) |
| root 专用 Flow、五指共享 Flow 与视觉调制 | [PoseDynamics/pose_flow.py](../PoseDynamics/pose_flow.py) |
| 因果记忆读取与状态推进 | [PoseDynamics/memory.py](../PoseDynamics/memory.py) |
| 相邻步配对、增量与尺度头、相机系增量合成 | [PoseDynamics/motion.py](../PoseDynamics/motion.py) |
| 训练阶段选择、单帧与流式前向 | [PoseDynamics/estimator.py](../PoseDynamics/estimator.py) |
| 热图 FPN 与矩解码的 PyTorch 实现 | [HeatmapTrans/joint_heatmaps.py](../HeatmapTrans/joint_heatmaps.py) |
| 深度 query、系数回归与米制深度换算 | [HeatmapTrans/depth.py](../HeatmapTrans/depth.py) |
| root 像素采样与相机系反投影 | [HeatmapTrans/translation.py](../HeatmapTrans/translation.py) |
| 热图、深度与平移的单帧前向 | [HeatmapTrans/estimator.py](../HeatmapTrans/estimator.py) |
| 原生解码库加载、首次构建与后端回退 | [HeatmapTrans/_decode/__init__.py](../HeatmapTrans/_decode/__init__.py) |
| 原生解码构建与安装入口 | [HeatmapTrans/_decode/build.py](../HeatmapTrans/_decode/build.py) |
| 掩码归约、GT 姿态解码与热图监督 | [training/objectives/support.py](../training/objectives/support.py) |
| 各阶段损失与评估指标 | [training/objectives/](../training/objectives/) |
| runner step 的 batch 适配与损失配置绑定 | [training/steps/](../training/steps/) |
| 训练、模型、数据与损失的配置字段 | [training/configs.py](../training/configs.py) |
| 各阶段的模型、数据集、损失、优化器与评估装配 | [training/recipes.py](../training/recipes.py) |
| Motion 学习率与多边乘积权重调度 | [training/schedule.py](../training/schedule.py) |
| backbone 运行根目录、运行目录命名与按阶段定位导出 | [training/run_directories.py](../training/run_directories.py) |
| 三份权重的前缀装配 | [training/checkpoints.py](../training/checkpoints.py) |
| 冻结权重同源核对、合并导出与来源记录 | [scripts/launch_training/merge_pose_dynamics.py](../scripts/launch_training/merge_pose_dynamics.py) |
| 从某一轮 checkpoint 的 EMA 状态重新导出权重 | [scripts/export_epoch_weights.py](../scripts/export_epoch_weights.py) |
| 多卡启动选择、运行目录与阶段级 launcher | [training/launch.py](../training/launch.py) |
| 各训练入口的默认配置 | [scripts/launch_training/](../scripts/launch_training/) |

各接口的字段契约见 [io-contracts.md](io-contracts.md)，指标口径见 [evaluation.md](evaluation.md)，修改联动与验证见 [development.md](development.md)。
