<h1 align="center">MultiViewAmbiHand</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#项目特点">项目特点</a> ·
  <a href="#发布计划">发布计划</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#模型下载">模型下载</a> ·
  <a href="#数据与训练">数据与训练</a>
</p>

**MultiViewAmbiHand 从多视角 RGB 视频中重建双手的三维运动。** 输入两路或更多同步视频和相机标定参数，即可在同一坐标系下获得左右手的三维轨迹。每只手的逐帧结果包含 21 个三维关节的位置、MANO 姿态和手形参数。

https://github.com/user-attachments/assets/10a9622a-2c87-4ed1-9fb7-fd50aab000f7

**野外数据上的三维手部重建（in the wild）· 40 秒**<br>
视频中的 12 段实拍序列均来自**训练数据域之外的真实场景**，涵盖 4 种相机配置。重建时使用所有可用视角，视频选取其中三个视角展示。每行从左到右依次为 RGB 原图、关节投影、网格叠加和三维 MANO 重建结果。

你可以在 [WebStudio](MultiViewWebStudio/README.md) 中导入视频、检查重建结果并导出轨迹。如果已有单视角预测，也可以单独使用[多视角轨迹选择器](MultiViewTrajSelect/README.md)处理符合输入要求的候选姿态。

## 项目特点

- **结合多视角几何与运动信息消解单视角歧义。** 手指被遮挡时，多种三维姿态都可能与同一幅图像吻合。单视角网络保留这些候选。轨迹选择器检查每个候选在各视角的投影与关节热图是否吻合，以及各视角对帧间运动的判断是否一致，据此搜索整手的最优姿态轨迹，再逐指细化。
- **更换相机配置无需重新训练。** 网络只用单视角数据训练。推理时，轨迹选择器利用实际相机标定关联各视角的预测，因此可以适应训练时未见过的相机数量和空间布局。

### 大规模混合数据训练

我们用 **[15 个公开人手数据集](#公开训练数据集)** 和 **1 个自主合成的虚拟人手数据集 [SynGraspXL](data/SynGraspXL/)** 构建了大规模混合训练集，用于训练两个单视角预测网络 [PoseDynamics](PerViewMethods/AmbiHypoHandSwarm/PoseDynamics/) 和 [HeatmapTrans](PerViewMethods/AmbiHypoHandSwarm/HeatmapTrans/)。公开数据覆盖单手动作、双手交互、物体抓取和工具使用等场景。SynGraspXL 补充了合成的手物交互图像，以及对应的 MANO 姿态、手形和二维、三维关节标注。

## 发布计划

本项目对应的论文正在审稿中。代码和相关资源分两轮公开。

| 轮次 | 发布内容 |
| --- | --- |
| **第一轮 · 当前** | 单视角预测网络、多视角轨迹选择器、预训练权重、WebStudio 和 8 组多视角实拍片段 |
| **第二轮 · 计划中** | 论文中的 Benchmark 实验及评估代码 |

## 快速开始

按[运行环境与模型](MultiViewWebStudio/docs/development.md#运行环境与模型)配置 Python 环境并安装依赖，然后在仓库根目录启动 WebStudio。

```bash
python MultiViewWebStudio/app.py
```

保持终端运行，在浏览器中打开 [http://127.0.0.1:8096](http://127.0.0.1:8096)。

> [!TIP]
> 要试用[内置多视角片段](#使用内置多视角片段)，请[下载两个压缩包](#模型下载)。如果只想[处理自己的视频](#在-webstudio-中处理自己的数据)，下载 `checkpoints.zip` 即可。

### 使用内置多视角片段

我们提供 **8 组多视角实拍片段，每组 20 秒**，均包含同步视频和相机标定。解压两个压缩包后，刷新 WebStudio 页面。

要复现下图中的结果，点击 **导入同步视频**，在「内置片段」中选择 **ZED + RealSense 四视角 · 15:36**。工作台会自动载入四路视频和标定。完成[分阶段处理](MultiViewWebStudio/README.md#分阶段处理)后，切换到 **筛选** 标签页，即可对照四个视角检查双手网格。

![WebStudio 展示同一时刻双手网格在四路视频中的投影](MultiViewWebStudio/docs/images/zed-realsense.png)

*ZED + RealSense 四视角实拍。WebStudio 将同一时刻重建的双手网格投影到四路画面中。上排为 ZED 左右目，下排为两路 RealSense。*

<details>
<summary><strong>查看全部 8 组片段及目录结构</strong></summary>

| WebStudio 片段名称 | `MultiViewWebStudio/.built_in_clips/` 下的子目录 |
| --- | --- |
| ZED + RealSense 四视角 · 15:36 | `zed_realsense_10231536/` |
| ZED + RealSense 四视角 · 15:39 | `zed_realsense_10231539/` |
| 手机三视角 · 翻书 | `mobile_phone_book_subject_2/` |
| 手机三视角 · 水果 | `mobile_phone_fruit_subject_2/` |
| 头戴六视角 · 09/14 | `ego_mocap_2609141353/` |
| 头戴六视角 · 11/15 | `ego_mocap_2611152055/` |
| 固定阵列八视角 · 双手动作 | `rig_system_dual_hand/` |
| 固定阵列八视角 · 手物交互 | `rig_system_hoi/` |

上图所用片段解压后的目录结构如下。

```text
MultiViewWebStudio/.built_in_clips/zed_realsense_10231536/
├── zed_left.mp4
├── zed_right.mp4
├── rs_1.mp4
├── rs_2.mp4
└── calibration.json
```

各组片段的帧率、相机模型和采集方式见[内置片段指南](MultiViewWebStudio/docs/built-in-clips.md)。

</details>

### 在 WebStudio 中处理自己的数据

准备至少两路已同步、帧率一致、时长接近的视频，以及一份[相机标定 JSON](MultiViewWebStudio/docs/input.md#编写标定-json)。

1. **导入视频。** 点击 **导入同步视频**，选择视频和标定文件，确认相机名与 JSON 中的键一一对应。
2. **运行重建。** 建议先选一小段视频，依次完成抽帧与矫正、手部检测、两项单视角估计和多视角筛选。每一步的操作见[分阶段处理](MultiViewWebStudio/README.md#分阶段处理)。
3. **检查并导出。** 在 3D 查看器中检查双手运动。点击 **筛选结果 H5** 下载 `results.h5`，或[导出整套结果](MultiViewWebStudio/README.md#下载与导出)。

## 模型下载

两个压缩包均可从 [Google Drive 共享文件夹](https://drive.google.com/drive/folders/1ByxyxDJfILTl16kfoCsQVc4Dsx-dkwXx?usp=sharing) 获取。**处理自己的视频只需下载 `checkpoints.zip`**。要运行内置实拍示例，请同时下载 `built_in_clips.zip`。

| 下载（Google Drive） | 大小 | 内容 | 解压后的路径（相对仓库根目录） |
| --- | ---: | --- | --- |
| [↓ checkpoints.zip](https://drive.google.com/file/d/1sF7VpvY7F24jyC99ps-zqZ9LS5ADibQB/view?usp=sharing) | 2.20 GiB | 推理模型与权重 | `checkpoints/` |
| [↓ built_in_clips.zip](https://drive.google.com/file/d/1xAA_c5InkspxR1sDc-mAEYOHAQd0mpmk/view?usp=sharing) | 270.78 MiB | 8 组实拍视频及相机标定 | `MultiViewWebStudio/.built_in_clips/` |

> [!IMPORTANT]
> 两个 ZIP 都已保留仓库内的相对路径。请将它们放在**仓库根目录**，与 `README.md` 同级，直接在该目录下解压，避免多嵌套一层目录。

```bash
unzip checkpoints.zip
unzip built_in_clips.zip  # 仅运行内置实拍示例时需要
```

<details>
<summary><strong>核对模型和片段的存放路径</strong></summary>

```text
MultiViewAmbiHand/
├── checkpoints/
│   ├── PerViewMethods/
│   │   ├── AmbiHypoHandSwarm-VitLarge/
│   │   │   ├── PoseDynamics-261201173600/model_weights.pt
│   │   │   └── HeatmapTrans-261128200853/model_weights.pt
│   │   └── WiLoRDetector/detector_state_dict.pt
│   └── mano_models/
│       ├── MANO_LEFT.pkl
│       └── MANO_RIGHT.pkl
└── MultiViewWebStudio/
    └── .built_in_clips/
        ├── zed_realsense_10231536/
        └── ...
```

`.built_in_clips` 以英文句点开头，在 Linux 下默认隐藏。可用 `ls -a MultiViewWebStudio/` 查看。

</details>

**第三方模型来源** · WiLoR Detector 的原始权重由 [WiLoR 项目](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt) 提供，左右手模型来自 [MANO 官网](https://mano.is.tue.mpg.de/)。

## 数据与训练

### 公开训练数据集

单帧和时序训练均使用以下 15 个公开数据集。点击名称可访问各数据集的项目主页。使用预训练模型推理时无需下载训练集。

| 数据集 | 主要场景与样本 |
| --- | --- |
| [ARCTIC](https://arctic.is.tue.mpg.de/) | 双手协同操作带有活动部件的物体 |
| [Contact4D](https://jyuntins.github.io/Contact4D/) | 从外部视角拍摄的家具组装动作与手指接触 |
| [DexYCB](https://dex-ycb.github.io/) | 从多个视角拍摄的人手抓取 YCB 物体的过程 |
| [EgoEMG](https://zhenqis123.github.io/egoemg-site/) | 徒手动作和手物交互，使用图像与双手姿态标注 |
| [H₂O-3D](https://github.com/shreyashampali/ho3d) | 双手共同操作同一物体，手与物体相互遮挡 |
| [HanCo](https://lmb.informatik.uni-freiburg.de/resources/datasets/HanCo.en.html) | 多视角手部短视频，包含绿幕原图和替换背景后的图像 |
| [HO-3D v3](https://github.com/shreyashampali/ho3d) | 右手操作物体的序列，训练使用多视角版本 `HO3Dv3-Mv` |
| [HOT3D](https://github.com/facebookresearch/hot3d) | 头戴设备采集的第一视角手物交互，使用 Aria 序列 |
| [HRDexDB](https://snuvclab.github.io/HRDexDB/) | 人手与机器人手抓取物体，训练使用 Human 子集的右手样本 |
| [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/) | 单手动作和双手交互，训练时分别采样 |
| [OakInk](https://oakink.net/) | 不同操作意图下的人手抓握与物体交互 |
| [OakInk2](https://oakink.net/v2/) | 双手协作完成多步骤任务时的连续操作 |
| [Re:InterHand](https://mks0601.github.io/ReInterHand/) | 在不同光照条件下重新渲染的双手交互图像 |
| [SHOW3D](https://show3d-dataset.github.io/) | 室内外日常环境中操作物体的手部动作 |
| [TACO](https://taco2024.github.io/) | 双手配合使用工具操作物体，如用勺子搅拌碗中食物 |

### 混合采样与网络训练

上述数据集与 [SynGraspXL](data/SynGraspXL/) 共同参与训练。可在[单帧配方](data/MIXTURE/recipes/frame.json)和[时序配方](data/MIXTURE/recipes/temporal.json)中分别调整采样比例。

- **PoseDynamics** 生成 MANO 姿态候选并估计帧间运动。先训练单帧姿态网络，再以同一份权重为起点，分别训练 Pose Sampler 和 Motion 分支，最后合并两个分支。
- **HeatmapTrans** 预测关节热图、置信度和手腕深度，为多视角轨迹选择提供观测信息。
