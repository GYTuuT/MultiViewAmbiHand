# 网络机制

两张独立网络的完整机制说明：整体架构与共享模块、符号与坐标约定、热图矩解码，以及 PoseDynamics 的帧姿态、姿态采样、运动解码和 HeatmapTrans 的结构与监督。训练入口与配置见 [training.md](training.md)，推理与权重交接见 [inference.md](inference.md)。

## 整体架构与共享

两张网络各自持有完整的 DINOv3 backbone，互不共享参数。`PoseDynamics` 由 `FramePose`、`PoseSampler`、`MotionDecoder` 三个子模块和一份 `BilateralManoJointDecoder` 组成：`FramePose` 完成一次图像编码并给出确定性帧姿态，`PoseSampler` 用同一次编码的最深层特征图生成同帧姿态假设，`MotionDecoder` 取帧级 root 与五个 root-relative 手指角色，结合因果记忆预测相邻采样步的旋转增量。`HeatmapTrans` 独立读图，输出关节热图、单个 root 深度和相机系 root 平移。

两张网分别实例化特征提取器和热图头，共用 `feature_extractor.py` 的 `DinoV3FeatureExtractor` 以及 `HeatmapTrans/joint_heatmaps.py` 的 `JointHeatmapHead` 和 `decode_heatmap_moments` 实现。

```mermaid
flowchart TD
    I["RGB 手部裁剪"] --> V["DinoV3 ViT：一次提取 (-5,-1) 两层特征"]
    V --> Q["LN→Linear→Dq；13 个角色 query；3 层图像交叉注意 + 角色自注意"]
    Q --> H["root 6D / local 手指 18D / root-relative 手指 18D / β 10 / 弱相机 3"]
    V --> L["小热图 FPN：两层投影 64 通道 → 32×32 21 通道"]
    L --> D["去背景矩解码：heatmap_uv_px"]
    H --> M["MANO 解码（按形状基标记选资产）"]
    M --> U["弱透视投影 → mano_uv_px"]
    V --> E["按 MANO 投影采样 21 个 token；歧义关节不进入 K/V"]
    U --> E
    D --> E
    H --> E
    E --> FL["root 6D Flow + 五指共享 18D Flow"]
    FL --> O["残差左乘帧姿态 → S 个姿态假设 → MANO 解码关节"]
```

```mermaid
flowchart TD
    Q["帧级角色条件：root 与五个 root-relative 手指 query"] --> P["线性投影 Dq→Dm"]
    P --> R["因果记忆读取：K 个历史槽，槽位相对编码只加 key"]
    P --> F["配对：current / previous / 差值 拼接 3·Dm → Dm，与记忆输出残差相加"]
    R --> F
    F --> C["6 个预测 query 读出配对特征"]
    C --> DH["root 头 + 五指共享 finger 头 → 旋转增量"]
    C --> SH["detach 条件 → root / 共享 finger 尺度头"]
    DH --> GD["用前驱 root 合成相机系增量 global_delta"]
```

```mermaid
flowchart TD
    I["RGB 手部裁剪"] --> V["DinoV3 ViT：一次提取 (-8,-4,-1) 三层特征"]
    V --> F["热图 FPN：三层投影 128 通道 → 64×64 21 通道"]
    F --> D["去背景矩解码：pred_hm_j2d / pred_hm_cov / pred_hm_cfd"]
    V --> C["单个深度 query 自深至浅遍历三层 token（CrossRoPE）"]
    C --> K["MLP 回归对数深度系数"]
    K --> Z["参考深度 × exp(coeff / γ) → pred_depth"]
    D --> S["root 均值 + 协方差采样（特征值下限 1e-6）× U 个位置"]
    Z --> S
    S --> O["proj_K 反投影 → 相机系 root 平移，共用同一深度"]
```

`DinoV3FeatureExtractor`（包根 `feature_extractor.py`）用一次 backbone 前向取回所选 block 的归一化 hidden states，只保留空间 patch token，并整理成 `ImageFeatures`：`tokens` 是按深度递增排列的 `(B, Hp·Wp, Dv)` 序列，`maps` 是对应的 `(B, Dv, Hp, Wp)` 空间图，`grid` 是共同的 patch 网格 `(Hp, Wp)`。`feature_layer_ids` 按 Python 索引选取 block，必须互不相同且深度递增。默认构建下 PoseDynamics 选 `(-5, -1)`，ViT-B 上即第 7、11 块；HeatmapTrans 选 `(-8, -4, -1)`，即第 4、8、11 块。可选 backbone 为 `vit_small`、`vit_small_plus`、`vit_base`、`vit_large`、`vit_huge_plus`，均为 patch-16；`pretrained_backbone_source="dinov3"` 从项目路径加载预训练权重，传 `None` 保持随机初始化。

`set_backbone_trainable(trainable)` 先对整个 backbone 设置 `requires_grad`，再冻结最深选层之后的 block：这些 block 不在损失图中，冻结后 DDP 可以使用默认的梯度归约器。

## 符号与坐标约定

| 符号 | 含义 |
| --- | --- |
| B | batch 中独立手部样本或轨迹的数量 |
| T | 当前 chunk 的采样步数；Motion 训练窗口为历史行数加 current 长度 |
| H、W | 输入裁剪高度和宽度；训练默认 256×256 |
| Hp、Wp | DINOv3 patch 网格；ViT-B/16、256 输入时 16×16 |
| Dv | backbone 特征宽度；ViT-B 为 768 |
| Dq | 帧级角色 query 宽度，默认 256 |
| Da | 姿态 Flow 条件宽度，默认 256 |
| Dm | 时序特征宽度，默认 256 |
| Dz | 深度 query 宽度，默认 256 |
| Ha、Wa | FramePose 小热图高宽；默认构建 32×32 |
| Ht、Wt | HeatmapTrans 热图高宽；默认构建 64×64 |
| K | 记忆容量，以采样步计；工厂默认 9，Motion 训练入口沿用 |
| S | 网络生成的姿态假设数；Pose sampler 训练与评估为 30 |
| U | 每帧 root 像素位置样本数，默认 1 |
| N | 数据集提供的姿态监督假设数；Pose sampler 训练为 30 |
| σ | 热图目标高斯的标准差，以格计：`max(1, 0.04·max(Hh, Wh))`，32 热图为 1.28，64 热图为 2.56 |
| τ | 歧义距离占裁剪长边的比例，默认 0.04 |

输入 `crop_rgb` 是浮点 RGB，范围 `[0,1]`，轴为 `B×3×H×W`。特征提取器内部用 mean=(0.485,0.456,0.406)、std=(0.229,0.224,0.225) 标准化，调用者不应重复标准化。网络接收已完成 bbox 裁剪、缩放与手性处理的 canonical-right 图像，不内置检测器或原图坐标恢复。

`use_native_left_shapedirs`（B，bool）是样本归一化后的 MANO 资产侧标记，取 `~is_right`。它先加到 shape 角色的条件上，再选择解码资产：`True` 走左资产，姿态先镜回左侧解码，然后把关节 x 反射回 canonical-right 系；`False` 走右资产。镜像左手是否保留左侧别取决于数据集是否修正左形状基，规则见[数据集访问分层](../../../data/docs/access-layering.md)。

旋转采用列向量约定 $p'=Rp$；残差和增量总是左乘。16 个旋转关节为 root + 5 指×3 关节，顺序是 index、middle、pinky、ring、thumb；21 个几何关节和热图通道为自然序 root、thumb、index、middle、ring、pinky，每指 4 个点。两种顺序的手指轴不能按相同下标互换，可靠度模式通过 `convert_finger_order(..., "nature2mano")` 对齐到旋转分支。

MANO 解码输出 root 对齐的 3D 关节，单位 m；2D 坐标位于裁剪像素域；旋转损失训练使用 rad，Motion 评估以 deg 报告。PoseDynamics 不预测根平移，弱相机只用于裁剪内的 2D 投影；HeatmapTrans 的 root 平移来自单个回归深度加反投影。

## 热图头与矩解码

`JointHeatmapHead` 自深至浅融合所选层的空间图。每层先用 1×1 卷积投影到 `width`，再经残差卷积块得到侧路特征。每次融合把当前结果上采样 `scale` 倍（默认 2，双线性），用双线性插值对齐侧路特征，两者相加后再过一个残差卷积块。最后用 1×1 卷积输出 21 通道原始响应。选取 `L` 层时，输出高宽为 patch 网格高宽分别乘 `scale^(L−1)`。对默认的 256×256 输入和 16×16 patch 网格，PoseDynamics 用两层、64 通道得到 32×32 热图，HeatmapTrans 用三层、128 通道得到 64×64 热图。矩解码把热图格 `(x,y)` 映射到裁剪像素 `(x·W/Wt, y·H/Ht)`。

`decode_heatmap_moments` 在无梯度下把热图解码为 root 等关节的像素统计，两张网共用。它返回 `pred_hm_j2d`（B×21×2，裁剪像素，可以落在 crop 外）、`pred_hm_cov`（B×21×2×2，平方像素，另加 `1e-6·I`）和 `pred_hm_cfd`（B×21，取值 `[0,1]`）。FramePose 只取其中的均值作为 `heatmap_uv_px`，后端固定为 `auto`；HeatmapTrans 保留三项，并使用自身配置的后端（后端选择见 [inference.md](inference.md#热图解码后端)）。PyTorch 参考实现的步骤如下。

1. 逐图去背景：`background` 取该关节全部格响应的中位数，`residual` 为响应减去背景；噪声估计为 `1.4826·median(|residual|)`。
2. 取主峰：`residual` 最大的格 `(peak_x, peak_y)` 及其响应 `peak`。
3. 局部窗口：以主峰为中心，各轴保留 `|offset| ≤ 3σ` 的格，窗口外的响应置零。
4. 显著响应：高于 `max(3·noise, 0.02·peak)` 的局部响应构成质量 `mass`。总质量不超过 `1e-8`，或 `peak ≤ 5·noise`，判为无支撑。
5. 可见矩：按质量加权求两轴的均值、方差和协方差，单位为格。
6. 触边判定：有质量的格到主峰的最大轴向距离为 `radius`；当 `min(peak, size−1−peak) ≤ radius` 时该轴触边。
7. 触边恢复：只对触边轴执行，恢复无效时保留可见矩。
   - `analytic`（默认）：在窗口内用梯形权重（首末格取半权重）求一阶矩，再扣除截断高斯的一阶矩，`shift = (一阶矩 − σ²·(首格响应 − 末格响应)) / mass`；方差取名义值 σ²。有效条件为可用格不少于 3、质量大于 `1e-8`、`|shift| ≤ 3σ`。
   - `fit`：对可见的 log 轴向分布做加权二次回归，权重为相对强度的平方，曲率带一个朝向 −0.5 的先验，先验权重为 `(4·noise/轴向峰值)²`；方差取 `−0.5/曲率`，均值偏移取 `斜率·方差`。有效条件为可用格不少于 3、求解成功、方差在 `[0.25, 4]`（以 σ² 计）、`|均值偏移| ≤ 3`（以 σ 计）。
   - 两种模式的可用格都要求轴向分布高于 `max(0.02·轴向峰值, 2.5·noise·√另一轴窗口格数)`。
8. 恢复成功的轴使用主峰格加偏移作为均值，并采用恢复后的方差。任一轴恢复成功时，xy 协方差置零。
9. 无支撑时均值取热图网格中心、方差取 σ²、协方差为 0。
10. 像素域换算：均值乘以 `W/Wt`、`H/Ht`，方差乘以其平方，协方差乘以两者之积，再加 `1e-6·I`。

置信度是分布离散度与参考尺度的相似度：$\hat\sigma=\sqrt{\mathrm{Var}(x)+\mathrm{Var}(y)}$，$\sigma_{ref}=\sqrt2\,\sigma$，相似度为 $\min(\hat\sigma,\sigma_{ref})/\max(\hat\sigma,\sigma_{ref})$。主峰响应不超过 0.1，或任一触边轴没有恢复成功，置信度为 0；无支撑的图同样为 0。它不是校准概率。

## PoseDynamics

### FramePose：角色条件与确定性几何

`PoseQueryDecoder` 读取最深选层的 tokens。入口为 `LayerNorm(Dv) → Linear(Dv→Dq)`；13 个可学习角色 query 按顺序为 root、5 个 local 手指（每指覆盖其 3 个旋转关节）、5 个 root-relative 手指、shape、camera。每个块先让角色 query 对带 patch 网格位置的图像 tokens 做一次 RoPE 交叉注意（残差相加），再用一个 pre-norm 的 `TransformerEncoderLayer` 让全部 13 个角色互相交互；默认 3 个块、8 heads、FFN 512，最后 LayerNorm。

| 子模块 | 默认结构 | 输出 |
| --- | --- | --- |
| `root_head` | `LN(Dq) → Linear(Dq,256) → GELU → Linear(256,6)` | 相机系 root 旋转 |
| `local_finger_head` | 同结构输出 18D，五指共享 | B×15×3×3，父关节相对 |
| `root_relative_finger_head` | 与 local 头同结构、权重独立，输出 18D | B×15×3×3，root 坐标系累计朝向 |
| `shape_head` | 形状基 `Embedding(2,Dq)` 加到 shape 角色后接回归头，输出 10 | MANO β |
| `camera_head` | 同结构输出 3 | 弱相机残差 `[a,b_x,b_y]` |

6D→旋转矩阵在 FP32、关闭 autocast 下正交化。两个手指头没有近恒等初始化。弱相机解析为：

$$
s=\operatorname{clip}\Big(\exp(a)\frac{\max(H,W)}{\ell_{ref}},\,1,\,10^5\Big),\qquad
(t_x,t_y)=(W/2,H/2)+\max(H,W)(b_x,b_y),\qquad
u_j=s(X_j,Y_j)+(t_x,t_y),
$$

其中 $\ell_{ref}=0.2$ m；$s$ 的单位是 px/m，$(t_x,t_y)$ 的单位是 px。零残差先验是 0.2 m 参考手长铺满裁剪长边、root 位于裁剪中心。

网络同时给出两套 16 关节姿态。`mano_pose` 为 `[Q, L]`：root 朝向配父相对手指旋转，是 MANO 解码和姿态残差的基线。`global_pose` 为 `[Q, Q·F]`：root 朝向配由独立估计的 root-relative 朝向 $F$ 合成出的相机系手指朝向。同一指上局部视角为 $L_1,L_2,L_3$ 时，root 坐标系的累计朝向为 $L_1,L_1L_2,L_1L_2L_3$。`PoseDynamics` 用同一份 `BilateralManoJointDecoder` 把 `mano_pose` 和 β 解码成 `mano_joints_m`，资产侧由 `~use_native_left_shapedirs` 决定，再按弱相机投影得到 `mano_uv_px`。

| 输出 | 形状 | 语义 |
| --- | --- | --- |
| `pose_queries` | B×13×Dq | 13 个角色条件；槽 0 与 6..10 供 MotionDecoder 使用 |
| `root_rotation` | B×3×3 | 相机系 root 朝向 |
| `finger_local_rotation` | B×15×3×3 | 父关节相对手指旋转 |
| `finger_root_relative_rotation` | B×15×3×3 | root 坐标系累计手指朝向 |
| `mano_pose` / `global_pose` | B×16×3×3 | `[Q, L]` 与 `[Q, Q·F]` |
| `mano_betas` | B×10 | MANO β |
| `weak_camera` | B×3 | 解析后的 `[s, t_x, t_y]` |
| `joint_heatmaps` | B×21×Ha×Wa | 小热图原始响应 |
| `heatmap_uv_px` | B×21×2 | 小热图解码的均值，detach |
| `mano_joints_m` | B×21×3 | root 对齐关节，m，自然序 |
| `mano_uv_px` | B×21×2 | 关节的弱投影，裁剪像素 |

下表为 Stage 1 的默认损失权重。前三项先按表中比例合成姿态损失，再乘 `weight_pose`（默认 1.0）。前六项使用 `hand_supervision_valid`，二维损失各用对应的关节掩码。评估口径见 [evaluation.md](evaluation.md#posedynamics-stage-1)。

| 项目 | 形式 | 权重 |
| --- | --- | ---: |
| root 旋转 | 测地弧度误差 | 1/16 |
| local 手指旋转 | 15 指节测地弧度误差的均值，目标为 `hand_rmt` | 15/32 |
| root-relative 手指旋转 | 同上，目标由 GT local 沿各指链累积到 root 坐标系 | 15/32 |
| shape | β 系数 L1 绝对误差 | 0.5 |
| root 对齐关节 | local 与 global 两分支各自解码后的 root 对齐误差取均值，mm；参考为 MANO 对 GT pose 与 GT shape 的解码 | 0.1 |
| 局部手指关节 | 预测与 GT 共用单位 root 旋转、GT β 和同侧 MANO 资产，使用各自的局部手指旋转解码，计算 21 点平均距离，mm | 0.1 |
| 弱相机投影 | 逐关节像素 L2；投影输入 detach，梯度经相机头回到角色条件器与 backbone，不进入姿态头和形状头；掩码为 `joint_supervision_valid` | 0.01 |
| 小热图 | 高斯目标的逐关节平方误差；掩码为 `joint_heatmap_valid` | 0.01 |

局部手指关节项在 root 坐标系里比较自然序关节。每只手的误差为 $1000\sum_{j=1}^{21}\lVert J^{\mathrm{pred}}_j-J^{\mathrm{GT}}_j\rVert_2/21$，其中关节坐标以 m 计，root 同样计入分母。GT 解码在 `no_grad` 下执行，预测解码的梯度回到 local 手指头及其共享特征。

热图目标以 `joint2d` 的裁剪像素坐标为中心映射到连续格坐标，不裁剪中心，也不对可见部分重新归一化；中心落在 crop 外的关节仍提供热图尾部的监督。

### PoseSampler：可靠证据与残差 Flow

歧义由热图均值与 MANO 投影的直接分歧决定：逐关节距离 $d_j=\|u_j^{hm}-u_j^{mano}\|_2$，MANO 投影落在 `[0,W)×[0,H)` 之外或 $d_j>\tau\max(H,W)$ 的关节标为歧义，256 输入下阈值为 10.24 px。这个掩码描述两路证据的一致性，没有 GT 标签。

1. `JointEvidenceEncoder` 在最深层空间图上按 MANO 投影双线性采样 21 个关节特征（映射到 `[-1,1]`、`align_corners=True`、border padding、FP32），再 `LayerNorm(Dv) → Linear(Dv→Da)`。采样发生在归一化之前。
2. 6 个角色 query（root + 五指）注入基线：root 加 6D 基线投影，每指加“该指 18D 与 root 6D 拼接”的 24D 投影。全手 21 位可靠度模式加到全部 query，各指另加本指 4 位模式的投影。
3. 歧义关节不提供 K/V；可靠度模式本身仍作为条件。
4. 默认 2 层掩码 RoPE 交叉注意（Da 维、8 heads）加 FFN，最后 LayerNorm，得到 root 与五指条件。
5. `PoseResidualFlow` 为 root 与五指各配一条条件 Flow：每条先把条件经 `LayerNorm → Linear` 映成每个残差块一份的视觉缩放量，每帧只计算一次，再跨样本轴 S 或目标轴 N 复用。速度网络在时间调制之外，对每个残差块的隐藏层再乘 `1 + 缩放量`。路径为 OT，先验是标准高斯；默认 2 个残差块、隐藏宽 256、时间编码 128 维，积分步数与方法由构建参数决定。

样本 0 从先验均值开始积分，其余 `S−1` 个样本从随机先验出发。root 使用独立的 6D Flow，五指共享一条 18D Flow 并分别积分。采样残差按关节排成 `(B,S,16,3,3)`，以 `pose_samples = residual @ mano_pose` 修正帧姿态，再用本帧的 β 和资产侧解码 `joint_samples_m`。

训练时目标残差为 `target @ mano_poseᵀ`，帧基线经 detach。目标残差在转为 6D 之前先转成旋转向量，对每个目标、关节和分量独立加入零均值高斯噪声，再转回旋转矩阵。配置 `target_rotvec_noise_std` 指定每个分量的标准差，默认 `0.05 rad`，设为 `0` 时关闭。开启噪声时，root Flow 使用全部 `N` 个独立扰动后的目标并按手平均速度 MSE。关闭时，数据集的 `N` 个 root 目标相同，root Flow 取第一个。手指 Flow 使用每指的全部 `N` 个目标。

| 追加输出 | 形状 | 语义 |
| --- | --- | --- |
| `joint_disagreement_px` | B×21 | 热图均值与 MANO 投影的距离，px |
| `joint_ambiguous` | B×21 | 歧义掩码 |
| `pose_samples` | B×S×16×3×3 | 完整姿态假设，MANO 布局 |
| `joint_samples_m` | B×S×21×3 | 用 Stage 1 β 解码的 root 对齐关节，m |
| `root_flow_loss` | B | 传入 `target_multi_pose` 时返回，每手对所用 root 目标平均后的速度 MSE |
| `finger_flow_loss` | B×5×N | 传入 `target_multi_pose` 时返回，每指、每目标一个速度 MSE |

| Pose sampler 损失 | 形式 | 权重 |
| --- | --- | ---: |
| root Flow | 每手所用 root 目标的平均速度 MSE | 0.5 |
| finger Flow | 五指分别对 N 个目标的速度 MSE | 0.5 |
| sample 0 姿态 | 与单一 GT `[root, local]` 的 16 关节测地误差，rad | 1.0 |
| sample 0 关节 | 与 GT 姿态在 Stage 1 β 下解码的参考比较，root 对齐，mm | 0.1 |
| sample 0 局部手指关节 | 与 GT 在单位 root、Stage 1 β 下解码的手指关节比较，21 点平均距离，mm | 0.1 |
| 最优样本关节 | 每手对 21 关节取均值后在 S 个样本中取最小，mm | 0.1 |
| 最优样本局部手指关节 | 每手对 21 关节取均值后在 S 个样本中按该误差取最小，mm | 0.1 |

各项都以 `hand_supervision_valid` 为掩码。训练比较的是同形状几何，参考关节用冻结的 Stage 1 β 解码。两个最优样本项分别按各自的逐手误差取最小，可能选中不同候选。

### MotionDecoder：因果记忆与旋转增量

- **角色投影**：取 `pose_queries` 的槽 0 与 6..10，即 root 和五个 root-relative 手指角色，线性投影到 Dm。时序分支不使用 local 手指角色。
- **因果记忆**有 K 个采样步槽，每槽 6 个角色 token。读取发生在写入当前步之前，以 `K·6` 个历史角色为 key 和 value。相对时间取 `arange(-K,0)` 的正弦编码，只加到 key 上，无效槽被屏蔽。默认使用 2 层 post-norm 多头注意与 FFN。训练配方可通过数据集隐藏较早的历史观测，网内依据观测掩码推进记忆。详见 [Motion 窗口契约](io-contracts.md#motion-训练窗口)。
- **状态推进**：真实步且观测到时压入证据 token 并置有效；真实步未观测时压入零 token 并置无效；padding 行完全保留状态。直接前驱的投影 token、root 旋转和观测有效位单独保存。
- **配对融合**：把 `current`、`previous` 与二者之差拼成 `3·Dm` 投影回 Dm，与记忆输出残差相加后 LayerNorm。6 个可学习预测 query 经默认 2 层注意读出配对特征，得到运动条件。
- **增量头**：root 头输出 6D，finger 头为五指共享、每指输出 3 关节×6D，拼成 15 关节；FP32 正交化转旋转矩阵。
- **尺度头**：root 与共享 finger 两个头读取 detach 后的运动条件，输出 $\sigma=\sqrt{\operatorname{softplus}(a)+10^{-6}}$，单位 rad。
- **相机系合成**：用状态更新前捕获的前驱 root 合成 `global_delta`，slot 0 存 `ΔQ`，slot 1..15 存 `Q_cur·ΔF·Q_prevᵀ`，其中 $Q_{cur}=\Delta Q\,Q_{prev}$。

`root_delta` 对应 $Q_tQ_{t-1}^{T}$，`finger_root_relative_delta` 对应 $F_tF_{t-1}^{T}$，$F$ 为 root 坐标系累计手指朝向。`pair_valid` 要求当前步和直接前驱都有观测，并满足调用方给定的连续性。

| Motion 输出 | chunk 形状 | 语义 |
| --- | --- | --- |
| `root_delta` | B×T×3×3 | 相机系 root 增量 |
| `finger_root_relative_delta` | B×T×15×3×3 | root 坐标系手指增量 |
| `global_delta` | B×T×16×3×3 | 用前驱 root 合成的相机系增量，MANO 顺序 |
| `root_delta_scale_rad` | B×T | root 相机系残差的角尺度 |
| `finger_global_delta_scale_rad` | B×T×5 | 每指共享于 3 关节的相机系增量残差尺度 |
| `pair_valid` | B×T | 有效入边 |

单步增量、关节重建与尺度 NLL 按终点位于 current 段的有效边归约。有效边要求网络 `pair_valid` 及两端的 GT 姿态监督有效。多边乘积同样要求终点位于 current 段，且链内每条边都有效，允许链起于 history。

| 项目 | 形式 | 权重 |
| --- | --- | ---: |
| rotation delta | 稳健化弦距离，尺度 0.1 rad；root 与 15 指节均值各半 | 1.0 |
| joint reconstruction | 预测增量左乘 GT 前驱分解姿态、以 current 段首个有效帧的 Stage 1 β（detach）解码后的 root 对齐关节误差，稳健惩罚尺度 0.01 m | 0.1 |
| multi-edge product | 2/4/8 条相邻增量按最新在左连乘，与 GT 两端相对旋转比较；对至少有一条有效乘积的跨度取均值 | $w_{multi}(p)$ |
| rotation scale | 相机系残差的分组 NLL $r^2/(2\sigma^2)+3\log\sigma$，root 与五指均值各半；残差与条件都 detach，梯度只达尺度头 | 1.0 |

$$
\mathcal L_{motion}=\mathcal L_{\delta}+0.1\mathcal L_{J}+w_{multi}(p)\,\mathcal L_{prod}+\mathcal L_{\sigma},\qquad
w_{multi}(p)=0.2\cdot\operatorname{clip}\Big(\frac{p-0.1}{0.1},0,1\Big).
$$

$w_{multi}(p)$ 为正式入口默认日程。$p$ 是已完成的优化器更新数占计划总更新数的比例，从 Motion 的学习率调度器读取。梯度累积期间与跳过更新时保留原进度。尺度 NLL 是对相机系增量残差的切空间高斯近似，取值可以为负。

## HeatmapTrans

空间分支用三层特征的热图 FPN 给出二维关节分布，深度分支给出整只手唯一的 root 深度，两者在反投影时汇合。

- **深度条件器**：一个可学习深度 query 自深至浅遍历所选层的 tokens。每层先 `Linear(Dv→Dz)` 投影，再过 `layers_per_level`（默认 1）块 `CrossRoPEAttentionBlock`（默认 8 heads、FFN 展开 4 倍）；query 位于 1×1 网格，key 保持 patch 网格。最后 LayerNorm，取出 query 向量作为 `depth_context`。
- **系数回归**：`LayerNorm(Dz) → Linear(Dz,128) → GELU → Linear(128,1)`，输出无量纲的对数深度系数，结果确定。
- **深度还原**：$A_{ref}$ 取 0.04 m²，$\gamma$ 取 4。

$$
z_{ref}=\frac{\sqrt{f_xf_yA_{ref}}}{\max(H,W)},\qquad
z=\operatorname{clip}\Big(z_{ref}\exp(c/\gamma),\,0.01,\,20\Big)\ \text{m}.
$$

$f_x,f_y$ 从裁剪内参 `proj_K` 的对角线读取。训练时先把米制 `root_depth` 限制在 `[0.01,20]` m，再编码为 $\gamma\log(z/z_{ref})$。

- **root 像素采样**：取自然序第 0 个关节的均值与协方差。`U=1` 时只返回均值；`U>1` 时其余位置按协方差采样，协方差先做特征值下限 `1e-6` 的处理并直接以 `V·diag(√λ)` 为因子，采样使用裁剪所在设备的 PyTorch RNG。
- **反投影**：每个像素位置经 `proj_K` 变成相机射线后乘以该帧的深度，得到 `(B,U,3)` 的相机系 root 平移；同一裁剪的 U 个平移共用一个深度，z 分量都等于 `pred_depth`。

| 输出 | 形状 | 语义 |
| --- | --- | --- |
| `pred_hm` | B×21×Ht×Wt | 原始热图响应 |
| `pred_hm_j2d` / `pred_hm_cov` / `pred_hm_cfd` | B×21×2 / B×21×2×2 / B×21 | 矩解码的均值、协方差与置信度，detach 的 FP32 |
| `pred_depth_coeff` | B×1 | 无量纲对数深度系数 |
| `pred_depth` | B×1 | 相机轴向深度，m |
| `wrist_uv_px` | B×U×2 | root 像素位置，第 0 个为均值 |
| `pred_trans` | B×U×3 | 相机系 root 平移，m |

| HeatmapTrans 损失 | 形式 | 权重 | 掩码 |
| --- | --- | ---: | --- |
| heatmap | 高斯目标的逐关节平方误差 | 0.01 | `joint_heatmap_valid` |
| depth_coefficient | 预测系数与目标系数之间的 Smooth L1 | 1.0 | `hand_supervision_valid` |

## 数值精度与随机性

6D 正交化、关节特征采样、残差与增量的矩阵合成和 Motion 损失的矩阵运算在 FP32 下进行并关闭 autocast；热图矩解码先把响应转成 FP32 再计算。Flow 的时间以 FP32 输入，正弦时间编码算完后才转换到时间 MLP 权重的 dtype，速度网络的线性层仍可运行在 AMP 下。

姿态 Flow 的先验是模型工厂创建的 CPU 标准高斯分布，不属于参数或 buffer，模型搬到其他设备后它仍留在 CPU。`S>1` 时其余初始状态用 CPU 上的 PyTorch RNG 抽取；`U>1` 时 root 像素用裁剪所在设备的 RNG 抽取。重复调用多样本推理会消耗随机数，样本 0 不受影响。
