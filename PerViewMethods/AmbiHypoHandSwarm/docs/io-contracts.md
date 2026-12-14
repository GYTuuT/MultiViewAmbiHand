# 输入输出契约

训练 batch、Motion 训练窗口与流式接口的字段契约。各网络机制见 [model.md](model.md)，推理调用方式与权重交接见 [inference.md](inference.md)。

## 单帧 batch 与推理

HeatmapTrans 的 `forward` 与 `predict_frame` 使用同一个单帧接口。PoseDynamics 的 `predict_frame` 始终执行 `FramePose`，`num_pose_samples>0` 时再执行 `PoseSampler`。`set_training_stage` 管理参数梯度和模块模式。两网的 `predict_frame` 保留 autograd，热图矩解码固定无梯度。推理时由调用方使用 `torch.inference_mode()` 或 `torch.no_grad()`。

| 字段 | batch 后形状 / 类型 | 消费方与必需条件 |
| --- | --- | --- |
| `image` | B×3×H×W，浮点 | 两网前向的 canonical-right RGB crop，值域 `[0,1]` |
| `proj_K` | B×3×3，浮点，px | HeatmapTrans 前向和深度目标编码使用，匹配裁剪的缩放和镜像 |
| `is_right` | B，bool | PoseDynamics 使用的归一化资产侧标记。前向取 `~is_right` 作为 `use_native_left_shapedirs`，GT 解码以 `is_right` 选择资产 |
| `root_rmt` / `hand_rmt` | B×1×3×3 / B×15×3×3，浮点 | PoseDynamics 三个阶段的损失与评估；GT 为相机系 root 与 MANO 参数序的父相对手指旋转，不作推理输入 |
| `hand_shape` | B×10，浮点 | Stage 1 的 shape 监督与参考解码、Pose sampler 评估的参考解码 |
| `hand_supervision_valid` | B，bool | 各阶段损失与评估的手级掩码 |
| `joint2d` | B×21×2，浮点 | 两处热图损失的目标中心，以及域内 2D 损失与指标 |
| `joint_heatmap_valid` | B×21，bool | 热图损失掩码；允许高斯中心落在 crop 外 |
| `joint_supervision_valid` | B×21，bool | 域内 2D 损失与指标的关节掩码 |
| `multi_rmt` | B×N×16×3×3，浮点 | Pose sampler 训练的 Flow 目标，由数据集提供；其他阶段不读取 |
| `root_depth` | B×1，浮点，m | canonical 相机轴向的 root 深度，供 HeatmapTrans 编码训练系数和评估深度 |
| `hand_trans` | B×3，浮点，m | canonical 相机系 root 位置，供 HeatmapTrans 评估 |

上表的必需性按实际消费者区分：只调用推理时，PoseDynamics 需要 `crop_rgb` 与形状基标记，HeatmapTrans 需要 `crop_rgb` 与 `proj_K`，都不需要 GT 字段；同时调用损失或指标时，再提供该阶段对应的监督字段。字段的产生、坐标与增强契约见[数据集访问分层](../../../data/docs/access-layering.md#模型单帧样本契约)。

`PoseDynamics.forward(crop_rgb, use_native_left_shapedirs, *, num_pose_samples=0, target_multi_pose=None, step_valid=None, observation_valid=None)` 是模型调用入口。两个时间掩码都为 `None` 时走单帧路径，Pose sampler 训练在这一路径上传入 `target_multi_pose` 并请求样本；两个掩码同时传入时走 Motion 窗口路径，此时必须保持 `num_pose_samples=0` 与 `target_multi_pose=None`，否则抛出 `ValueError`；只传其中一个掩码同样抛出 `ValueError`。

## Motion 训练窗口

Motion 阶段的 batch 由 `TemporalMixtureDataset` 给出历史与当前两组字段。训练 step 把它们沿时间轴拼接后交给 `forward`，从空状态处理整窗。下表中 C 为 current 长度，K 为历史行数，训练入口把 K 设为模型的记忆容量。

| 字段 | 形状 | 用途 |
| --- | --- | --- |
| `image` | B×C×3×H×W | 当前图像 |
| `history_image` | B×K×3×H×W | 历史图像；被隐藏的观测仍保留原图，由掩码限制使用 |
| `is_right` | B×C，bool | 当前手性标签；步入口取首帧的值作为整条轨迹的资产侧 |
| `ori_ind` | B×C，整数 | 源数据行；负值为 padding，当前的真实步与观测可用性都由其非负性构造 |
| `history_valid` | B×K，bool | 真实历史槽位，False 为左侧 padding |
| `history_observation_valid` | B×K，bool | 历史图像是否允许作为证据 |
| `history_pose_supervision_valid` | B×K，bool | 历史姿态端点的监督资格 |
| `history_root_rmt` / `history_hand_rmt` | B×K×1×3×3 / B×K×15×3×3 | 历史 GT，只用于损失与评估 |
| `root_rmt` / `hand_rmt` | B×C×1×3×3 / B×C×15×3×3 | 当前 GT |
| `hand_supervision_valid` | B×C，bool | 当前手级监督掩码 |

step 沿时间轴依次拼接 history 和 current。图像取 `history_image` 与 `image`，`step_valid` 取 `history_valid` 与 `ori_ind >= 0`，`observation_valid` 取 `history_observation_valid` 与 `ori_ind >= 0`。时序生产者为一条轨迹保留同一个资产侧，所以形状基标记取 `~is_right[:, 0]`。`ori_ind >= 0` 表示真实数据行，采样步顺序和间隔由时序数据集定义。详见[数据集时序块接口](../../../data/docs/temporal-chunks.md#张量契约与-padding)。

## 流式接口与 MotionMemory

`forward_chunk(crop_rgb, use_native_left_shapedirs, step_valid, observation_valid, *, state=None, continuity=None, num_pose_samples=0)` 返回 `(frames, edges, next_state)`。形状基标记、掩码及传入的状态与图像位于同一设备。跨 chunk 时每一行持续对应同一序列、视角和手身份，首次调用传 `state=None`。

| 参数 | 形状 | 语义 |
| --- | --- | --- |
| `crop_rgb` | B×T×3×H×W | 有序的手部裁剪，值域 `[0,1]` |
| `use_native_left_shapedirs` | B×T 或 B，bool | 形状基标记；B 形式沿时间广播 |
| `step_valid` | B×T，bool | True 推进该行的时间线；False 表示 padding，整行状态保留 |
| `observation_valid` | B×T，bool | 真实步未观测时占用一个无效槽，并使该步两侧的相邻边失效 |
| `state` | `MotionMemory` 或 None | 上一块返回的状态；新轨迹传 None |
| `continuity` | B×T，bool，可省略 | False 屏蔽到该步的入边；状态照常推进，None 不额外限制 |
| `num_pose_samples` | int | 同帧姿态假设数，默认 0 |

`frames` 为每个输入位置执行 `predict_frame` 并恢复 `T` 轴，例如 `mano_pose` 为 B×T×16×3×3，`pose_queries` 为 B×T×13×Dq。padding 和缺观测位置也返回帧张量，调用方按 `step_valid & observation_valid` 选择观测可用的帧。`edges` 包含分解增量、相机系增量、尺度和 `pair_valid`，字段形状见 [model.md](model.md#motiondecoder因果记忆与旋转增量)。`next_state` 为处理完整个 chunk 后的状态。

| 状态成员 | 形状 | 内容 |
| --- | --- | --- |
| `memory_tokens` | B×K×6×Dm | 按旧到新排列的历史证据 |
| `memory_valid` | B×K | 有效记忆槽 |
| `previous_tokens` | B×6×Dm | 直接前驱的投影 token，用于配对 |
| `previous_root_rotation` | B×3×3 | 前驱 root 旋转，仅用于相机系增量合成 |
| `previous_observation_valid` | B | 前驱观测可用性 |

每条入边连接当前步与前一个真实采样步，前驱可来自之前的 chunk。`pair_valid` 要求当前步真实且有观测、前驱有观测，并满足该步的 `continuity`（省略时视为 True）。从空状态开始时，每行首个真实步的入边无效。`continuity=False` 仅取消当前入边，当前步仍按真实步和观测掩码推进状态。切换序列、视角或手身份时以 `state=None` 开始新轨迹。消费 Motion 增量和尺度时使用 `pair_valid` 选边。
