# 评估指标

四个阶段的每轮评估指标、归约方式与口径边界。网络输出与损失形式见 [model.md](model.md)，训练入口与运行目录见 [training.md](training.md)。

## 评估入口与归约

阶段评估由训练入口的 `EvaluationPhase` 执行，默认每轮一次。runner 切换到 `model.eval()` 后，在 `torch.inference_mode()` 下用对应测试混合数据集调用阶段评估 step。DDP 模式下先广播模型 buffer，然后各 rank 评估各自的数据分片。

`SourceLabeledTestMixture` 为测试样本附加 `dataset_name`。`split_evaluation_step_by_source` 将 batch 按来源拆分，每个来源分别调用评估 batch function。

- `<来源>/<指标>` 为逐来源结果。默认正式配方覆盖 `Arctic-p1`、`Arctic-p2`、`DexYCB`、`HO3Dv3-Mv`、`OakInk`、`WildValidation-right` 和 `WildValidation-left`。实际来源随所选测试配方及帧配方的 `test_source_names` 而定。
- 不带前缀的汇总默认覆盖前五个正式来源。WildValidation 使用伪标注，只贡献各自的前缀指标。

评估 step 返回 `MetricContribution(total, count)`。runner 跨 batch 和 rank 分别累加误差总量与有效计数，再计算 `total / count`。整体与逐来源均使用各自的有效计数，计数为零的指标省略。各指标的计数单位见下表。

## HeatmapTrans

评估 step 调用 `predict_frame(image, proj_K, num_wrist_samples=1)`，只评估确定性的 sample 0。

| 键 | 单位 | 含义与计数 |
| --- | --- | --- |
| `joint2d_epe_px` | px | `pred_hm_j2d` 与 `joint2d` 的逐关节 L2；掩码为 `joint_supervision_valid`，计数为有效关节。热图均值可落在裁剪外，只有数据集标为域内的关节参与。 |
| `root_depth_mae_mm` | mm | `pred_depth` 与 `root_depth` 的绝对误差；掩码为 `hand_supervision_valid`，计数为有效手。 |
| `root_position_epe_mm` | mm | sample 0 的 `pred_trans[:, 0]` 与 `hand_trans` 的 L2；掩码为 `hand_supervision_valid`，计数为有效手。 |

`pred_hm_j2d` 使用热图矩解码的均值。深度评估以 mm 报告绝对误差，训练使用无量纲对数深度系数的 Smooth L1。上述深度和位置指标均来自 `U=1` 的确定性前向。

## PoseDynamics Stage 1

评估 step 调用 `predict_frame(image, ~is_right)`，不运行 sampler 或 motion。GT 参考由 `root_rmt`、`hand_rmt` 与 `hand_shape` 经双侧 MANO 解码得到。

| 键 | 单位 | 含义与计数 |
| --- | --- | --- |
| `ra_mpjpe_mm` | mm | local 分支 `mano_joints_m` 与 GT 关节的 root 对齐 MPJPE：两边自然序 root 平移到原点后求逐关节距离，按手取 21 点均值；计数为有效手。 |
| `pa_mpjpe_mm` | mm | local 分支与 GT 的相似对齐 MPJPE：Procrustes 对齐包含旋转、尺度与平移，按手取 21 点均值；计数为有效手。 |
| `global_ra_mpjpe_mm` | mm | global 分支（`global_pose` 转 local 后解码）的 root 对齐 MPJPE；计数为有效手。 |
| `global_pa_mpjpe_mm` | mm | global 分支的相似对齐 MPJPE；计数为有效手。 |
| `reprojection_epe_px` | px | `mano_uv_px` 与 `joint2d` 的逐关节 L2，来自 FramePose 的弱相机投影；掩码为 `joint_supervision_valid`，计数为有效关节。 |

RA 只移除 root 平移；PA 额外允许旋转与尺度，因此同一预测的 PA-MPJPE 通常低于 RA-MPJPE，两者不能互相替代。评估不报告旋转、shape 或热图损失项，这些只在训练日志中。

## Pose sampler

评估 step 以 `num_pose_samples=S` 调用，正式入口传入 `S=30`。GT 参考由 GT MANO 姿态与数据集 `hand_shape` 解码。每次评估 step 调用在 `torch.random.fork_rng(devices=[])` 内将 CPU 先验种子设为 0，前向结束后恢复原 CPU RNG 状态。正式配方按来源拆分 batch 后调用该 step。

| 键 | 单位 | 含义与计数 |
| --- | --- | --- |
| `stage1_ra_mpjpe_mm` | mm | 冻结 Stage 1 的确定性 `mano_joints_m` 与 GT 关节的 root 对齐误差，按手取 21 点均值；计数为有效手。 |
| `sample0_ra_mpjpe_mm` | mm | Flow 从先验均值积分得到的 sample 0 的 root 对齐误差，按手取 21 点均值；计数为有效手。 |
| `oracle_at_{S}_ra_mpjpe_mm` | mm | 每个样本先按手取 21 点均值，再在包含 sample 0 的 S 个样本中取最小。`{S}` 为实际候选数，正式键为 `oracle_at_30_ra_mpjpe_mm`。计数为有效手。 |

sample 0 从先验均值积分，其余 `S−1` 个样本从随机先验出发。固定种子可在相同的 rank 分片、batch 组成及顺序下复现先验抽样。

训练损失比较同形状几何：GT 参考用预测的 Stage 1 β 解码。评估参考使用数据集 `hand_shape`，因此 sample 0 与 Oracle 的误差包含 shape 预测误差，不能与训练 loss 直接比较。Oracle@S 用 GT 选择每手最优样本，衡量候选覆盖能力，不是无 GT 的实际选择精度。

## Motion

评估 step 把 `history_image` 与 `image` 沿时间轴拼接，以空状态调用模型，只评估 current 段中有效入边。有效入边要求网络 `pair_valid` 与 GT 两端姿态监督同时有效：

- GT 步骤有效性为 `history_pose_supervision_valid` 拼接 `hand_supervision_valid & (ori_ind >= 0)`；相邻两帧都有效才构成一条边。
- `current_start = max(1, history_frames)` 是评估起始索引。存在 history 且接缝两端有效时，第一条可评分边从 history 末步进入 current 首步。无 history 时最早评分 current 第二步的入边。
- 每个窗口独立从空状态开始，单步关节重建以 GT 前驱为锚点。

| 键 | 单位 | 含义与计数 |
| --- | --- | --- |
| `root_delta_error_deg` | deg | 预测 `root_delta` 与 GT 相机系增量 `Q_t Q_{t-1}^T` 的测地角误差；计数为有效入边。 |
| `finger_root_relative_delta_error_deg` | deg | 预测 `finger_root_relative_delta` 与 GT `F_t F_{t-1}^T` 的测地角误差，先对 15 个指节取均值；计数为有效入边。 |
| `reconstruction_ra_mpjpe_mm` | mm | 预测增量左乘 GT 前驱分解姿态后转 local。重建与当前 GT 都用该窗口首个有效 current 帧的 Stage 1 β 及同一资产侧解码。root 对齐后取 21 点平均误差，计数为有效入边。 |

重建锚定 GT 前驱，衡量单步增量与同形状几何的一致性，不等同于用 Stage 1 初值滚动整段序列。评估不报告尺度 NLL、分组尺度或 2/4/8 步乘积；这些只出现在训练损失中。

## 训练日志中的损失项

训练 batch function 通过 `TrainingBatchOutput.metrics` 报告各项未加权误差，它们不参与反传；总损失按 [training.md](training.md) 的权重组合。掩码为空时 `masked_mean_loss` 保留可微的零值，计数为零的指标不会出现在日志中。

| 阶段 | 指标键 |
| --- | --- |
| HeatmapTrans | `heatmap`、`depth_coefficient` |
| Pose Stage 1 | `heatmap`、`root_rotation_rad`、`finger_local_rotation_rad`、`finger_root_relative_rotation_rad`、`shape_l1`、`mano_root_aligned_joints_mm`、`local_finger_joints_mm`、`weak_projection_epe_px` |
| Pose sampler | `root_flow`、`finger_flow`、`sample0_rotation_rad`、`sample0_ra_mpjpe_mm`、`sample0_local_finger_joints_mm`、`best_sample_ra_mpjpe_mm`、`best_sample_local_finger_joints_mm` |
| Motion | `rotation_delta`、`joint_reconstruction`、`rotation_scale_nll`、`multi_edge_product_2`、`multi_edge_product_4`、`multi_edge_product_8` |

`local_finger_joints_mm` 对每只手先取单位 root 和 GT β 下的 21 点平均距离，再按有效手聚合，计数为有效手数。

`sample0_local_finger_joints_mm` 与 `best_sample_local_finger_joints_mm` 用同样的单位 root 口径和冻结 Stage 1 β 解码采样姿态，按手取 21 点平均距离后聚合，计数为有效手数。前者取 sample 0，后者在每个样本上先算出该误差再取最小。

`rotation_scale_nll` 是切空间高斯近似的负对数似然，取值可以为负。残差与条件都经 detach，梯度只到尺度头。`multi_edge_product_<span>` 按有效乘积计数，乘积权重控制其在总损失中的系数。权重为零时，符合条件的乘积仍可计入对应指标。

## 口径边界

- RA 与 PA 的对齐自由度不同；比较不同方法时需要保持同一对齐口径。
- Oracle@S 使用 GT 从完整候选集中选最佳样本，只说明候选覆盖能力；实际部署若没有 GT 选择，应另报既定选择规则下的结果。
- HeatmapTrans 每帧回归一个深度，阶段评估只取均值像素对应的 root 位置。热图协方差、置信度与触边恢复由数值测试覆盖。
- WildValidation 是伪标注验证集，只用于带来源前缀的观察，不进入不带前缀的正式汇总。
- Motion 的评估是 GT 前驱锚定的单步重建与增量误差，不评估长序列累积漂移，也不是 Stage 1 加 Motion 的端到端轨迹指标。
- 以上指标只描述单帧或单窗口的观测质量。多视角最终结果需要 `MultiViewOpt/` 的独立装配、选择与数据集评估协议，本包的评估不构成多视角收益证据。
