# 装配轨迹观测与读取结果

一次选择处理一只物理手。调用方负责同步视频帧、关联手的身份、把各来源排到同一条时间轴上，并决定每项观测是否可用。[输入类型](../inputs.py)记录这些决定，构造对象时不会逐项验证相机身份、单位、手性或段号。即使张量形状完全匹配，两台相机互换也会让投影和旋转增量用错外参。

## 空间观测

`T` 是输入行数，`V` 是固定顺序的物理相机数，`S` 是每个视角的假设数。下表的 `…` 在整轨调用中代表 `T`，在在线单行中省去。单视角仍保留 `V=1`。传入 CPU 张量，浮点空间字段会转为选择器的 `torch.float32` 或 `torch.float64`，热图、掩码、索引和采集时钟各自保留专用类型。

| 字段 | 形状 | 填写依据 |
| --- | --- | --- |
| `camera_parameters` | `(...,V,3,3)` 或 `(...,V,6)` | 针孔内参矩阵或 Double Sphere 的 `(fx,fy,cx,cy,xi,alpha)`，与 `projection_model` 匹配 |
| `camera_to_reference` | `(...,V,4,4)` | 相机系到行参考系，平移单位为米。静态标定也要展开到每个输入行 |
| `image_to_heatmap` | `(...,V,2,3)` | 原图像素到连续热图坐标的仿射，包含裁剪和缩放，评分域为 `[0,W] × [0,H]` |
| `joint_heatmaps_u8` | `(...,V,21,H,W)` | `uint8`，按 MANO 自然关节顺序，评分前除以 255 |
| `joint_heatmap_confidence` | `(...,V,21)` | 与热图同序的非负关节权重，按每个相机的整手权重和归一化 |
| `is_right` | `(...,V)` | 布尔值，右手为真，同一物理手在各授权视角中手性一致 |
| `mano_pose_samples` | `(...,V,S,16,4)` | 单位 `wxyz` 四元数，第 0 槽为相机系全局 root 朝向，其余为父关节局部旋转 |
| `mano_betas` | `(...,V,10)` | 各相机的手形观测，按运行模式汇成共享手形 |
| `observation_valid` | `(...,V)` | 布尔值，决定哪些视角可用于手形、候选和投影评分 |

设外参的旋转和平移为 `A,b`。列向量按 `p_ref = A @ p_cam + b` 变换，行存储的点按 `P_ref = P_cam @ A.T + b` 变换。root 朝向左乘 `A`，父关节局部旋转保持不变。滤波启用时，同一段必须有固定参考系，相机可以在其中运动。

### 两套手指顺序

[MANO 关节](../../common/kinematics/mano/model.py)按拇指到小指排列，[旋转和路径](../steps/hand_paths.py)沿用 MANO 参数顺序。两套索引都从 0 开始。每指 4 个几何点包含指尖，只有 3 个旋转参数。

| 手指 | `finger_choices` 索引 | 含 root 的 16 个旋转槽 | 21 个热图通道 |
| --- | --- | --- | --- |
| 食指 | 0 | 1–3 | 5–8 |
| 中指 | 1 | 4–6 | 9–12 |
| 小指 | 2 | 7–9 | 17–20 |
| 无名指 | 3 | 10–12 | 13–16 |
| 拇指 | 4 | 13–15 | 1–4 |

`root_relative_delta` 和单视角 `finger_estimate` 省去 root 槽，表中的旋转索引相应减一。它们使用从指根沿运动链累乘的旋转，转换关系见[旋转因子](shared-algorithms.md#旋转因子)。

## 各入口的根、时间和 Motion

整轨的 `seconds (T,)` 使用原生采集秒，类型为 `float64`。每个连续段内时间递增。用非负整数标记有效连续段，给每段一个独立编号。例如，三个先后分离的时间段用 `0,0,1,1,2,2`。重复使用 `0,0,1,1,0,0` 会让按段号收集行的离线滤波将首尾两段放到一起，单视角手形拟合也会混用两段观测。整轨中的负段号会被部分滤波步骤排除，无法统一代替各项可用性掩码。

| 入口 | root 平移与可用性 | 时间和连续段 |
| --- | --- | --- |
| [MultiviewTrackInputs](temporal-offline.md) | `root_translation_camera (T,V,3)` 是同一测量在各相机的米制表达，`root_observation_quality (T,)` 为 `[0,1]` 内的质量，缺测填 0 | `seconds`、`root_segment_ids (T,)`。段号切换隔开路径和滤波，手形仍按整轨拟合 |
| [OnlineRowInputs](temporal-online.md) | `root_reference (3,)` 已在参考系中，单位米，`root_observation_quality` 为同一质量定义的标量张量 | `seconds` 为递增的 Python `float`，`root_segment_id` 为 `int`。换物理手时重置实例 |
| [SingleViewTrackInputs](single-view.md) | `root_translation_camera (T,1,3)` 为源相机预测值，单位米，`root_available (T,)` 独立标明可用性。外参填单位阵 | `seconds`、`identity_segment_ids (T,)`。手形、路径和五指滤波均受身份段约束 |

**离线多视角始终用物理相机 0 的表达恢复参考系 root。** 即使 `observation_valid[t,0]` 为假，只要该行质量为正，仍要提供相机 0 的正确平移和外参。可从[同一个参考系测量生成各相机表达](root-triangulation.md#把测量交给选择器)。

两个多视角入口还接受可选 `pose_measurement_variance`，离线为 `(T,16)`，在线为 `(16,)`。顺序是全局 root 和 15 个累计相对旋转，单位为全角方差 rad²。UKF 使用该值覆盖 `pose_measurement_noise`（默认 `1e-3`），Gaussian 不用它计算权重。

### Motion 来源顺序

`pair_valid[t,v]` 表示相机 `v` 可提供从第 `t-1` 行到第 `t` 行的增量。整轨掩码为 `(T,V)`，在线只传当前行 `(V,)`，首行无入边。所有空间字段都保留固定的 `V` 轴。只有多视角的 Motion 数据按该边授权来源压缩。

例如，三台相机按 A、B、C 排列。某行 `observation_valid=[False,True,True]`，`pair_valid=[True,False,True]`。候选用 B、C，Motion 用 A、C。若把 B、C 的增量交给选择器，形状正确，第一条增量却会被当成来自 A，并用 A 在前后两行的外参转换。

| 入口 | [读取时机](../steps/motion_edges.py) | `MotionDeltaSamples.root_delta` 和 `root_relative_delta` |
| --- | --- | --- |
| 多视角离线 | `read_motion_deltas(t)` 接收 Python 整数。从第 1 行起，只要有授权来源就读取，之后才筛掉跨段或缺候选的连接 | `(E,1,4)` 和 `(E,1,15,4)`，`E` 个来源按 `pair_valid[t]` 为真的物理索引递增排列 |
| 多视角在线 | `motion_deltas` 随行传入，无入边时传 `None` | 与多视角离线的单条边相同 |
| 单视角 | `read_motion_deltas(rows)` 接收递增的 CPU 行索引张量，只请求同身份、两端有候选且授权的边 | `(B,1,1,4)` 和 `(B,1,1,15,4)`，`B` 是请求行数，其后依次保留相机轴和样本轴 |

两种增量均为左乘的单位 `wxyz` 四元数。root 增量在源相机系中，手指增量在累计 root-relative 空间中。手指无需转换相机系，root 需要[边两端的相机旋转](shared-algorithms.md#从多路运动得到一条边)。`motion_weight=0` 只把连接的得分贡献置零，已授权的边仍可能触发读取。

## 结果

两个整轨入口返回 [TrackResult](../results.py)。`rows[t]` 与输入行一一对应，`mano_pose_reference (T,16,4)` 存最终姿态，`mano_betas (T,10)` 存手形，缺失的手形为 NaN。在线返回逐行的 `RowSelection` 列表。`row_index` 标识原始行，`release_row_index` 标识发布时已读到的最新行，整轨统一为 `T-1`。

### 哪些行可以重建三维手

多视角重建需要三项同时可用。以下代码接续 [README 示例](../README.md#运行一条三帧轨迹)，与[工作台的 `_hand_result`](../../MultiViewWebStudio/backend/inference/selection.py) 使用相同判据。

```python
pose_valid = torch.tensor([row.pose_valid for row in track.rows])
usable = pose_valid & track.root_estimate.valid & track.mano_betas.isfinite().all(dim=-1)
poses = track.mano_pose_reference[usable]
roots_m = track.root_estimate.position[usable]
betas = track.mano_betas[usable]
```

示例三行均可重建。第 1 行缺候选，`anchor_root_translation_reference` 为 NaN，但 `root_estimate.position` 仍有有效的参考系平移。在线按每行的 `pose_valid`、`root_estimate.valid` 和 `shape_estimate.beta` 做对应检查，无姿态估计时 `mano_pose_reference` 是空张量。单视角没有 `root_estimate`，使用有效行的 `anchor_root_translation_reference` 和手形，`finger_estimate.valid` 单独成立时仍不能重建整手。

### 追查某行为什么被选中

| 要查的内容 | 读取位置与含义 |
| --- | --- |
| 候选是否存在 | `row.candidate_available` 对应 `row.candidates is not None`。缺候选时原始姿态和 anchor 平移为 NaN，候选索引和路径段号为 `-1` |
| 哪个候选贡献了哪个部位 | `anchor_choice.candidate_index` 给出 root 来源，`finger_choices` 分别给出五指来源。`raw_mano_pose_reference` 是组合后的局部姿态，`mano_pose_reference` 是滤波后的局部姿态 |
| 候选池中有什么 | [ScoredPosePool](../steps/candidate_pool.py) 包含 `mano_pose_reference (C,16,4)`、`root_translation_reference (C,3)`、`shape_beta (10,)`、`motion_factors (C,16,3,3)` 和 `projection_score (C,)`。索引只在当前行重采样后的 `C` 个候选中有效 |
| 路径从哪里断开 | `track.path.anchor_path` 与 `finger_paths` 分别保存[逐行路径诊断](../ops/path_solvers/paths.py)。段首前驱为 `-1`、入边分为 0。`motion_score` 是所选边的未加权分，不能只用零分判定断边。多视角不保留逐来源分数 |
| 缺失值如何恢复 | `root_estimate`、`pose_estimate` 和 `finger_estimate` 各自有 `valid` 和 `source`。平移与旋转使用[不同的来源编码](temporal-offline.md#读懂滤波诊断)，旋转诊断中的四元数是累计因子，不能直接当作 MANO 局部姿态 |
