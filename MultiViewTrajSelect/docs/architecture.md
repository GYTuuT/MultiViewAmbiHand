# 一条轨迹从哪里来，到哪里去

`MultiViewTrajSelect` 处理已经对齐的单手观测。调用方知道哪一帧、哪台相机、哪只手对应哪份数据，选择器知道怎样比较假设并在时间上连接选择结果。两者通过[输入与结果类型](data-contracts.md)交换 CPU 张量，因此调用者可以使用文件、实时采集或合成数据。

## 沿工作台的离线调用追踪一帧

[MultiViewWebStudio 的 `selection.py`](../../MultiViewWebStudio/backend/inference/selection.py) 展示了一次完整接入。下面的分段阈值和掩码构造属于这个调用方，其他调用方可按自己的采集条件作决定。

1. `select` 从采集记录读取相机顺序、标定和时间，沿时间轴展开静态相机。相邻时刻相差超过 `max(0.3, 2.5 / rate)` 秒时开始新段。它复用一个 `HandModel`，左右手分别调用选择器。
2. `_hand_inputs` 在同一手侧读取热图和假设，借助 [`scorer_affine`](../../MultiViewWebStudio/backend/inference/crop.py) 把裁剪变换转换为评分使用的热图仿射。有效裁剪且整手置信度之和为正的视角提供空间证据，另用 root 置信度为正的有效裁剪做[三角化](root-triangulation.md)。这解释了为什么某个视角能参与整手评分，却不能提供二维 root。
3. 调用方把同一个三维测量转回各相机，保留原始观测和质量，去掉跨段的 Motion 授权。`_motion_at` 按边掩码提取增量。至此 `MultiviewTrackInputs` 已经具备选择所需的全部数据和读取接口。
4. [`select_offline_track`](../select_offline.py) 估计手形和 root 平移，构建候选与 Motion 边，先选整手再选五指，最后平滑组合姿态。它返回完整时间轴，具体阶段见[离线选择](temporal-offline.md)。
5. `_hand_result` 联合检查姿态、root 和手形，在可用行解码 21 个三维关节并投影到各相机。工作台分别保存测量、滤波结果和路径索引。例如，`root_observed` 反映三角化是否成功，`root_valid` 还可能来自插值或预测。写入 HDF5 由工作台完成。

## 哪些决定会让时间轴断开

设同一段有连续三行。第 1 行少一个空间视角和第 1 行没有 Motion 入边，造成的缺失不同。以下假设原本有两个视角，root 始终有效，除表中变化外其余观测正常。

| 变化 | 候选和路径 | 对时间滤波的影响 |
| --- | --- | --- |
| `observation_valid[1]` 只剩一个真值 | 第 1 行无候选，无法连接 `0→1` 或 `1→2`。剩余视角仍可提供手形 | root 仍有测量，姿态有一个缺口，能否恢复取决于时距和方法 |
| 仅 `pair_valid[1]` 全为假 | 三行都有候选，第 1 行另起路径，仍可连接 `1→2` | 三行都有姿态观测，滤波可跨过断边 |
| 从第 1 行起换 `root_segment_id` | 禁止 `0→1`，第 1 行可独立建候选 | root 和姿态从新段起算。多视角仍沿用同一只手的标定 |
| 第 1 行 root 质量为 0 | 若滤波补出平移，仍可建候选。关闭 root 滤波时该行无候选 | root 测量缺失，姿态是否缺失还取决于候选 |

因此输入的物理段号、`root_estimate.segment_ids` 和 `anchor_choice.segment_id` 各有含义。定位一处断点时，先查对应行与前一行的身份和时间，再看 root 是否可用、空间视角数是否足够，最后查是否有入边。单视角还要查[源相机预测根](single-view.md)。

## 在哪里改变行为

| 要改变的行为 | 负责的位置 | 影响范围 |
| --- | --- | --- |
| 对齐采集记录、选择相机、授权来源、存储或评估 | 各自的调用方 | 影响传入的观测，包内不解析基准条件、Custom 记录或 HDF5 |
| 何时读取、提交和释放 | [离线](../select_offline.py)、[在线](../select_online.py)、[单视角](../select_single_view.py) | 整轨函数每次从输入开始。在线实例拥有待发布行、两级路径、手形和滤波状态 |
| 哪些观测参与选择 | [steps](../steps/) 中的 [candidate_pool](../steps/candidate_pool.py)、[motion_edges](../steps/motion_edges.py) 和 [hand_paths](../steps/hand_paths.py) | 将空间观测组成候选池，将增量组成边，将路径组合成局部姿态。手形、平移和旋转各有独立估计步骤 |
| 分数与路径如何计算 | [ops](../ops/) 中的几何、采样、投影、[Motion](../ops/motion/) 和[求解器](../ops/path_solvers/) | 算子可调用同层算子与共享库。原始转移张量和 K-best 属于求解器接口，轨迹入口只发布一组最优选择 |
| 如何解释每个输出行 | [results.py](../results.py) 和在线 `_emit_frames` | 整轨和在线共享 `RowSelection`，在线额外记录实际发布时机 |

### 设备与资源

[HandModel](../ops/mano.py) 持有双侧 MANO 层，按手侧缓存 CPU 中性网格度量。候选解码、投影和 Motion 候选对评分可在指定设备上执行，候选池、路径求解和返回值在 CPU。使用 CUDA 仍需为完整候选池和路径诊断预留主机内存。在线入口分别管理投影快照、等待中的候选和最近 Motion 端点，释放时机见[在线状态](temporal-online.md)。

### 与基准实现的关系

[MultiViewOpt 的 pipeline](../../MultiViewOpt/docs/pipeline/shared-algorithms.md) 有独立入口。[轨迹对拍](../../tests/MultiViewTrajSelect/test_tracks.py) 用它作参照，比较指定输入和参数下的候选、路径、滤波与发布时间。修改独立选择器不会自动改变基准执行流程。对拍覆盖的条件和误差标准见[测试指南](../../tests/docs/MultiViewTrajSelect/README.md)。
