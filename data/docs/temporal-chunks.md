# 读取时序块并核对帧顺序

一个 chunk 提供同一轨迹上最多 `K=memory_capacity` 帧历史和 `C=chunk_size` 帧当前目标。要确定模型究竟看到了什么，先看 `ori_ind` 和历史掩码，再用 `chunk_metadata` 找回图像、相机和手槽。窗口可以反向，历史始终沿本次遍历方向定义。

## 读取第一个窗口

从仓库根用项目 Python 运行。需要 Arctic packed H5、P1 val 清单与 RGB。构造会读取该 split 的身份和手部资格，示例只解码首个 chunk 的图像。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.Arctic.dataset_temporal import ArcticTemporalChunkDataset

source = ArcticTemporalChunkDataset(
    PROJECT_PATH_MANAGER.arctic.root,
    mode="val",
    protocol="p1",
    chunk_size=4,
    memory_capacity=2,
    num_hypotheses=1,
    ambihand_mode="none",
)
try:
    metadata = source.chunk_metadata(0)
    sample = source[0]
    print(metadata["current"]["annotation_indices"])
    print(sample["ori_ind"], sample["history_valid"])
    print(sample["image"].shape, sample["history_image"].shape)
finally:
    source.reader.close_h5_handle()
```

图像分别为 `(4,3,256,256)` 和 `(2,3,256,256)`。第一块从段首开始，历史两位均为假。`metadata["current"]["annotation_indices"]` 应与 `ori_ind` 去掉 `-1` 后一致。Arctic 先按选中手的官方有效位筛选，因此第一块的首行可以晚于同一划分的单帧第 0 行。

以本次核对的 P1 val 为例，单帧第 0 行映射到全局行 `1683451`，第一个时序块的真实行则为 `[1683577, 1683586, 1683595, 1683604]`。这些编号取决于本地标注和划分的排序，定位成员时请读取 `annotation_indices`。

## 从轨迹到尾块

帧适配器按序列、相机和手组织轨迹。[共享切段实现](../_base/temporal.py)保留 `sample_valid` 通过的行，只连接 `continuity_axis` 相差 1 的相邻项。每段从头以 `C` 为步长建立基础窗口。关闭时间增强、顺序遍历一次时，每个合格目标恰好出现一次。长度为 1 的段仍有姿态监督，但没有段内相邻运动。

假设连续源行 `[0,1,2,3,4]`、`C=4`、`K=2`、关闭时间增强时，布局如下。数字表示来源局部 frame 行，`P` 表示 padding。

| chunk | history | current | `history_valid` | current `ori_ind` |
| --- | --- | --- | --- | --- |
| 0 | `[P,P]` | `[0,1,2,3]` | `[False,False]` | `[a0,a1,a2,a3]` |
| 1 | `[2,3]` | `[4,P,P,P]` | `[True,True]` | `[a4,-1,-1,-1]` |

`ai` 是来源局部行 i 映射到的全局 annotation 行，未必等于 i。历史缩短只改变观测可用性掩码，不删除上述真实历史 GT。反向窗口按遍历方向构造同样的历史/current 关系。

若第 3 行被排除，且连续轴等于原行号，则剩下 `[0,1,2]` 和 `[4]` 两段。第 4 行仍是第二块的首个目标，但这次没有历史。若只是隐藏第 2、3 行的图像，第二块的 `history_valid` 仍为真，`history_observation_valid` 会变成全假。后者仍然可以有历史姿态监督。

## 张量契约与 padding

记 `C=chunk_size`、`K=memory_capacity`、`R=resolution`、`H=num_hypotheses`。shape 不含 batch 轴，旋转顺序与单帧 [样本契约](frame.md#模型单帧样本契约) 相同。

| 字段 | shape | dtype | 语义与 padding |
| --- | --- | --- | --- |
| `history_image` | `(K,3,R,R)` | float32 | RGB `[0,1]`。左补零，隐藏观测仍保留原图，由掩码限制使用 |
| `history_root_rmt` | `(K,1,3,3)` | float32 | 历史根旋转。左补单位旋转 |
| `history_hand_rmt` | `(K,15,3,3)` | float32 | 历史 MANO 参数序指节旋转。左补单位旋转 |
| `history_valid` | `(K,)` | bool | 来源中真实历史槽位为真，左侧 padding 为假。混合层还排除旋转非有限的槽位 |
| `history_pose_supervision_valid` | `(K,)` | bool | 历史姿态具备源手级资格且旋转有限，左侧 padding 为假 |
| `history_observation_valid` | `(K,)` | bool | 可见历史后缀为真，padding 与被隐藏前缀为假 |
| current 的十五个单帧基础键 | 各单帧 shape 前加 `(C,)` | 同单帧 | 单帧十六键去掉 `multi_depth`，尾部 padding。如 `multi_rmt (C,H,16,3,3)`、`root_depth (C,1)`、`joint_supervision_valid (C,21)`、`joint_heatmap_valid (C,21)` |
| `ori_ind` | `(C,)` | int64 | 对应 reader 的全局标注行。padding 为 `-1` |
| `chunk_idx` | `()` | int64 | 本来源基础布局的局部 chunk 索引，增强不改变该编号 |

真实 current 的手级、图内关节、高斯热图掩码沿用[单帧样本契约](frame.md#模型单帧样本契约)。current padding 的图像、shape、平移、深度、关节位置为零，旋转与 `proj_K` 为单位阵，`joint_supervision_valid`、`joint_heatmap_valid` 和 `hand_supervision_valid` 全为假，`image_size` 保留 `[R,R]`，`is_right` 沿用本 chunk 的侧别。混合层将所有 `root_depth` 钳制为至少 `1e-3`，包括 padding。Arctic/DexYCB 的 pose 模式另有 `joint_vis (C,5,4)` bool，padding 全假。`TemporalMixtureDataset` 默认输出表中的二十三键。

具备正式邻近场且提供时序入口的来源通过 `include_proximity_field=True` 启用。`proximity_thresholds_m` 默认 `(0.0, 0.025)` 米，沿用单帧的距离转换与逐图、逐手槽资格。启用后仅查询真实 current 行，输出 `interaction_proximity_field (C,778)` float32 和 `interaction_proximity_valid (C,)` bool。尾部 padding 的场填全零，有效位为 `False`。 [归一化和单帧契约](interaction-proximity.md)

`_read_window_frames` 按 history、current 顺序读取增强前观测，仅为 current 取得附加标注。`__getitem__` 以首个 current 为参考对整窗重放一次增强，随后分别组装两组张量。两者均保留来源的 MANO 参数序，root 在首位。

## 各来源如何判定相邻

`frame_indices` 回报来源身份，`continuity_axis` 用于切段。两者可能步长不同。先检查帧源是否已经按手筛选，再看时序适配器排除了哪些帧。`excluded_sample_indices` 只记录仍在帧源中却未进入时间段的行。详细几何和成员见[逐源契约](groundtruth-h5/README.md)。

| 来源 | 连续条件与时间含义 |
| --- | --- |
| Arctic | 图像号相邻且对应的 `frame_hand_valid` 有效。P2 的相机运动会进入 root 轨迹 |
| DexYCB、HO3Dv3-Mv | 同一序列和视角内源帧相邻，默认 30 FPS。官方 HO3Dv3 没有独立的 temporal 入口 |
| H2O3D | 使用对齐后的物理帧。训练手的源关节和姿态标志都须有效 |
| OakInk | SP2 按 `hand_0`、`hand_1` 分轨，使用原文件名帧号，槽位消失或缺帧会断段 |
| HanCo | 按原生帧号，拟合或验证筛选造成的缺口保留。背景不改变轨迹，默认 5 FPS |
| InterHand | single 与 interact 都统计序列内各视角的主导帧步，频数相同取较小者，其他步长断段。默认 FPS 为 `90 / 主导帧步`，无间隔时用 5，可显式覆盖。索引的多视角矩阵另用固定步长 6 |
| ReInterHand | 在 `frame_list_orig.txt` 找到源行，正常相隔六行为一步，默认 5 FPS，较大间隔断段 |
| HOT3D | 按可用的逐手 crop 相机筛选，原生帧号缺口断段。模型相机随裁剪重新瞄准 |
| OakInk2 | RGB 序号相邻、动捕帧号差不超过 8 且选中手有支持。按 30 FPS 选帧，按 `fid/120` 计算时间 |
| SHOW3D | 按场景固定相位，视频索引差 4 且实际时间差约 1/15 秒。即使索引符合，0.1 秒的间隔也会断段 |
| HRDexDB | 源视频帧号除以 2 构成连续轴，15 FPS。选中手失去原图支持会断段 |
| Contact4D | 选中手合格且源帧号相邻，默认按 20 FPS 计算 |
| EgoEMG | 段内帧号与 15 Hz 目标时钟连续，相机连续区间一致。元数据保留目标、相机、动捕三套 UTC 时间 |
| TACO | 同一手有原图支持，视频序号相邻，标称时间为序号除以 30 |
| SynGraspXL | 每台相机各有 11–30 帧，缺口断段。15 FPS 是可用 `fps` 覆盖的实验假定，[完整窗口示例](groundtruth-h5/SynGraspXL.md#正式数据使用示例)给出覆盖数 |
| WildValidation | 同片段、相机和手侧，按处理帧号与手有效位切段，间隔使用实际源时间差 |

## 时间增强怎样改变观测

以下选项默认关闭，只对训练生效。`coverage`、`segment_chunk_indices()` 和 `chunk_start` 描述增强前的基础布局。窗口增强保留每块真实 current 数量，可以让相邻块重复选中某些帧。`reset_memory` 在段首或启用了时间增强时为真。需要连续传递记忆的在线评估应使用未增强的段内顺序。

1. `reverse_probability` 决定方向，反向从基础窗口末帧起算。`window_shift_radius` 限制起点沿源位置可移动的范围。
2. `stride_probability` 触发降采样。目标帧率在下限与源帧率之间均匀采样。下限先取 `min(stride_min_fps, source_fps)`，再按可用跨度抬高，保证全部真实目标能放入本段。根据取整后的跨度收紧起点范围，从余下的整数位置选 `window_start`。
3. 对 `j` 从 `-K` 到真实 current 数减一，取 `anchor + direction * floor(j * source_fps / target_fps + 0.5)`。例如 30 FPS 降到 15 FPS，起点为 6，正向两帧历史为 `[2,4]`，当前从 `[6,8,…]` 开始。越界历史丢弃，图像不插值。
4. `history_shortening_probability` 命中且有 `n` 个真实历史槽时，从 0 到 `n-1` 均匀选保留的后缀长度，只隐藏前缀观测。`history_observation_count` 报告可用数量。

`frame_intervals_s` 覆盖真实 history 与 current 拼接后的相邻间隔。共享实现使用位置差的绝对值除以源 FPS，带有独立时间表的适配器可重算。`effective_fps` 是间隔数除以总秒数，无间隔时为 `None`。由于取整或时间不均匀，它可能与 `target_fps` 不同。

图像变换、手指候选和窗口选择使用不同的随机流，分别以 0、1、2 加入 `SeedSequence([seed, epoch, stream, chunk_idx])`。训练时指定 `augmentation_seed` 并逐轮 `set_epoch` 可回放。未指定时，时间流在分发 worker 前记录 `torch.initial_seed()`，其他训练流在取样时读取它。评估时关闭时间增强，其他流固定 epoch 为 0，缺省种子为 0。

## 索引域与元数据调用

| 索引域 | 消费接口 | 含义 |
| --- | --- | --- |
| 来源局部 frame 行 | `source.sample_metadata(rows)` | 普通来源的局部 sample 行，OakInk 为单手展开后的 pseudo 行。可含被排除行 |
| 全局 annotation 行 | `source.reader.read_ground_truth(annotation_idx)` | 原生 H5 图像行。OakInk 仍需 `hand_names` 区分同图像槽位 |
| 来源局部 chunk 行 | `source[i]`、`source.chunk_metadata(i)` | 基础布局编号。返回的 `chunk_idx` 属于此域 |
| 拼接后的基础 chunk 行 | `mixture.chunk_metadata(i)` | 按 `cumulative_sizes` 定位来源，附带 `dataset_idx`/`dataset_name` |
| 训练访问行 | train `mixture[i]` | 先经本 epoch 访问表映射到拼接基础 chunk。其范围为访问预算 |
| 拼接后的 frame 行 | `mixture.sample_metadata(rows)` | 使用 `cumulative_sample_sizes`，与 chunk 边界不是同一张表 |

训练时 `mixture.chunk_metadata(i)` 不会应用训练访问表，因此不能用 `mixture[i]` 的访问编号直接查询其元数据。返回样本中的局部 `chunk_idx` 也不能单独跨来源定位。来源级检查应调用同一个 `source[i]` 与 `source.chunk_metadata(i)`。测试混合没有访问表，访问行与拼接基础 chunk 行一致。混合 `sample_metadata` 按来源顺序分组返回，调用者应以返回的身份字段对齐，不能假定它保留跨来源输入的交错顺序。

[混合训练](mixtures.md)解释访问预算和分支种子。[时序与混合测试](../../tests/docs/data/README.md#推荐运行)使用合成输入检查切段、掩码和回放。
