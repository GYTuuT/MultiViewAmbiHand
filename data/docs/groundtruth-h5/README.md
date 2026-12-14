# 按数据源查真值 H5

每个专页解释一张图如何对应到手、相机、物体和时间。若只需判断能否训练或评估，先查[数据集与划分](../datasets.md)。准备源文件和选择构建脚本见[构建指南](../building.md#按来源准备输入)。

| 需要核对的差异 | 对应专页 |
| --- | --- |
| 多视角协议、成对标注与筛选 | [Arctic 的图像偏移和 P2 校正](Arctic.md) · [DexYCB 的相机与多物体](DexYCB.md) · [HanCo 的双背景](HanCo.md) |
| 相同图像的标注范围 | [HO3Dv3 官方划分](HO3Dv3.md) · [HO3Dv3-Mv 五视角](HO3Dv3_Mv.md) · [H2O3D 的 root 与框](H2O3D.md) |
| 手槽与相机 | [OakInk 的图像内手槽](OakInk.md) · [OakInk2 的移动相机](OakInk2.md) · [HOT3D 的两类相机](HOT3D.md) |
| 双手和时序身份 | [InterHand 的两份文件](InterHand.md) · [ReInterHand 的采集与分段](ReInterHand.md) · [EgoEMG 的三套时钟](EgoEMG.md) |
| 多视角手物几何 | [TACO 的 tool 与 target](TACO.md) · [SHOW3D 的姿态与网格资格](SHOW3D.md) · [HRDexDB 的视频帧与标注帧](HRDexDB.md) · [Contact4D 的鱼眼裁剪](Contact4D.md) |
| 合成图像和相机身份 | [SynGraspXL 的路径索引](SynGraspXL.md) |

## 先找到图像，再解包

1. 查完整图像键。常规文件用 `metadata/frame_names` 的全局行找图，`metadata/frame_indexmap` 以 `int64 (N,3)` 保存序列索引、视角索引和帧号。相机表可能叫 `view_names` 或 `serial_names`。SynGraspXL 从 H5 内的 JPEG 键建立内存表。行号只在对应文件内有效。
2. 查成员。外部清单一行一个完整键，决定视图顺序。没有清单的来源从准备好的集合开始，再按需过滤。`select` 之后用[局部行映射](../access-layering.md)回到原文件。`N` 是图像数，一张图可以派生多个单手样本。
3. 查手槽和资格。`hand` 通常表示单只手，`hand_left` 和 `hand_right` 按原生手侧命名。OakInk 的数字槽位与左右手无固定关系。检查手存在、标注有效、相机可用和投影在图内这几项时，要分别读对应的列。
4. 查磁盘数组。专页里的字段树表示 reader 解码后能取得的内容。若磁盘布局写 `hand float32 (167,)`，就不能用 `hand/joint3d` 访问子节点。优先调用本数据源的 `read_ground_truth`，需要复核切片时再查对应的解包函数。

## 同长度的数组也可能有不同含义

HO3Dv3 训练集和 OakInk 都用 125 个数表示一只手。两者在索引 `0` 处存储侧别，接下来 HO3Dv3 存姿态，OakInk 存三维关节坐标。下表使用从零起算、左闭右开的切片。

| 来源 | 手向量从左到右的内容 |
| --- | --- |
| HO3Dv3 train、HO3Dv3-Mv | 侧别 `[0]`、姿态 `[1:49]`、形状 `[49:59]`、平移 `[59:62]`、三维关节 `[62:125]` |
| OakInk | 侧别 `[0]`、三维关节 `[1:64]`、姿态 `[64:112]`、形状 `[112:122]`、平移 `[122:125]` |
| DexYCB、Arctic、HanCo | 侧别 `[0]`、二维关节 `[1:43]`、三维关节 `[43:106]`、姿态 `[106:154]`、形状 `[154:164]`、平移 `[164:167]` |
| InterHand、ReInterHand | 前 106 项同上，另有 `joint_valid[106:127]`，姿态 `[127:175]`、形状 `[175:185]`、平移 `[185:188]`。HOT3D 再追加 18 个裁剪相机参数 |

## 几何复核

手部三维位置通常是 OpenCV 相机系中的米，二维是对应画幅的像素。对提供 `camera_to_world` 的相机，按行存放的点用 `P_world = P_camera @ R_c2w.T + t_c2w` 转到同一世界系。先核实两个视角是否共享该世界系，移动相机应取当前帧的外参。带畸变、局部整流或虚拟相机的图像应按各源专页选择投影模型。

完整 `mano_pose` 通常是 48 维轴角，单位为弧度，root 在相机系，余下 15 个旋转按 MANO 参数序相对父关节表达。对已还原侧别均值的姿态不要再次叠加均值。`joint3d` 使用自然关节序。计算网格时要核对源模型平移与 root 平移、形状基和指尖顶点。投影到模型裁剪图时使用[变换后的单帧字段](../frame.md)。
