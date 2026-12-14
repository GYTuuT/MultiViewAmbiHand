# 从原图到模型单帧

检查一张裁剪图的投影时，先确认坐标系。`reader.read_ground_truth(row)` 描述存储的相机与手。`dataset.fetch_frame_data(i)` 组装本次选中的手及裁剪前观测。`dataset[i]` 已经把相机、关节和姿态变换到输出画幅。三者的行号对应关系见[访问分层](access-layering.md)。

## 哪个内参能投回这张图

对模型样本中深度为正的关节，用 `proj_K` 投影 `joint3d`，齐次除法后与同一行 `joint2d` 比较。三维点按行保存时，`uvz = joint3d @ proj_K.T`，再取 `uvz[:, :2] / uvz[:, 2:]`。比较时只选深度为正且坐标有限的点。排查差异时按下面的顺序检查。

1. **找到输入画幅。** Arctic P2 的 reader 已校正源 JPEG。HOT3D、Contact4D 与 EgoEMG 会为选中手生成局部针孔观测。源鱼眼内参不能直接投影到最终裁剪图。HOT3D 的虚拟相机还改变了光轴，root 旋转也随之改变。
2. **核对空间变换。** [共享帧实现](../_base/frame.py)把裁剪 `C` 与几何增强 `G` 合成一次图像采样。面内旋转分解到新内参和相机光轴旋转，三维关节和 root 一起旋转，深度保持不变。颜色、JPEG 和噪声等图像增强不改变几何。
3. **核对手侧。** 开启 `flip_left_hand` 时，左手图像、像素关节、相机系横坐标、姿态和内参主点同步镜像。顶点和手指顺序保留。`is_right` 决定解码用的 MANO 资产侧。查拍摄时的手侧应回到原生手槽。

| 左手已镜像时 | 来源 | 解码含义 |
| --- | --- | --- |
| `is_right=False` | Arctic、DexYCB、OakInk、OakInk2、TACO、Contact4D、WildValidation | 保留原生左侧形状基。需要在左侧解码，再将几何反射到模型画幅对应的相机系 |
| `is_right=True` | H2O3D、InterHand 单手及交互展开、ReInterHand、HOT3D、SHOW3D、EgoEMG | 可按右手资产解码镜像后的姿态与形状 |

表格只描述实际触发镜像的单手样本。OakInk 的 `hand_1` 也可以是右手。SHOW3D 和 HRDexDB 的关节使用 `smplx` 指尖，比较由其他 MANO 实现重建的关节前应核对[指尖定义](../evaluation/README.md)。

## 镜像后的中指指尖

InterHand 和 ReInterHand 使用修正左形状基和 `manopth` 的分侧指尖。镜像改变几何位置，保留原始顶点编号。[MANO](../../common/kinematics/mano/topology.py) 的左中指尖取顶点 445，右中指尖取 444。镜像左手后，样本的 `joint3d[12]` 仍来自前者，直接按 `is_right=True` 重新解码会取后者。若只在该点出现毫米级差异，先比较同一顶点，再判断姿态或标定是否异常。

## 哪些关节可以监督

[掩码计算](../_base/joint_supervision.py)先判手，再判关节，最后检查画幅。源适配器可分别提供手级标注位、逐关节标注位和 `dataset_hand_usable`，缺省的这些限制按真处理。

- `hand_supervision_valid` 要求手级标注和使用资格通过，内参、已有手部目标及假设有限，root 深度及存在的假设深度为正。
- `joint_heatmap_valid` 再要求源关节标注有效、三维与投影坐标有限且关节在相机前方。中心落在图外仍可生成高斯尾部。
- `joint_supervision_valid` 还要求投影落在输入和最终裁剪画幅的 `[0,W) × [0,H)` 内。经过整流或截取的来源还可能检查原始传感器或保留的 RGB 区域。

例如指尖原本在传感器外，扩大的裁剪画幅把它容纳进来。如果其他资格均通过，热图掩码为真，图内点监督仍为假。原始 `joint2d` 可以越界，逐点损失需要有限占位时可用 `in_image_joint_2d_targets`。不可用填充值反推有效性。

## 姿态假设从哪里来

`num_hypotheses` 决定假设轴的长度。没有手指姿态库时，每一项都是变换后的同一个真值姿态。Arctic、DexYCB 和 HO3Dv3 训练帧支持 `ambihand_mode`，`none` 只用真值，`visibility` 增加可见性，`pose` 还从五个手指的候选库采样。各假设共享 root 旋转和深度。`joint_vis` 表达来源的可见性，上述监督掩码另行计算。

## 模型单帧样本契约

以下为 `dataset[sample_idx]` 的十六个基础键。`R=resolution`，`H=num_hypotheses`，shape 不含 DataLoader 增加的 batch 轴。原生 reader 返回 numpy 数组，模型样本返回 CPU PyTorch 张量。

| 键 | shape | dtype | 语义 |
| --- | --- | --- | --- |
| `image` | `(3,R,R)` | float32 | RGB、CHW、范围 `[0,1]`，完成裁剪、增强与配置的镜像 |
| `is_right` | `()` | bool | 当前样本的 MANO 侧别标签，镜像后的规则见上方手侧表 |
| `joint_supervision_valid` | `(21,)` | bool | 图内 2D 监督和指标使用的自然序关节掩码 |
| `joint_heatmap_valid` | `(21,)` | bool | 可生成高斯目标的自然序关节掩码，允许高斯中心落在画幅外 |
| `hand_supervision_valid` | `()` | bool | 最终手级监督掩码 |
| `root_rmt` | `(1,3,3)` | float32 | 当前模型相机系的根旋转矩阵 |
| `hand_rmt` | `(15,3,3)` | float32 | MANO 参数序的十五个父相对指节旋转 |
| `multi_rmt` | `(H,16,3,3)` | float32 | 根置前的完整 MANO 假设，根旋转与当前样本一致 |
| `multi_depth` | `(H,1)` | float32 | 重复的 root z 深度，米。当前数据层不采样不同深度 |
| `hand_shape` | `(10,)` | float32 | MANO shape 系数 |
| `hand_trans` | `(3,)` | float32 | 当前模型相机系 root 位置，米，取 `joint3d[0]` |
| `root_depth` | `(1,)` | float32 | root z 深度，米 |
| `joint3d` | `(21,3)` | float32 | 当前模型相机系的自然序关节位置，米 |
| `joint2d` | `(21,2)` | float32 | 最终 crop 坐标系的 `(x,y)` 像素坐标，允许落在图像外 |
| `proj_K` | `(3,3)` | float32 | 与当前输出像素及三维点一致的针孔内参，供正深度点投影 |
| `image_size` | `(2,)` | float32 | 当前方形输出尺寸，值为 `[R,R]` |

关节位置的自然序为 root、拇指、食指、中指、无名指、小指，每指由根向尖排列。姿态旋转保留 MANO 参数序，根之后为食指、中指、小指、无名指、拇指，每指三个父相对旋转。二者不能按相同的手指轴直接互换。旋转作用于列向量。行存储点采用 `P @ R.T`。普通样本的三维坐标随光轴旋转和左手镜像更新，HOT3D 的模型相机采用逐手虚拟 crop 针孔相机。

## 输出随模式变化的地方

- Arctic、DexYCB 与 HO3Dv3 train 的 `visibility`/`pose` 模式增加 `joint_vis (5,4)` bool，按自然手指序排列。`FrameMixtureDataset` 最终投影十六个基础键。
- `Ho3dv3EvalFrameDataset` 输出上述 image、侧别、有效性、平移、深度、关节、内参和尺寸，加 `vert3d (778,3)` float32。没有 `root_rmt`、`hand_rmt`、`multi_rmt`、`multi_depth`、`hand_shape`。
- `H2O3DEvalFrameDataset` 同样没有这五个 MANO 字段，也没有 `vert3d`。`joint3d (1,3)`、`joint2d (1,2)`、`joint_supervision_valid (1,)`、`joint_heatmap_valid (1,)` 只表示 root。
- `InterHandInteractFrameDataset` 的顶层是 `image`、`proj_K`、`image_size`、`hand_type_valid ()` bool，以及 `hand_left`/`hand_right` 两个字典。每个字典含表中除 `image`、`proj_K`、`image_size` 外的十三个字段。

[交互邻近场](interaction-proximity.md)额外提供 778 个顶点的监督和一位有效性。[混合层](mixtures.md)只保留选定的公共字段。[时序数据](temporal-chunks.md)为当前帧增加时间轴，历史只保留上下文和姿态目标。
