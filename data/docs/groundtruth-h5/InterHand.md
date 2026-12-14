# InterHand 单手与交互图的三种读法

先按图像来源选择文件，再决定模型要看几只手。`images/<split>/<file_name>` 是完整图像键，序列名带 `split/Capture{capture}/` 前缀，视角名形如 `cam400002`。两份文件分别使用 `splits/single/`、`splits/interact/` 下的 `train/val/test` 清单，各有独立的全局行号。

| 入口 | 文件与入选条件 | 裁剪和输出 |
| --- | --- | --- |
| `InterHandSingleFrameDataset` | Single，COCO `hand_type` 为 left 或 right，且该手有拟合 | `hand` 槽，使用 COCO 框确定裁剪 |
| `InterHandSingleFrameDatasetExpand` | Interact，`interacting` 且双手都有拟合 | `hand_type` 选一侧，用这只手的关节裁剪 |
| [InterHandInteractFrameDataset](../../InterHand/dataset_frame_interact.py) | 同一份 Interact | 双手共享图像和内参，右手 root 同步应用左手的平面旋转增量 `R_after @ R_before.T` |

## 关节坐标和有效位来自哪里

`hand_type_valid` 保留分类标记，构建时不据此剔除。官方 42 关节表的前 21 项为右手、后 21 项为左手，只取有效位并用 `SOURCE_TO_NATURAL_JOINTS` 换序。`joint3d` 来自 NeuralAnnot 的 MANO 拟合。构建时加回侧别均值，用修正左形状基和 `manopth` 指尖解码，再用 `(world_joints - campos_m) @ camrot.T` 变到相机系，`campos` 从毫米转米。`mano_trans` 取当前相机的 root。

镜像左手后，模型标签为右手，但原生左中指尖取顶点 445，右手解码取 444。直接用右模型复算时，自然序第 12 号关节可能有差异。见[镜像复核](../frame.md#镜像后的中指指尖)。

## 同步矩阵与连续轨迹

`multiview_sample_groups` 保留每个时刻的实际视角。索引按固定步长 6 和相同视角集合形成矩阵。两个[时序入口](../../InterHand/dataset_temporal.py)分别按序列主导帧步计算连续性和帧率，因此不能从矩阵行数直接推算时长。

## 字段与磁盘布局

```text
字段语义（帧内字段由 reader 解码。single 与 interact 共用相机与帧级字段）
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)   (sequence_idx, view_idx, source_frame_idx)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── view_names                     UTF-8 string (V,)
│   ├── source_annotation_ids          int64 (N,)
│   ├── subject_ids                    int32 (N,)
│   └── capture_ids                    int32 (N,)
└── images/<split>/<file_name>/
    ├── camera/
    │   ├── intrinsics                 float32 (3,3)
    │   └── camera_to_world            float32 (4,4)   [camrot^T | campos_m]
    ├── bbox                           float32 (4,)    COCO xywh，源图像像素
    ├── hand_type_valid                bool scalar
    ├── hand/                          仅 single
    │   ├── is_right                   bool scalar
    │   ├── joint2d                    float32 (21,2)
    │   ├── joint3d                    float32 (21,3)
    │   ├── joint_valid                bool (21,)
    │   ├── mano_pose                  float32 (48,)
    │   ├── mano_shape                 float32 (10,)
    │   └── mano_trans                 float32 (3,)
    ├── hand_left/                     仅 interact，字段同 hand，is_right=False
    └── hand_right/                    仅 interact，字段同 hand，is_right=True
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── images/<split>/<file_name>/
    ├── camera                          float32 (25,)   9 内参 + 16 camera_to_world
    ├── bbox                            float32 (4,)
    ├── hand_type_valid                 bool scalar
    └── hand | hand_left | hand_right   float32 (188,)  1+42+63+21+48+10+3
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_InterHand.py) · [解包与读取](../../InterHand/dataset_reader_h5.py) · [成员与分组](../../InterHand/dataset_index.py) · [单帧](../../InterHand/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
