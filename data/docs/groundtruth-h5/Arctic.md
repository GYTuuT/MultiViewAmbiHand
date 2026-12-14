# Arctic 的图像时刻、双手与相机

同一份 `Arctic_GroundTruth_packed.h5` 覆盖 P1 的八个外部视角（1–8）和 P2 的第一人称视角（0）。清单 `splits/{p1,p2}/{train,val}.txt` 决定成员。每张图都有两只手，`frame_hand_valid` 的两列按 `[left,right]` 记录官方有效位。训练时选中一侧不会改变原生图像键。

## 为什么图像帧号和标注下标不同

图像键中的 `<frame>` 是 JPEG 帧号，也是 `frame_indexmap` 第三列。若物体序列长为 `N`，构建器使用 `range(10, N-10)`，再按 `j = image_frame_id - meta[subject].ioi_offset` 取同一时刻的手、铰接物体与 ego 位姿。`custom_annotations` 中对应 `j` 的 pickle 仅贡献可见性与候选库。可选的 `frame_timestamps` 按各序列最小图像号和标称 30 FPS 计算。

## 对照相机投影

| 协议 | 外参和像素空间 |
| --- | --- |
| P1 | `meta/misc.json` 中主体的固定 `world2cam` 求逆得外参。用物体投影框的中心和 `1.5 × max(1.7 × 最大边长, 600)` 恢复裁剪，将内参变到 1000×1000 JPEG |
| P2 | 使用 `j` 对应的 ego 位姿。原内参前两行乘 0.3 匹配磁盘 JPEG，`getOptimalNewCameraMatrix(alpha=1)` 得到 840×600 目标内参。`read_image` 返回重采样后的针孔 RGB，`get_image_path` 仍指向带畸变的图像 |

P2 只校正畸变，光轴保持不变。`alpha=1` 会留下黑边，因此模型还用原始畸变投影检查射线是否落在传感器内。仅在校正后的矩形里看到投影无法确定该点可监督。

## 关节、候选与铰接物体

三维关节来自官方 MANO 参数，使用 `smplx` 指尖和原生左形状基。`mano_trans` 是当前相机系的 root 位置。`jvis` 去掉 root，按拇指到小指排五行。五个候选库按 MANO 的食指、中指、小指、无名指、拇指排列，每个候选有三个轴角。跨两者取同一手指时需换序。

`object_index` 指向共享网格。顶点从毫米转为米，`is_top` 区分两部分。上部绕局部负 z 轴铰接，再与下部一起应用全局位姿。逐帧 `transforms` 已给出从物体局部到相机的两组变换。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── frame_timestamps?              UTF-8 string (N,)
│   ├── frame_hand_valid               bool (N,2)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── view_names                     UTF-8 string (9,)
│   ├── egocam_calibration/
│   │   ├── source_intrinsics         float32 (S,3,3)
│   │   └── distortion                float32 (S,8)
│   ├── object_ids                     UTF-8 string (M,)
│   └── object_models/<object_id>/
│       ├── verts                      float32 (V_o,3)
│       ├── faces                      int32 (F_o,3)
│       └── is_top                     bool (V_o,)
├── cropped_images/<subject>/<sequence>/<view>/<frame>.jpg/
│   ├── camera/{intrinsics,camera_to_world}   float32 (3,3), (4,4)
│   ├── hand_left/{is_right,joint2d,joint3d,mano_pose,mano_shape,mano_trans}
│   │                                         bool, float32 (21,2), (21,3), (48,), (10,), (3,)
│   ├── hand_right/{...}                      同 hand_left
│   └── obj/{object_index,transforms}         int32, float32 (2,4,4)
└── fromAmbiHand/cropped_images/<subject>/<sequence>/<view>/<frame>.jpg/
    └── hand_<left|right>/
        ├── jvis                         (5,4)
        └── amb_finger_pose/finger_0..4  float32 (K,3,3) each
```

```text
H5 帧组中的实际数组
/
├── metadata/                          字段见上方 metadata
├── cropped_images/<subject>/<sequence>/<view>/<frame>.jpg/
│   ├── camera                         float32 (25,)
│   ├── hand_left                      float32 (167,)
│   ├── hand_right                     float32 (167,)
│   └── obj                            float32 (33,)
└── fromAmbiHand/cropped_images/<subject>/<sequence>/<view>/<frame>.jpg/
    └── hand_<left|right>/annotations  float32 (20 + 5 + ΣK_i·9,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_Arctic.py) · [解包与读取](../../Arctic/dataset_reader_h5.py) · [成员与分组](../../Arctic/dataset_index.py) · [单帧](../../Arctic/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
