# HO3Dv3 官方训练和评估标注

使用 `splits/official/train.txt` 或 `splits/official/evaluation.txt` 选图。完整键首段同时告诉 reader 应如何解码 `hand`。两类图共享相机与 YCB 物体表，手部可用字段不同。

| 图像来源 | `hand` 的内容 | 可做什么 |
| --- | --- | --- |
| `train` | 侧别、48 维 MANO 姿态、形状、root 平移和 21 个关节 | 训练姿态模型，可按需读取 `fromAmbiHand` 的可见性和手指假设 |
| `evaluation` | 侧别、21 个关节和 778 个顶点 | 直接比较关节与网格，无法读取 GT 姿态、形状或候选库 |

`joint3d` 和 `vert3d` 在 OpenCV 相机系，单位米。二维投影由单帧层计算。官方评估器从网格取五个指尖，保留其余关节，详见[评分口径](../../evaluation/README.md)。

## 何时要换成五视角版本

官方文件按序列组织多视角矩阵，各序列视角数可能不同。需要固定五台相机和完整 MANO 时，选用[HO3Dv3-Mv](HO3Dv3_Mv.md) 及其独立清单。两者都可以用完整键找到 JPEG，不能共享行号。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── serial_names                   UTF-8 string (V,)
│   └── ycb_models/<canonical_ycb_id>/
│       ├── name                       UTF-8 string scalar
│       ├── verts                      float32 (V_y,3)
│       └── faces                      int32 (F_y,3)
├── fromAmbiHand/train/<sequence>/rgb/<frame_id>.jpg/
│   ├── jvis                           bool (5,4)
│   └── amb_finger_pose/finger_<0..4>  float32 (H_i,3,3)
├── train/<sequence>/rgb/<frame_id>.jpg/
│   ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
│   ├── hand/{is_right,mano_pose,mano_shape,mano_trans,joint3d}
│   │                                           bool scalar, float32 (48,), (10,), (3,), (21,3)
│   └── obj/{ycb_ids,transforms}                int32 (1,), float32 (1,4,4)
└── evaluation/<sequence>/rgb/<frame_id>.jpg/
    ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
    ├── hand/{is_right,joint3d,vert3d}          bool scalar, float32 (21,3), (778,3)
    └── obj/{ycb_ids,transforms}                int32 (1,), float32 (1,4,4)
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
├── fromAmbiHand/train/<sequence>/rgb/<frame_id>.jpg/
│   └── annotations                     float32 (25 + 9*sum(H_i),)
├── train/<sequence>/rgb/<frame_id>.jpg/
│   ├── camera                          float32 (25,)
│   ├── hand                            float32 (125,)
│   └── obj                             float32 (18,)
└── evaluation/<sequence>/rgb/<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand                            float32 (2398,)
    └── obj                             float32 (18,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_HO3Dv3.py) · [解包与读取](../../HO3Dv3/dataset_reader_h5.py) · [成员与分组](../../HO3Dv3/dataset_index.py) · [单帧](../../HO3Dv3/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
