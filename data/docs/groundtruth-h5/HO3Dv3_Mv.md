# HO3Dv3-Mv 的五视角与 MANO 补全

`HO3Dv3-Mv_GroundTruth_packed.h5` 使用 [HO3Dv3](HO3Dv3.md) 的图像根。判断一个时刻用于训练还是评估时查 `splits/HO3Dv3-Mv/` 的清单。图像键首段只表示它在官方文件中的来源。

| 多视角划分 | capture | 官方图像来源 |
| --- | --- | --- |
| `train` | ABF1、BB1、GSF1、MDF1、SiBF1 | 全部来自 train |
| `evaluation` | GPMF1、SB1 | GPMF1 来自 train。SB10、SB12、SB14 来自 train，SB11、SB13 来自 evaluation |

## 同一时刻怎样补齐手部参数

构建器先读取官方 packed H5，并用各 capture 的 `cam_orders.txt` 确定相机顺序。原 train 图直接提供 MANO。对于 SB11 这样的原 evaluation 图，构建器保留原生 `joint3d`，从同一时刻有完整参数的 train 视角取得形状与局部指节姿态，通过相对外参转换 root 旋转和平移。输出的五个视角都有 125 值手向量。

因此读取 `joint3d` 与用 MANO 参数复算可能得到不同的关节。当前[直接评估](../../evaluation/README.md)用参数重建关节和网格，仅用原生 root 提供平移。[邻近场](../interaction-proximity.md)则按完整图像键查询官方文件，原 evaluation 图使用官方网格。三种用途应分别核对。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── frame_timestamps?              UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── serial_names                   UTF-8 string (5,)
│   └── ycb_models/<canonical_ycb_id>/
│       ├── name                       UTF-8 string scalar
│       ├── verts                      float32 (V_y,3)
│       └── faces                      int32 (F_y,3)
└── <original_split>/<sequence>/rgb/<frame_id>.jpg/
    ├── camera/
    │   ├── intrinsics                 float32 (3,3)
    │   └── camera_to_world            float32 (4,4)
    ├── hand/
    │   ├── is_right                   bool scalar
    │   ├── mano_pose                  float32 (48,)
    │   ├── mano_shape                 float32 (10,)
    │   ├── mano_trans                 float32 (3,)
    │   └── joint3d                    float32 (21,3)
    └── obj/
        ├── ycb_ids                    int32 (1,)
        └── transforms                 float32 (1,4,4)
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── <original_split>/<sequence>/rgb/<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand                            float32 (125,)
    └── obj                             float32 (18,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_HO3Dv3_Mv.py) · [解包与读取](../../HO3Dv3_Mv/dataset_reader_h5.py) · [成员与分组](../../HO3Dv3_Mv/dataset_index.py) · [单帧](../../HO3Dv3_Mv/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
