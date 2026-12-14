# DexYCB 的单手、相机序列号与多物体

一次读取对应 `<subject>/<sequence>/<serial>/color_<frame_id>.jpg`。`serial_names` 将视角列还原为相机序列号。构建器从三份源 `indexmap` 收集完整键并去重，`splits/{train,val,test}.txt` 决定各视图的行顺序。要跨相机比较同一只手，先用序列和帧号分组，再核对所选时刻的序列号集合。

## 读取一张图里的所有物体

`obj` 首项是物体数 `O`，接着是 `O` 个 YCB ID，最后才是 `O` 个展平的 4×4 变换。例如长度 69 表示四个物体。`obj["ycb_ids"][i]` 决定查哪份共享模型，`obj["transforms"][i]` 决定将这份模型放到当前相机系的什么位置。编号和矩阵分段存放。

## 区分真值与候选

`hand` 同时存原图像素关节、相机系米制关节和完整 MANO 参数。使用 `is_right` 选择资产。默认单帧接口会镜像左手并保留原侧别，直接评估关闭镜像。`fromAmbiHand` 中前 20 个值解为 `(5,4)` 布尔可见性，随后五项给出各手指的候选数量，其余是每个候选的三个轴角。读取候选见[姿态假设](../frame.md#姿态假设从哪里来)。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── frame_timestamps?              UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── serial_names                   UTF-8 string (V,)
│   └── ycb_models/<canonical_ycb_id>/
│       ├── name                       UTF-8 string scalar
│       ├── verts                      float32 (V_y,3)
│       └── faces                      int32 (F_y,3)
├── fromAmbiHand/<subject>/<sequence>/<serial>/color_<frame_id>.jpg/
│   ├── jvis                           bool (5,4)
│   └── amb_finger_pose/finger_<0..4>  float32 (H_i,3,3)
└── <subject>/<sequence>/<serial>/color_<frame_id>.jpg/
    ├── camera/
    │   ├── intrinsics                 float32 (3,3)
    │   └── camera_to_world            float32 (4,4)
    ├── hand/
    │   ├── is_right                   bool scalar
    │   ├── joint2d                    float32 (21,2)
    │   ├── joint3d                    float32 (21,3)
    │   ├── mano_pose                  float32 (48,)
    │   ├── mano_shape                 float32 (10,)
    │   └── mano_trans                 float32 (3,)
    └── obj/
        ├── ycb_ids                    int32 (O,)
        └── transforms                 float32 (O,4,4)
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
├── fromAmbiHand/<subject>/<sequence>/<serial>/color_<frame_id>.jpg/
│   └── annotations                     float32 (25 + 9*sum(H_i),)
└── <subject>/<sequence>/<serial>/color_<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand                            float32 (167,)
    └── obj                             float32 (1 + 17*O,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_DexYCB.py) · [解包与读取](../../DexYCB/dataset_reader_h5.py) · [成员与分组](../../DexYCB/dataset_index.py) · [单帧](../../DexYCB/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
