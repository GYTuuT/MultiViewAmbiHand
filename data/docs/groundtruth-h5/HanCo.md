# HanCo 的双背景与八视角

`green` 与 `homo` 选择同一时刻的两套图像。键中不含背景，reader 分别从 `rgb` 和 `rgb_homo` 读取。比较背景影响时，两侧使用相同的 `validated_only` 和局部选择，再比较完整帧键。

## 一个时刻怎样进入 H5

构建器读取 `meta.json`，只保留 `is_train` 与 `has_fit` 同时为真且两个背景的 `cam0` 至 `cam7` 全有 JPEG 的时刻。缺少其中一张就不会写入这八行。`is_valid` 单独写入 `is_validated`，供索引进一步筛选。没有外部划分清单。`multiview_sample_indices` 要求每组八路齐全，原始帧号缺口会切断时间段。

## 从世界关节到像素

源 `xyz` 为世界关节，`calib` 每个时刻提供八组 `K` 和世界到相机的 `M`。`joint_world @ R.T + t` 得到米制相机坐标，`K` 将其投到 224×224 图像。`camera_to_world` 为 `M` 的逆。构建时检查有限性和正深度。

`shape` 中的右手姿态加回均值，只有 root 旋转随相机改变。`mano_trans` 为相机系 root。`object_ids` 仅记录物体身份，缺失用 `-1`，文件不提供物体网格或逐帧位姿。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── view_names                     UTF-8 string (8,)
│   ├── subject_ids                    int32 (N,)
│   ├── object_ids                     int32 (N,)
│   └── is_validated                   bool (N,)
└── <sequence>/cam<view>/<frame_id>.jpg/
    ├── camera/
    │   ├── intrinsics                 float32 (3,3)
    │   └── camera_to_world            float32 (4,4)
    └── hand/
        ├── is_right                   bool scalar
        ├── joint2d                    float32 (21,2)
        ├── joint3d                    float32 (21,3)
        ├── mano_pose                  float32 (48,)
        ├── mano_shape                 float32 (10,)
        └── mano_trans                 float32 (3,)
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── <sequence>/cam<view>/<frame_id>.jpg/
    ├── camera                          float32 (25,)
    └── hand                            float32 (167,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_HanCo.py) · [解包与读取](../../HanCo/dataset_reader_h5.py) · [成员与分组](../../HanCo/dataset_index.py) · [单帧](../../HanCo/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
