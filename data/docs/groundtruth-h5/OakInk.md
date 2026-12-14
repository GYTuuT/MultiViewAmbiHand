# OakInk 的手槽、图像行与单手样本

一行表示一个视角的一张 JPEG。`splits/{sp1,sp2}/{train,val,test}.txt` 引用图像键。交接动作的一张图可以有 `hand_0` 和 `hand_1` 两个槽，当前构建器给两者都写入 `is_right=True`。数字表示图像内的槽位，不足以确定左右手或跨时刻的人员身份。

## 从两只手找回同一张图

`frame_hand_mask` 的两列标记槽是否存在。frame 按真值位展开 `pseudo_frame_table`，取样时核对 `truth["hands"]` 的键与掩码。若两个槽都存在，同一局部图像行会在单手表出现两次，它们共享内参、物体和 JPEG。索引的多视角分组使用图像行，直接评估按展开顺序接收预测。见[槽位查询示例](../access-layering.md#一张图有两只手时)。

## 帧号与几何来源

`frame_indexmap` 第三列是序列内编号。需要识别时间缺口时，SP2 时序接口使用文件名中的原帧号。`image/stream_jpg` 是质量 95 的 JPEG 转换树。若手中仍有以 PNG 为键的观测，先查[身份迁移与重新导出](../building.md#图像与后处理脚本)。

构建器对 `cam_extr` 求逆得到 `camera_to_world`，把源四元数姿态和 `hand_tsl` 变换到相机系，三维关节读自 `hand_j`。`object_index` 指向共享规范网格，`obj_transf` 给出物体到当前相机的变换。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── frame_timestamps?              UTF-8 string (N,)
│   ├── frame_hand_mask                bool (N,2)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── view_names                     UTF-8 string (4,)
│   ├── object_ids                     UTF-8 string (M,)
│   └── object_models/<object_id>/
│       ├── verts                      float32 (V_o,3)
│       └── faces                      int32 (F_o,3)
└── image/stream_jpg/<sequence>/<view_name>_<frame_id>.jpg/
    ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
    ├── hand_0?/{is_right,joint3d,mano_pose,mano_shape,mano_trans}
    │                                           bool scalar, float32 (21,3), (48,), (10,), (3,)
    ├── hand_1?/{is_right,joint3d,mano_pose,mano_shape,mano_trans}
    │                                           同 hand_0。仅存在时写入
    └── obj/{object_index,transform}            int32 scalar, float32 (4,4)
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── image/stream_jpg/<sequence>/<view_name>_<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand_0?                         float32 (125,)
    ├── hand_1?                         float32 (125,)
    └── obj                             float32 (17,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_OakInk.py) · [解包与读取](../../OakInk/dataset_reader_h5.py) · [成员与分组](../../OakInk/dataset_index.py) · [单帧](../../OakInk/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
