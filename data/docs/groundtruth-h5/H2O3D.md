# H2O3D 的相机对齐与双手标注

成员由官方 `train.txt` 和 `evaluation.txt` 决定。原始图像键保留 `<split>/<source_folder>/rgb/<raw_frame>.jpg`，其中目录末位是视角。按图像找文件用 `raw_frame`，按同一物理时刻分组用 `frame_indexmap` 第三列。

## SHB 的同一时刻在不同相机叫什么

SHB 的 `cam0` 到 `cam3` 以 `raw + 125` 对齐 `cam4`。例如前四路原始 10 对应第五路原始 135。索引按实际成员返回变长组，可能只有 1、4 或 5 路。顺序来自清单，缺失相机不补图。

每段以 `cam0` 为独立世界系。其他视角取与 `cam0` 最早的共同物理时刻，要求两边标注同一物体。`T_cam0_obj @ inv(T_camv_obj)` 把该视角点变到 `cam0`。缺少这样的配对会使构建失败。不同序列不能直接共享世界坐标。

## 训练监督和评估框

源点与平移经 `diag(1,-1,-1)` 从 OpenGL 转到 OpenCV。仅 root 旋转与之复合，局部指节保留。`mano_trans` 取相机系 root，区别于源模型原点 `HandTrans`。源关节重排到自然序，指尖顶点依次为 `(744,333,444,555,672)`。二维由内参投影。

`train` 有 21 个关节、48 个姿态分量和各自有效位。`derived/hand_{left,right}_validity` 以全局图像行为索引，要求该手两套标志全真。`read_all_train_hand_validity` 能一次取出这些位。`evaluation` 只有 root 和框，因此这两列为假。评估样本仍可表示 root 的投影，不能据此计算整手姿态误差。

## 字段与磁盘布局

```text
解码字段与元数据
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)
│   ├── view_names                     UTF-8 string (5,)
│   └── object_names                   UTF-8 string (M,)
├── derived/
│   ├── hand_left_validity             bool (N,) 与 frame_names 行对齐
│   └── hand_right_validity            bool (N,) 与 frame_names 行对齐
├── train/<source_folder>/rgb/<raw_frame>.jpg/
│   ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
│   ├── hand_left/{is_right,joint3d,joint_valid,mano_pose,pose_valid,mano_shape,mano_trans}
│   │                                           bool scalar, float32 (21,3), bool (21,), float32 (48,), bool (48,), float32 (10,), float32 (3,)
│   ├── hand_right/{...}                        同 hand_left
│   └── obj/{object_index,transform,corners3d,corners3d_rest}
│                                               int32 scalar, float32 (4,4), (8,3), (8,3)
└── evaluation/<source_folder>/rgb/<raw_frame>.jpg/
    ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
    ├── hand_left/{is_right,joint3d,bbox}       bool scalar, float32 (1,3), float32 (4,)
    ├── hand_right/{...}                        同 hand_left
    └── obj/{...}                               同 train
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
├── derived/hand_{left,right}_validity  bool (N,)
├── train/<source_folder>/rgb/<raw_frame>.jpg/
│   ├── camera                          float32 (25,)
│   ├── hand_left                       float32 (194,)
│   ├── hand_right                      float32 (194,)
│   └── obj                             float32 (65,)
└── evaluation/<source_folder>/rgb/<raw_frame>.jpg/
    ├── camera                          float32 (25,)
    ├── hand_left                       float32 (8,)
    ├── hand_right                      float32 (8,)
    └── obj                             float32 (65,)
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_H2O3D.py) · [解包与读取](../../H2O3D/dataset_reader_h5.py) · [成员与分组](../../H2O3D/dataset_index.py) · [单帧](../../H2O3D/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
