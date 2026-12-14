# HOT3D 的物理流相机与虚拟手部相机

要把多路图像放回同一世界，使用每行 Aria 流的 `camera_to_world`。要复现训练裁剪，使用该图选中手的 `crop_camera`。即使来自同一图像，两只手也可能有不同的虚拟光轴。

## 原图与手部资格

`train_aria/<clip>/<frame:06d>.image_<stream>.jpg` 标识一张物理图像。每个 clip 要求流集合恒定，构建器读取 `cameras.json`、`hands.json`、`hand_crops.json` 对应的逐帧文件和 `__hand_shapes.json__`，不解码 JPEG。单色图在读取时扩为三通道。项目只安装 `splits/train.txt`。

双手拟合必须存在，逐手裁剪相机可以缺失。`metadata/hand_availability` 以左、右两列记录该流是否具备相应裁剪相机。`select_valid_hand` 选行后某些时刻可能少一台相机，时序在帧号缺口处断段。`bbox` 是鱼眼图像上双手投影的联合框，不能替代裁剪标定。

## 如何得到针孔观测

1. 用侧别 PCA 基展开 15 个系数并加回均值，组合独立 root 变换，按修正左形状基、`smplx` 指尖产生世界关节。将关节和 root 旋转转换到各流相机系，`joint2d` 来自 FISHEYE624 投影。
2. `camera` 保存 15 维投影参数、两组 4×4 矩阵和宽高。每只手在[共用的 188 值](README.md#同长度的数组也可能有不同含义)之后追加 `crop_valid`、16 项裁剪相机到世界的变换和弧度 `fov`。
3. [重映射](../../HOT3D/frame_ops.py)由虚拟针孔像素回查源鱼眼图。用 `R_crop.T @ R_source @ R_root` 更新 root，这里的两个相机旋转都从相机指向世界。关节经世界系变到裁剪相机，内参由视场角和输出分辨率重建。

这样得到的模型轨迹同时受物理相机运动和虚拟相机重新瞄准影响。需要测量真实空间运动时，保留逐帧相机变换。

## 字段与磁盘布局

```text
字段语义（帧内字段由 reader 从 packed 向量解码，不是物理子节点）
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)   clip 名
│   ├── view_names                     UTF-8 string (V,)   Aria 流标签
│   └── hand_availability              bool (N,2)          [left, right]
└── train_aria/<clip>/<frame>.image_<stream>.jpg/
    ├── camera/
    │   ├── projection_params          float32 (15,)       FISHEYE624
    │   ├── camera_to_world            float32 (4,4)
    │   ├── t_device_from_camera       float32 (4,4)
    │   ├── image_width                int scalar
    │   └── image_height               int scalar
    ├── bbox                           float32 (4,)        双手 joint2d 联合 xywh
    ├── hand_type_valid                bool scalar         恒为真
    ├── hand_left/                     与 hand_right 同构
    │   ├── is_right                   bool scalar
    │   ├── joint2d                    float32 (21,2)      鱼眼投影，源图像像素
    │   ├── joint3d                    float32 (21,3)      流相机系，米
    │   ├── joint_valid                bool (21,)
    │   ├── mano_pose                  float32 (48,)
    │   ├── mano_shape                 float32 (10,)
    │   ├── mano_trans                 float32 (3,)
    │   ├── crop_valid                 bool scalar
    │   └── crop_camera/
    │       ├── camera_to_world        float32 (4,4)
    │       └── fov                    float scalar        弧度
    └── hand_right/                    is_right=True，其余同 hand_left
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── <frame key>/
    ├── camera                          float32 (49,)   15+16+16+1+1，宽高以 float 编码
    ├── bbox                            float32 (4,)
    ├── hand_type_valid                 bool scalar
    └── hand_left | hand_right          float32 (206,)  前 188 同 InterHand 布局，尾接 crop
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_HOT3D.py) · [解包与读取](../../HOT3D/dataset_reader_h5.py) · [成员与分组](../../HOT3D/dataset_index.py) · [单帧](../../HOT3D/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
