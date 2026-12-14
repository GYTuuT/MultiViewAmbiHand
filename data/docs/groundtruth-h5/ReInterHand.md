# ReInterHand 的采集、时间段与镜像

一张 `Mugsy_cameras/envmap_per_frame/images/<serial>/<frame:06d>.jpg` 对应一行。查一段轨迹时先定位 `m--` 开头的 capture，再由 `frame_list.txt` 确定 `<capture>/<segment>`，最后用相机序列号选择视角。

## 为什么帧号看似相邻却分成两段

构建器按质量 95 的 JPEG 树枚举，要求所有相机帧集合相同，标定覆盖所有序列号，段表为每帧提供唯一归属。双手拟合都必须存在。内置的三个测试 capture 整体进入 `test`，其余为 `train`，不生成 `val` 清单。

[时序适配器](../../ReInterHand/dataset_temporal.py)另外读取 `frame_list_orig.txt`。在原始列表中相隔六行才是正常的 5 FPS 采样步，更大的跳跃保留为断点。复制训练集时要特别保留这份文件。逐帧重光照可能使连续图像亮度变化。

## 标定、关节与左右手

从 `cam_params.json` 读取 `R,t`，相机中心为 `-R.T @ t / 1000` 米。`camera_to_world` 使用 `R.T` 和该中心。世界关节减去相机中心后按行右乘 `R.T` 得到相机系关节。源 `mano_fits/params` 中的姿态加回侧别均值，使用修正左形状基和 `manopth` 指尖。相机变换只改变 root 旋转，`mano_trans` 为相机系 root。

存储的 `bbox` 是双手 42 点联合框。单手训练按 `hand_type` 选择 21 个关节重算裁剪。源 `joint_valid` 全真，模型仍检查画幅与深度。镜像左手后 `is_right=True`，复算第 12 号关节时注意[左右指尖顶点](../frame.md#镜像后的中指指尖)。

## 字段与磁盘布局

```text
字段语义（帧内字段由 reader 从 packed 向量解码，不是物理子节点）
/
├── metadata/
│   ├── frame_indexmap                 int64 (N,3)   (sequence_idx, view_idx, source_frame_idx)
│   ├── frame_names                    UTF-8 string (N,)
│   ├── sequence_names                 UTF-8 string (S,)   capture/segment
│   └── view_names                     UTF-8 string (V,)   相机序列号
└── <capture>/Mugsy_cameras/envmap_per_frame/images/<serial>/<frame>.jpg/
    ├── camera/
    │   ├── intrinsics                 float32 (3,3)
    │   └── camera_to_world            float32 (4,4)
    ├── bbox                           float32 (4,)        双手 42 关节联合 xywh
    ├── hand_type_valid                bool scalar         恒为真
    ├── hand_left/
    │   ├── is_right                   bool scalar         False
    │   ├── joint2d                    float32 (21,2)
    │   ├── joint3d                    float32 (21,3)
    │   ├── joint_valid                bool (21,)
    │   ├── mano_pose                  float32 (48,)
    │   ├── mano_shape                 float32 (10,)
    │   └── mano_trans                 float32 (3,)
    └── hand_right/                    字段同 hand_left，is_right=True
```

```text
H5 帧组中的实际数组
/
├── metadata/                           字段见上方 metadata
└── <frame key>/
    ├── camera                          float32 (25,)   9 内参 + 16 camera_to_world
    ├── bbox                            float32 (4,)
    ├── hand_type_valid                 bool scalar
    └── hand_left | hand_right          float32 (188,)  1+42+63+21+48+10+3
```

[构建器](../../scripts/build_h5_anno/build_h5_annotations_ReInterHand.py) · [解包与读取](../../ReInterHand/dataset_reader_h5.py) · [成员与分组](../../ReInterHand/dataset_index.py) · [单帧](../../ReInterHand/dataset_frame.py) · [共用字段和切片](README.md#同长度的数组也可能有不同含义)
