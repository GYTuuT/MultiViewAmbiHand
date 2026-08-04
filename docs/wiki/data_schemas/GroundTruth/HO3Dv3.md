# HO3Dv3 真值 HDF5 契约

状态：当前稳定实现。
实现范围：
- `data/scripts/build_h5_annotations_HO3Dv3.py`
- `data/HO3Dv3/dataset_reader_h5.py`

## 目的

HO3Dv3 GroundTruth HDF5 将官方 `train` 与 `evaluation` 标注放入同一全局 identity 空间，同时保留两种标注所有者真实拥有的手部信息。它为训练、直接评估和逐帧观察提供可追溯的 camera、hand 和 object 真值，而不把官方标注差异伪装成同一组字段。

reader 将 `compact` 或 `packed` 的物理承载统一为 owner-aware native payload，使下游只需沿 frame key 的归属解释真值。

## 背景与约束

- global `frame_names` 的首段区分 `train` 与 `evaluation` owner；外部官方 split 列表仅选择对应 global row。
- `train` frame 拥有 MANO pose、shape、root translation 与 joints；`evaluation` frame 拥有 joints 与网格顶点，二者不是可由零值补齐的同一 payload。
- builder 同时提供 `compact` 与 `packed`，reader 根据实际 `camera` 节点选择 codec；物理布局不改变 official owner 语义。
- 仅 train owner 具有 AmbiHand 的 `jvis` 与 finger-pose bank 读取边界。

## 核心原理

官方训练标注与评估标注的字段集合不同，因此正确表示不是强制一个固定 hand record，而是让 frame key 决定 hand payload 的 owner。reader 先恢复共用的相机和物体语义，再按 owner 解码手部内容；这保持了每种原始标注能支持的事实范围。

全局 HDF5 与外部 split 的分离使一份 artifact 可以同时提供两个 official view。split 不复制或改写 payload，index 只把 local sample 映射回同一 global row。

## 工作机制

`train` 与 `evaluation` 使用相同的 metadata、相机和物体层次，但由 frame key 的首段决定 hand branch；`fromAmbiHand` 只属于 `train`。`compact` 和 `packed` 只改变实际节点形态，不改变 owner 语义。

```text
compact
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
│   │                                           bool scalar, float32 (16,3), (10,), (3,), (21,3)
│   └── obj/{ycb_ids,transforms}                int32 (1,), float32 (1,4,4)
└── evaluation/<sequence>/rgb/<frame_id>.jpg/
    ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
    ├── hand/{is_right,joint3d,vert3d}          bool scalar, float32 (21,3), (778,3)
    └── obj/{ycb_ids,transforms}                int32 (1,), float32 (1,4,4)
```

```text
packed
/
├── metadata/                           与 compact 相同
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

1. builder 分别读取官方 `train` 与 `evaluation` index，建立共享的 sequence、serial 和 global row 表，并为每个 frame 写入包含 owner 的完整 key。
2. builder 对同一 global record 写出两种 layout，并输出两个 official split 的 frame-name 列表。
3. reader 以 frame 的实际 `camera` 节点决定物理 decoder，再根据 frame key 首段选择 train 或 evaluation 的 hand decoder。
4. train path 可以读取 MANO 与 `fromAmbiHand` 派生信息；evaluation path 读取其原生 joints/vertices，不以空数组模拟未提供的 MANO 参数。
## 设计取舍

- owner-specific payload 保留原始标注边界，避免把不存在的参数编码为看似有效的默认值；代价是 consumer 必须知道自己读取的是 train 还是 evaluation frame。
- layout 选择在 reader 收敛，允许 `compact` 与 `packed` 共存而不向训练或评估调用方传播物理差异。
- 将官方 membership 保持为外部列表，使统一 artifact 的 identity 不随 split-local sample 次序变化。

## 实现依据

- `data/scripts/build_h5_annotations_HO3Dv3.py`：支持双布局、官方 train/evaluation global record 和 split 文件的生成。
- `data/HO3Dv3/dataset_reader_h5.py`：支持 layout 检测、owner-specific hand payload 解码与统一 GroundTruth reader。
- `data/HO3Dv3/dataset_index.py`：支持 official split membership 与 global row 映射。

## 相关文档

- [HO3Dv3 代码地图](../../../maps/data/HO3Dv3/directory-map.md)：说明 official owner、reader 和 index 的当前边界。
- [HDF5 存储代码地图](../../../maps/common/utils/io/h5_store.py.file-map.md)：说明通用 HDF5 持久化与完成性语义。
