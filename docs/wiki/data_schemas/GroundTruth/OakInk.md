# OakInk 真值 HDF5 契约

状态：当前稳定实现。
实现范围：
- `data/scripts/build_h5_annotations_OakInk.py`
- `data/OakInk/dataset_reader_h5.py`

## 目的

OakInk GroundTruth HDF5 将多视角图像 leaf 的相机、物体和一个或多个手部 slot 保存为稳定的全局真值。它使单手 leaf 与 handover leaf 都以同一种物理 frame identity 存储，再由 reader/index/frame dataset 将存在的手 slot 展开为可训练或评估的单手样本。

该设计同时保留 `sp1`/`sp2` protocol membership、object identity 和相机坐标下的几何语义，而不把一个图像 leaf 预先误拆成互不相关的 HDF5 frame。

## 背景与约束

- global row 对应唯一 image leaf，`frame_indexmap` 使用 sequence、view 和序列内 frame 编号；外部 protocol split 列表只选择 leaf identity。
- 每个 leaf 可以只有 `hand_0`，也可以同时拥有 `hand_0` 和 `hand_1`。frame group 中实际存在的 hand key 定义 payload，`frame_hand_mask` 为 index 提供快速 slot 视图。
- object identity 由 frame-local index 连接到 metadata 的 object 表和 canonical mesh；相机、object transform 与 MANO 都在 reader 使用的相机坐标契约中解释。
- `compact` 与 `packed` 是相同 leaf semantics 的两种承载，reader 按真实 `camera` 节点选择并统一解码。

## 核心原理

OakInk 的基本存储单位是图像 leaf，而不是单一 hand annotation。一张图像可能包含多个物理手，因此 frame identity、camera 和 object 只应保存一次；手部则以独立 slot 作为该 leaf 的局部 payload。之后由 frame dataset 把 `(leaf row, hand slot)` 展开为 pseudo-frame，既保留共享图像事实，又给单手模型提供清晰 sample 边界。

protocol split 和 hand-slot 展开是不同层次：前者选择哪些 leaf 属于任务，后者只在已选 leaf 内枚举真实存在的 hand key。

## 工作机制

OakInk 的物理 frame 是 image leaf，手部不是额外轴而是可独立存在的 `hand_0`/`hand_1` 节点。`frame_timestamps` 是可选后处理节点；`frame_hand_mask` 与实际 hand key 共同使 index 能把 leaf 展开为单手 pseudo-frame。

```text
compact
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
└── image/stream_release_v2/<sequence>/<view_name>_<frame_id>.png/
    ├── camera/{intrinsics,camera_to_world}     float32 (3,3), (4,4)
    ├── hand_0?/{is_right,joint3d,mano_pose,mano_shape,mano_trans}
    │                                           bool scalar, float32 (21,3), (48,), (10,), (3,)
    ├── hand_1?/{is_right,joint3d,mano_pose,mano_shape,mano_trans}
    │                                           同 hand_0；仅存在时写入
    └── obj/{object_index,transform}            int32 scalar, float32 (4,4)
```

```text
packed
/
├── metadata/                           与 compact 相同
└── image/stream_release_v2/<sequence>/<view_name>_<frame_id>.png/
    ├── camera                          float32 (25,)
    ├── hand_0?                         float32 (125,)
    ├── hand_1?                         float32 (125,)
    └── obj                             float32 (17,)
```

1. builder 收集 protocol/split 下的官方 record，按唯一 leaf frame key 建立 global sequence、view、frame identity，并汇总该 leaf 的 hand slot 与 object 信息。
2. builder 将原始相机和对象/手部表示整理为 reader 使用的相机坐标契约，分别写出两种 leaf payload，并输出 `sp1`、`sp2` 的外部 split 列表。
3. reader 读取完整 leaf，按实际 layout 归一化 `camera`、`obj` 和一个或多个 hand slot；object index 通过 metadata 表恢复模型 identity。
4. index 从 protocol split 得到 leaf membership，frame dataset 再按照 `frame_hand_mask` 将每个可用 slot 映射为一个单手 pseudo-frame。
## 设计取舍

- 以 leaf 而非 hand annotation 为存储单位，避免复制同一图像的相机和 object；代价是 consumer 必须明确区分 leaf identity 与 hand-slot sample identity。
- hand slot 只在所属 frame 内有序，不是跨序列、跨视角或跨时间的全局 hand identity。
- 以 metadata object 表保存共享模型信息，而非在每个 hand slot 重复写 mesh；物理 layout 的选择仍由 reader 收敛。

## 实现依据

- `data/scripts/build_h5_annotations_OakInk.py`：支持 leaf-frame global record、多个 hand slot、object metadata、相机坐标整理、双 layout 和 protocol split 的写入。
- `data/OakInk/dataset_reader_h5.py`：支持 layout 归一化、leaf payload、object model 和 hand-slot GroundTruth 的读取。
- `data/OakInk/dataset_index.py`、`data/OakInk/dataset_frame.py`：支持 protocol leaf membership 与 `(leaf, hand slot)` pseudo-frame 展开。

## 相关文档

- [OakInk 代码地图](../../../maps/data/OakInk/directory-map.md)：说明 leaf-frame、protocol split 与 hand-slot pseudo-frame 的边界。
- [HDF5 存储代码地图](../../../maps/common/utils/io/h5_store.py.file-map.md)：说明通用 HDF5 payload 和完成性机制。
