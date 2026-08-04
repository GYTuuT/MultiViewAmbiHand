# HO3Dv3-Mv 真值 HDF5 契约

状态：当前稳定实现。
实现范围：
- `data/scripts/build_h5_annotations_HO3Dv3_Mv.py`
- `data/HO3Dv3_Mv/dataset_reader_h5.py`

## 目的

HO3Dv3-Mv GroundTruth HDF5 为五视角同步选择建立独立的真值契约。它重用 HO3Dv3 的原始数据根，但自行拥有 multiview split、global identity、相机和统一手部 payload，因此不是官方 HO3Dv3 artifact 的别名。

该 artifact 让每个输出 frame 都可作为同一五视角时间单元的成员读取，并让 reader 在 `compact` 与 `packed` 之间恢复一致的 camera、hand 和 object 语义。

## 背景与约束

- builder 以 HO3Dv3 的 packed GroundTruth 为输入，却输出独立的 `HO3Dv3-Mv` global row 和外部 multiview split；共享 RGB 根不等于共享 annotation contract。
- `frame_indexmap` 的 `(seq_idx, view_idx, frame_idx)` 记录五视角 identity；外部 `train`、`evaluation` 列表只选择 global row。
- 所有输出 frame 使用统一的手部语义。对于 evaluation-origin frame，原生 `joint3d` 保持 evaluation 真值，而缺失的 MANO 参数从同一时刻的 canonical train sibling 经相对相机变换解析补齐。
- builder 和 reader 都支持 `compact` 与 `packed`，但下游不应根据物理 layout 改变 multiview identity 或手部解释。

## 核心原理

多视角消费需要每个视角在同一时间单元中具有可比较的手部表示，而官方 HO3Dv3 的 train/evaluation owner 不提供同一字段集。builder 因此将官方输入转换为自己的统一 contract：保留 evaluation 提供的 joints，同时从对应 train sibling 恢复可在该 view 中解释的 MANO 参数。

这个转换只发生在 GroundTruth preparation。逐帧方法仍以完整 frame key 对齐独立 observation；benchmark 才在独立准备阶段组合相机与视角。

## 工作机制

HO3Dv3-Mv 的 frame tree 对 `train` 与 `evaluation` origin 统一；两者的值来源可不同，但 group/dataset hierarchy 相同。`frame_timestamps` 是可选后处理节点，读取端仍仅以 `camera` 的实际节点形态判断 layout。

```text
compact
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
packed
/
├── metadata/                           与 compact 相同
└── <original_split>/<sequence>/rgb/<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand                            float32 (125,)
    └── obj                             float32 (18,)
```

1. builder 读取源 packed GroundTruth、五视角相机顺序和所选 capture，建立独立的 sequence、view、frame global identity 及 multiview split。
2. 对 train-origin frame，builder 直接整理统一 hand payload；对 evaluation-origin frame，保留 evaluation `joint3d`，并以对应 train sibling 与相对外参解析得到 MANO pose、shape 和 translation。
3. 统一 record 同时写入两种 layout，split 文件仅记录被选中的完整 frame key。
4. reader 根据实际 `camera` 节点选择物理 decoder，随后为调用方输出独立 HO3Dv3-Mv 的 `camera`、`hand` 和 `obj` 真值。
## 设计取舍

- 使用独立 artifact 和 split，使五视角语义不依赖官方 HO3Dv3 的 owner-specific reader；代价是 builder 需要显式转换相机相关的手部参数。
- evaluation 的 joints 保持其原生真值，同时只补齐消费统一表示所需的 MANO 参数，避免把原始 evaluation payload 改写为 train 标注。
- `compact` 与 `packed` 共存但由 reader 归一化，使批量承载选择不会改变五视角时间和 identity 语义。

## 实现依据

- `data/scripts/build_h5_annotations_HO3Dv3_Mv.py`：支持读取 HO3Dv3 packed 输入、建立独立 multiview record/split，并为 evaluation-origin frame 解析补齐统一手部表示。
- `data/HO3Dv3_Mv/dataset_reader_h5.py`：支持 compact/packed 选择和 HO3Dv3-Mv native GroundTruth 解码。
- `data/HO3Dv3_Mv/dataset_index.py`：支持独立 split、global row 与五视角 membership 视图。

## 相关文档

- [HO3Dv3-Mv 代码地图](../../../maps/data/HO3Dv3_Mv/directory-map.md)：说明独立 reader、index 和五视角 membership 的责任边界。
- [HO3Dv3 代码地图](../../../maps/data/HO3Dv3/directory-map.md)：说明作为输入的官方 GroundTruth owner 边界。
