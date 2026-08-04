# DexYCB 真值 HDF5 契约

状态：当前稳定实现。
实现范围：
- `data/scripts/build_h5_annotations_DexYCB.py`
- `data/DexYCB/dataset_reader_h5.py`

## 目的

DexYCB GroundTruth HDF5 将原始相机、手部和物体标注整理为一份可由训练、评估和后续观察 exporter 共同引用的全局真值空间。它让同一个物理帧只拥有一份 native payload，同时允许不同 split 以稳定 row identity 选择自己的成员。

读取端把物理存储差异收敛为同一份 DexYCB native 真值，使调用方不需要因 `compact` 或 `packed` 选择而维护两套数据解释逻辑。

## 背景与约束

- 每个 global row 同时具有完整 `frame_names` key 与 `(seq_idx, view_idx, frame_idx)` 形式的 `frame_indexmap`；split 只是外部成员视图，不重新编号该 identity。
- builder 可以产出 `compact` 和 `packed`。前者保留语义 group，后者将 frame-local 语义块编码为向量；二者都由同一 reader 归一化。
- native GroundTruth 与 AmbiHand 派生的可见性和 finger-pose bank 在物理 payload 中保持分离，避免把上游假设误当作原始相机/手/物体事实。

## 核心原理

这份 artifact 将“事实存储”和“样本成员资格”分开。全局 HDF5 负责帧 payload 与稳定身份，外部 `train`、`val`、`test` 列表只选择 identity。于是不同 split 不需要复制同一个 frame 的相机、手部或物体数据，任意观察 exporter 也能以同一 global row 对齐自己的输出。

`compact`/`packed` 的差异只存在于物理读取边界。reader 通过实际 frame 的 `camera` 节点判定布局，再把相机、手部、物体与派生 AmbiHand 内容转换为一致的 DexYCB native 语义。

## 工作机制

`compact` 的命名节点便于逐字段读取，`packed` 将同一 frame 的语义块编码为向量。两棵树共用 metadata 和完整 frame key；`frame_timestamps` 是可选的后处理 row-aligned dataset，不是 builder 的必写节点。

```text
compact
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
│   ├── jvis                           <源数组> (5,4)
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
packed
/
├── metadata/                           与 compact 相同
├── fromAmbiHand/<subject>/<sequence>/<serial>/color_<frame_id>.jpg/
│   └── annotations                     float32 (25 + 9*sum(H_i),)
└── <subject>/<sequence>/<serial>/color_<frame_id>.jpg/
    ├── camera                          float32 (25,)
    ├── hand                            float32 (167,)
    └── obj                             float32 (1 + 17*O,)
```

1. builder 从各 split 的原始 indexmap 收集 frame record，按完整 frame key 去重并建立全局 sequence、serial 和 row 编号。
2. 同一批全局 record 分别写成两种物理 layout；每个 split 只输出指向完整 frame key 的外部成员列表。native payload 与 `fromAmbiHand` branch 分开，`jvis` 在读取时归一为 bool。
3. reader 打开 artifact 后以首个 frame 的实际 `camera` 物理节点选择对应 codec，读取时恢复统一的 `camera`、`hand` 和 `obj` 真值。
4. `DexycbDatasetIndex` 用外部 split 列表将本地 sample 映射回 global row；native 字段与 `jvis`、finger-pose bank 仍由各自读取路径解释。
## 设计取舍

- 将 split membership 放在外部列表，避免为同一物理帧复制 payload；代价是 reader 与 index 必须始终使用同一 global identity 表。
- 同时保留两种物理布局，使批量读取可以选择紧凑承载，而字段级检查仍可使用显式结构；布局差异被限制在 reader，调用方不应据此改变真值语义。
- native GroundTruth 与 AmbiHand 派生内容分开保存，防止多假设或可见性信息污染原始手物体真值；两类字段的具体存储细节由各自 consumer 拥有。

## 实现依据

- `data/scripts/build_h5_annotations_DexYCB.py`：支持唯一 frame record、global index map、双物理布局和外部 split 文件的写入。
- `data/DexYCB/dataset_reader_h5.py`：支持按实际 `camera` 节点选择 layout，并归一化 DexYCB camera、hand、object 与派生 payload。
- `data/DexYCB/dataset_index.py`：支持以 split frame name 列表建立 local-to-global row 映射。

## 相关文档

- [DexYCB 代码地图](../../../maps/data/DexYCB/directory-map.md)：说明 GroundTruth reader、index 与 frame dataset 的职责边界。
- [HDF5 存储代码地图](../../../maps/common/utils/io/h5_store.py.file-map.md)：说明 artifact 的通用持久化语义。
