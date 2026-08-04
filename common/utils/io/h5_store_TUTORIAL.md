# HDF5 Store 使用指南：原理、性能与 `h5_store.py` 实践

本文介绍 HDF5 的基本工作原理、它相对 `.pkl` / `.npz` 的优势，以及如何正确使用 `VUALT/common/utils/io/h5_store.py` 中的 API，来发挥 HDF5 的层级组织、局部读取、chunked storage、压缩、可追加写入和 metadata 管理能力。

> 实现细节和参数契约以 `h5_store.py` 的 docstring 为准。本文侧重解释“为什么这样用”和“什么场景该选哪个 API”。

阅读路径建议：

1. 先读「什么时候用 HDF5」和「核心心智模型」建立对文件结构和 `h5_store.py` 设计意图的整体认识。
2. 按「推荐的数据 Schema」和「实用模式」开始动手。
3. 需要优化存储布局或读写吞吐时再读「DatasetCreationOptions 调参指南」。
4. 需要保证产物安全或排查问题时参考最后三章。

---

## 1. 什么时候用 HDF5

HDF5 不是单纯的“把 Python dict 存到文件里”。它更像一个面向科学计算数据的轻量文件系统：一个 `.h5` 文件内部可以包含目录、数组、元数据和可优化的磁盘布局。

| 格式 | 适合场景 | 主要限制 |
|---|---|---|
| `.pkl` | 临时保存复杂 Python 对象、快速实验快照 | Python-specific；加载不可信文件有安全风险；通常需要整体反序列化 |
| `.npz` | 保存少量 NumPy 数组，一次性读写 | 本质是 zip 里的多个 `.npy`；复杂层级、局部更新和大规模随机读取能力有限 |
| `.h5` | 大规模数组、多字段数据集、训练缓存、跨语言科研数据 | 需要设计 dataset 形状、chunk、压缩和读取方式 |

在本仓库中，HDF5 特别适合以下数据：

- 多视角图像、特征、2D/3D joints、MANO 参数、相机内外参。
- 离线生成的训练缓存或评估结果。
- 需要按 sample、frame、view 或 batch 局部读取的大数组。
- 需要持续追加生成的数据，例如虚拟 MANO bank、候选池、预测结果流。

API 的使用边界很简单：

- **小型实验快照**（一个轻量 summary、debug 输出）：用整树 API `save_h5_tree()` / `load_h5_tree()` 即可。
- **大型数据**（训练缓存、评估导出、持续追加的数据流）：用显式 store API `create_h5_file()` / `open_h5_readonly()` / `open_h5_readwrite()`、`DatasetCreationOptions`、`read()` / `read_direct()` / `append()`，配合第 5 章的存储布局调参。

本文第 4 章会给出按场景分类的完整范式。

---

## 2. 核心心智模型

这一章建立两件事：HDF5 文件内部的结构，以及 `h5_store.py` 在其上做的设计约定。理解这两个之后，后续的 API 选择和调参才有依据。

### 2.1 File、Group、Dataset、Attrs

一个 HDF5 文件内部有四个最常用概念：

| 概念 | 类比 | 应该放什么 |
|---|---|---|
| file | 一个容器文件 | 整个数据集或结果包 |
| group | 目录 | 组织层级，例如 `/mano`、`/camera`、`/predictions` |
| dataset | typed ndarray | 真正的大数组，例如 `[N, 21, 3]` 的 joints3d |
| attrs | 文件、group 或 dataset 上的 metadata | 单位、坐标系、joint order、创建信息、版本号 |

可以把一个 `.h5` 文件理解成“一个文件里嵌入了一棵轻量目录树”。这棵树的每个节点可以挂 metadata，每个叶子 dataset 则保存真正的数据块。

- `/`：file root，也就是整个 `.h5` 文件的根节点。
  - 可以直接挂全局 attrs，例如 `schema_version`、`dataset_name`、`created_by`。
  - 可以包含多个 group 或 dataset。
- `/annotation`、`/mano`、`/camera`：group，类似文件夹。
  - group 用来组织命名空间，不应该把大数组塞进 attrs。
  - group 自己也可以有 attrs，例如 `joint_order="MANO"` 或 `space="camera"`。
- `/annotation/joints3d`：dataset，类似“有 dtype 和 shape 的数组文件”。
  - dataset 有固定的 `dtype`、`shape`、存储布局和 filter 配置。
  - dataset 可以连续存储（contiguous），也可以分 chunk 存储（chunked）。两者都支持 slice 局部读取；chunked layout 主要决定局部 IO 粒度，并且是压缩、`resize()` / `append()` 的前提。**详细的 chunk / 压缩原理见第 5 章**，本章只建立概念。
  - dataset 可以有 attrs，例如 `unit="meter"`、`layout="N,21,3"`。
- attrs：metadata，类似贴在 file/group/dataset 上的小标签。
  - 适合小而稳定的描述信息。
  - 不适合保存大数组、长列表或频繁变动的数据。

用 markdown 列表表达一份多视角手部缓存，可以是：

- `/`
  - attrs
    - `schema_version = 1`
    - `dataset_name = "DexYCB"`
    - `joint_order = "MANO"`
  - `/image`
    - attrs
      - `color_space = "RGB"`
    - `/image/rgb`
      - dataset: `[N, V, H, W, C] uint8`
      - attrs: `layout = "N,V,H,W,C"`
  - `/annotation`
    - `/annotation/joints2d`
      - dataset: `[N, V, 21, 2] float32`
      - attrs: `space = "image"`、`unit = "pixel"`
    - `/annotation/joints3d`
      - dataset: `[N, 21, 3] float32`
      - attrs: `space = "camera"`、`unit = "meter"`
  - `/mano`
    - `/mano/pose`
      - dataset: `[N, 48] float32`
    - `/mano/beta`
      - dataset: `[N, 10] float32`
  - `/camera`
    - `/camera/K`
      - dataset: `[N, V, 3, 3] float32`
    - `/camera/extrinsics`
      - dataset: `[N, V, 4, 4] float32`

注意这里的 HDF5 `dataset` 不是机器学习语境里的一整个训练集，而是一个具名数组节点。一个训练集通常对应一个 `.h5` 文件、一组 `.h5` shard，或一个 group tree；其中每个字段分别是一个 HDF5 dataset。

### 2.2 Dataset 是 typed array，不是 Python object

HDF5 dataset 有固定 `shape` 和 `dtype`。例如：

```python
h5.create_dataset("joints3d", shape=(num_samples, 21, 3), dtype=np.float32)
```

这意味着：

- 数值数组是 HDF5 最擅长的 payload。
- 字符串、`None`、list、tuple 等 Python 类型需要额外约定才能 round-trip。
- 任意 Python object 不应直接写入大规模数据路径。

`h5_store.py` 已经为常用 Python 类型添加了 `_h5store_kind` 和 `_h5store_python_type` metadata，方便 `load_h5_tree()` 还原类型。支持的类型与存储方式见第 2.5 节。但性能关键路径仍应尽量使用规则的数值数组。

### 2.3 意图驱动的构造器

`h5_store.py` 的第一个设计目标是**防止误用裸 `h5py.File(path, "w")` 截断文件**。因此它提供意图明确的构造器，而不是让调用方记住 h5py 的 mode 字符串：

| API | 意图 | 底层模式 |
|---|---|---|
| `open_h5_readonly(path)` | 只读访问 | `"r"` |
| `create_h5_file(path)` | 新建文件，已存在则报错 | `"x"` |
| `open_h5_readwrite(path)` | 打开已有文件并就地修改 | `"r+"` |
| `atomic_replace_h5(path)` | 写临时文件，成功后原子替换 | temp `"w"` + `os.replace` |
| `save_h5_tree(path, ..., overwrite=True)` | 整树写入并原子覆盖 | 内部使用 `AtomicH5Writer` |

不要在业务代码里手写 `h5py.File(path, "w")`。如果你想创建新文件，用 `create_h5_file()`；如果你想替换完整产物，用 `atomic_replace_h5()` 或 `save_h5_tree(..., overwrite=True)`。

### 2.4 Payload 与 Metadata 分离

这是 `h5_store.py` 贯穿全文的核心约定：

- **payload 数据写成 group / dataset。**
- **metadata 写成 attrs。**
- `load_h5_tree()` 和 `read_h5_tree()` **只返回 payload，不返回 attrs**。

也就是说，attrs 不会混进 `load_h5_tree()` 返回的 payload dict。这样 payload 只包含可批量读取的数据，metadata 只描述数据，互不污染。

```python
with create_h5_file(path) as h5:
    h5.create_dataset(
        "joints3d", data=joints3d, attrs={"space": "camera", "joint_order": "MANO"}
    )

with open_h5_readonly(path) as h5:
    values = h5.read("joints3d")  # payload
    meta = h5.read_attrs("joints3d")  # metadata，单独读
```

### 2.5 类型 Round-trip 的边界

`h5_store.py` 支持：

| Python 值 | 存储方式 | 读回 |
|---|---|---|
| 数值 `np.ndarray` | HDF5 dataset | `np.ndarray` |
| torch-like tensor | 先转 CPU NumPy | `np.ndarray` |
| `int` / `float` / `bool` / `complex` | 标量 dataset | Python scalar |
| `str` | UTF-8 string dataset | `str` |
| `bytes` | `np.void` blob | `bytes` |
| `None` | 占位 dataset + kind attr | `None` |
| list / tuple | 尽量转 ndarray | list / tuple |
| unsupported object | 默认报错 | 可选 JSON |

默认 `object_policy="error"` 是有意设计：它避免把任意 Python object 隐式塞进 HDF5，尤其避免重走 pickle 的安全和可移植性问题。只有很小、明确可 JSON 序列化的配置数据才建议用 `object_policy="json"`。

### 2.6 Finalized 协议

可写 store 打开时若根属性缺失，会初始化 `_h5store_finalized=False`。

正常退出时会把 `_h5store_finalized` 置为 `True`。这个标记让 `h5_store.py` 能在原子提交前区分“完整写完的产物”和“中途崩溃留下的半文件”，配合原子替换保证产物安全。普通 `open_h5_readonly()` / `load_h5_tree()` 目前不会自动拒绝未 finalized 文件；具体流程见第 6 章。

---

## 3. 推荐的数据 Schema

基于第 2 章的 payload/metadata 分离约定，下面是一个适合 MultiviewAmbiHand 风格数据的 schema 示例。

```text
/
├── index
│   ├── sequence_id          [N] string or int
│   ├── frame_id             [N] int64
│   └── is_right             [N] bool
├── image
│   └── rgb                  [N, V, H, W, C] uint8
├── annotation
│   ├── joints2d             [N, V, 21, 2] float32
│   ├── joints3d             [N, 21, 3] float32
│   └── valid_mask           [N, V, 21] bool
├── mano
│   ├── pose                 [N, 48] float32
│   ├── beta                 [N, 10] float32
│   └── transl               [N, 3] float32
└── camera
    ├── K                    [N, V, 3, 3] float32
    ├── extrinsics           [N, V, 4, 4] float32
    └── distortion           [N, V, D] float32
```

组织原则：

- **一个逻辑字段一个大 dataset**，用第 0 维表示 sample 或 frame。不要把每个 sample 写成独立 dataset（例如 `/sample_000001/joints3d`），那会产生大量小对象、metadata 开销高，随机读取也不一定更快。
- payload 只包含可批量读取的数据，metadata 只描述数据，不污染 `load_h5_tree()` 返回的 payload dict。

推荐 attrs：

```python
h5.set_attrs(
    "/",
    {
        "schema_version": 1,
        "dataset_name": "DexYCB",
        "joint_order": "MANO",
        "coordinate_convention": "project-specific",
    },
)

h5.set_attrs("annotation/joints3d", {"space": "camera", "unit": "meter"})

h5.set_attrs("image/rgb", {"layout": "N,V,H,W,C", "color_space": "RGB"})
```

---

## 4. 实用模式

本章按场景给出五个完整、可直接复制的范式，覆盖绝大多数使用需求。每个范式都自包含（含必要 import）。掌握这五个范式，基本就能在本仓库中安全、清晰地使用 HDF5。

末尾附一张 API 速查表，方便对号入座；完整的字段级速查见第 8 章。

### 4.1 小型快照：`save_h5_tree()` / `load_h5_tree()`

适合：

- 模型一次 forward 的 debug 输出。
- 小型配置和统计结果。
- 单个实验的轻量 summary。

```python
from pathlib import Path

import numpy as np

from common.utils.io import save_h5_tree, load_h5_tree

path = Path("output/debug_prediction.h5")
payload = {
    "pred_pose": np.zeros((2, 48), dtype=np.float32),
    "score": np.array([0.8, 0.7], dtype=np.float32),
    "source": "TwoStageEstimator",
    "meta": {"dataset": "DexYCB", "num_views": 3},
}

save_h5_tree(path, payload, overwrite=True, object_policy="json")
restored = load_h5_tree(path)
```

> 注意：`load_h5_tree()` 会递归读取整棵树，适合小文件，**不适合**大型训练缓存。大文件请用 4.2 的显式 dataset API。

### 4.2 大型缓存：显式 `create_dataset()`

大型数据建议一开始就设计 schema、shape、dtype、chunk 和 attrs。

```python
from pathlib import Path

import numpy as np

from common.utils.io import DatasetCreationOptions, create_h5_file

path = Path("cache/hand_train_cache.h5")
num_samples = 100_000
num_views = 4

with create_h5_file(path) as h5:
    h5.set_attrs(
        "/", {"dataset_name": "DexYCB", "schema_version": 1, "joint_order": "MANO"}
    )

    h5.create_dataset(
        "joints3d",
        shape=(num_samples, 21, 3),
        dtype=np.float32,
        options=DatasetCreationOptions(
            chunks=(512, 21, 3), compression="lzf", shuffle=True
        ),
        attrs={"space": "camera", "unit": "meter"},
    )

    h5.create_dataset(
        "joints2d",
        shape=(num_samples, num_views, 21, 2),
        dtype=np.float32,
        options=DatasetCreationOptions(
            chunks=(256, num_views, 21, 2), compression="lzf", shuffle=True
        ),
        attrs={"space": "image", "unit": "pixel"},
    )

    h5.require_group("mano")
    h5.create_dataset(
        "mano/pose",
        shape=(num_samples, 48),
        dtype=np.float32,
        options=DatasetCreationOptions(chunks=(1024, 48), compression="lzf"),
    )
    h5.create_dataset(
        "mano/beta",
        shape=(num_samples, 10),
        dtype=np.float32,
        options=DatasetCreationOptions(chunks=(1024, 10), compression="lzf"),
    )
```

这里的 chunk 是示例，不是通用最优值。真实项目应根据 DataLoader 的 batch size、随机访问模式、磁盘速度和 CPU 解压成本做小规模 benchmark（调参方法见第 5 章）。

### 4.3 训练时按切片读取

Dataset 已经按 `[N, ...]` 组织时，训练读取应只取需要的样本，不要把整棵树物化进内存。

```python
import numpy as np

from common.utils.io import open_h5_readonly

indices = np.array([10, 11, 12, 13])

with open_h5_readonly(path) as h5:
    joints3d = h5.read("joints3d", indices)
    pose = h5.read("mano/pose", indices)
```

`h5.read(path, selection)` 会把 `selection` 直接交给 h5py，所以不用必须写成 `np.s_[]`：普通 `slice`、`np.s_[]`、递增且不重复的 Python list / NumPy index array 都可以。需要注意的是，h5py fancy indexing 要求索引递增且不重复；如果 DataLoader 给出无序随机 batch，应先排序读取，再按反向索引恢复原顺序，或者调整 sampler 让读取更接近连续块。

如果是连续 batch，优先使用 slice，它通常比 fancy indexing 更友好，因为更容易命中少量连续磁盘区域或少量 chunk：

```python
with open_h5_readonly(path) as h5:
    joints3d = h5.read("joints3d", np.s_[1024:1280])
```

如果读取路径非常热，可以预分配目标数组，用 `read_direct()` 减少中间分配（适合固定 shape 的高频读取）：

```python
import numpy as np

from common.utils.io import open_h5_readonly

batch = np.empty((256, 21, 3), dtype=np.float32)

with open_h5_readonly(path) as h5:
    h5.read_direct("joints3d", batch, source_sel=np.s_[0:256])
```

普通脚本用 `read()` 通常更简单。

### 4.4 流式生成：未知长度时用 `append()`

生成缓存时，如果总样本数未知，可以创建第 0 维可扩展的 dataset。

```python
import numpy as np

from common.utils.io import DatasetCreationOptions, create_h5_file

with create_h5_file(path) as h5:
    h5.create_dataset(
        "joints3d",
        shape=(0, 21, 3),
        dtype=np.float32,
        options=DatasetCreationOptions(
            chunks=(512, 21, 3), maxshape=(None, 21, 3), compression="lzf"
        ),
    )

    for block in generated_blocks:
        h5.append("joints3d", block, axis=0, flush=False)

    h5.flush()
```

`flush=False` 可以减少每次 append 后的同步开销。上下文正常退出时也会 flush，但长时间生成任务可以按自己的 checkpoint 节奏显式 flush。

### 4.5 局部更新与完整产物替换

**就地修改已有文件的一部分**，用 `open_h5_readwrite()`：

```python
import numpy as np

from common.utils.io import open_h5_readwrite

with open_h5_readwrite(path) as h5:
    corrected = np.zeros((32, 21, 3), dtype=np.float32)
    h5.write("joints3d", corrected, np.s_[1000:1032], flush=True)
```

> 就地修改不是原子替换。如果你是在写**最终产物**，优先用下面的原子替换。

**原子替换完整产物**（评估结果、预测导出、缓存构建完成后）：

```python
import numpy as np

from common.utils.io import DatasetCreationOptions, atomic_replace_h5

with atomic_replace_h5("output/predictions.h5") as h5:
    h5.create_dataset(
        "coarse/joints3d",
        data=coarse_joints3d.astype(np.float32),
        options=DatasetCreationOptions(chunks=(512, 21, 3), compression="lzf"),
    )
    h5.create_dataset(
        "score",
        data=scores.astype(np.float32),
        options=DatasetCreationOptions(chunks=(4096,), compression="lzf"),
    )
```

如果 with 块中抛异常，旧的 `output/predictions.h5` 不会被替换。

### 4.6 API 速查表

| 需求 | 推荐 API |
|---|---|
| 保存一个小型实验结果 dict | `save_h5_tree()` |
| 读取一个小型实验结果 dict | `load_h5_tree()` |
| 创建大型训练缓存 | `create_h5_file()` + `create_dataset()` |
| 替换完整输出文件 | `atomic_replace_h5()` |
| 打开已有文件局部修改 | `open_h5_readwrite()` |
| 训练时读取样本 | `open_h5_readonly()` + `read(path, selection)`；随机 fancy index 需递增且不重复 |
| 避免额外分配目标数组 | `read_direct()` |
| 批量写入已有大 dataset | `write()` / `write_direct()` |
| 持续追加样本 | `DatasetCreationOptions(maxshape=..., chunks=...)` + `append()` |
| 读取 metadata | `read_attrs()` |
| 获取 lazy handle 自己控制切片 | `get_dataset()` |

> 整树工具 `save_h5_tree()` / `load_h5_tree()` / `write_h5_tree()` / `read_h5_tree()` 的定位是方便、小型、结构化快照。大型数组读写请回到显式 dataset API。

---

## 5. DatasetCreationOptions 调参指南

`DatasetCreationOptions` 控制的是“新建 dataset 时的磁盘布局、filter 和 chunk cache”。它不是读取参数，也不会在读取时动态改变已有 dataset 的布局。

本章中的示例默认已经执行 `import numpy as np`。

在 `h5_store.py` 中需要特别记住三点：

- `create_dataset(..., options=...)` 会把这些选项转发给 `h5py.Group.create_dataset()`。
- `require_dataset(..., options=...)` 只有在 dataset 不存在、需要新建时才会使用这些选项；如果 dataset 已存在，已有布局不会被修改。
- 标量 dataset 的 shape 是 `()`，HDF5 不允许对标量使用 chunk/filter；因此 `_dataset_kwargs()` 会对标量忽略 `DatasetCreationOptions`。

### 5.1 字段总览

| 字段 | 控制什么 | 设置后有什么影响 | 常见设置建议 |
|---|---|---|---|
| `chunks` | chunked storage 的块形状 | 决定 chunked dataset 的局部 IO 粒度、压缩单位、append/resize 能力 | 需要压缩、append/resize 或优化随机局部读取时显式设置；从常见 batch 或时间窗口开始 |
| `maxshape` | 每个维度可扩展到的最大 shape | 允许 `resize()` / `append()`；会要求 chunked layout | 未知长度数据用 `(None, ...)`；固定数据不设 |
| `compression` | 压缩 filter | 省磁盘和 IO 带宽，但读写要解压/压缩 | 热路径优先测试 `None` 或 `"lzf"`；归档可用 `"gzip"` |
| `compression_opts` | 压缩器参数 | 调整压缩率和 CPU 成本 | `gzip` 常用 1 到 4 起步；`lzf` 通常不需要 |
| `shuffle` | 字节重排 filter | 常能提升整数/浮点数组压缩率 | 配合压缩使用，尤其是数值数组 |
| `fletcher32` | chunk checksum | 读取时可检测部分数据损坏 | 长期归档或跨机器传输可开；训练临时缓存通常不开 |
| `fillvalue` | 未写入区域的默认值 | resize 后的新区域或未初始化区域会返回该值 | 预分配后分批写入时可设 `0`、`False` 或 `np.nan` |
| `rdcc_nbytes` | raw data chunk cache 字节数 | 影响同一 dataset 的 chunk 复用 | 只有确认 cache 抖动时再调 |
| `rdcc_nslots` | chunk cache hash 槽数 | 槽太少会增加 hash 冲突 | 通常配合 `rdcc_nbytes` 调大 |
| `rdcc_w0` | chunk cache 淘汰策略权重 | 控制已完整读写 chunk 是否更容易被淘汰 | 顺序扫描可偏高；重复访问可偏低或保持默认 |

### 5.2 `chunks`：最重要的性能参数

chunk 是 HDF5 在磁盘上读写和压缩 chunked dataset 的最小数据块。**chunked dataset 读取一个元素并不意味着只从磁盘拿一个元素，而是会读入它所在的整个 chunk；压缩 dataset 还会解压整个 chunk。** 这是 chunked 与 contiguous storage 的核心区别。contiguous dataset 同样可以 slice 局部读取；chunked layout 不是 slice 语义的前提，但会强烈影响局部读取效率，并且是压缩、`maxshape` / `resize()` / `append()` 的前提。

设置 `chunks` 时先问两个问题：

1. 训练或评估时最常读什么 selection？
2. 这个 selection 会命中多少个 chunk？

原则：一个常见读取请求应该命中尽量少的 chunk，同时单个 chunk 不要过大。可以用下面的公式估算 chunk 大小：

```python
chunk_bytes = np.prod(chunks) * np.dtype(dtype).itemsize
```

经验起点：

| Dataset 形状 | 常见读取 | 起步 chunk | 说明 |
|---|---|---|---|
| `[N, 21, 3]` joints3d | batch samples | `(256, 21, 3)` 或 `(512, 21, 3)` | 标签数组很小，chunk 可接近 batch 或数个 batch |
| `[N, V, 21, 2]` joints2d | batch samples, all views | `(128, V, 21, 2)` 或 `(256, V, 21, 2)` | 保留完整 view/joint 维度，沿 sample 维切块 |
| `[N, D]` feature | batch samples | `(256, D)` 或 `(512, D)` | 如果 `D` 很大，先降低 sample 维 chunk |
| `[N, V, H, W, C]` image | batch samples | 从 `(8, V, H, W, C)` 或 `(16, V, H, W, C)` 起测 | 图像 chunk 很容易过大，必须 benchmark |
| `[T, ...]` temporal sequence | 连续时间窗口 | 让 chunk 覆盖常用 window 长度 | 例如 window 是 64，可以从 `chunks=(64, ...)` 起测 |

不要盲目使用 `chunks=True`。h5py auto-chunking 可作为临时方案，但生产训练缓存最好显式指定，因为 auto-chunking 不知道 DataLoader 的 batch size、随机访问模式和字段语义。

也不要默认把每个 sample 作为一个 chunk。`chunks=(1, 21, 3)` 对单样本随机访问看似直观，但 batch 读取会触发大量小 chunk，metadata 和 cache 压力会变大。真实训练通常要在 `(1, ...)`、`(batch, ...)`、`(multi_batch, ...)` 之间做小规模 benchmark。

### 5.3 `maxshape`：决定能否 resize 和 append

`maxshape` 描述每个轴最多能扩展到多大。它的 rank 必须和 dataset `shape` 一致，其中某个轴写 `None` 表示该轴不设上限。

未知样本数、边生成边写入时：

```python
DatasetCreationOptions(chunks=(512, 21, 3), maxshape=(None, 21, 3))
```

这表示第 0 维可以追加，后面的 `[21, 3]` 固定。`append("joints3d", block, axis=0)` 会检查 block 的非追加维度必须仍然是 `[21, 3]`。

固定大小缓存不需要 `maxshape`。如果你已经知道 `N`，且不需要后续 `append()`，不要为了“保险”给所有字段都设 `maxshape=(None, ...)`，因为它会引入 chunked layout 和额外 metadata。

### 5.4 `compression` 与 `compression_opts`：空间和 CPU 的交换

压缩可以减少磁盘占用和磁盘读取量，但写入时要压缩，读取时要解压。训练热路径里，如果 CPU 解压成为瓶颈，压缩反而会让 DataLoader 变慢。

速度优先的训练缓存：

```python
DatasetCreationOptions(chunks=(512, 21, 3), compression="lzf", shuffle=True)
```

空间优先的归档或离线结果：

```python
DatasetCreationOptions(
    chunks=(512, 21, 3), compression="gzip", compression_opts=4, shuffle=True
)
```

建议：

- `compression=None`：不压缩。适合磁盘空间不紧张、读取速度优先、随机访问很频繁的热数据。
- `compression="lzf"`：速度优先的轻量压缩。常作为训练缓存的第一选择之一。
- `compression="gzip"`：压缩率通常更好，但 CPU 成本更高。适合归档、发布、离线分析或磁盘紧张场景。
- `compression_opts`：对 `gzip` 是压缩等级，数值越高通常压缩越慢。训练热路径不要默认上高等级 gzip。

HDF5 的压缩以 chunk 为单位生效，所以压缩策略必须和 `chunks` 一起设计。chunk 太小会降低压缩率并增加 metadata 开销；chunk 太大则会让小切片读取时解压过多无关数据。

### 5.5 `shuffle`：常见数值数组的低成本辅助 filter

`shuffle=True` 会在压缩前重排每个元素的字节，让相邻字节更容易被压缩器利用。对 `float32`、`int32`、`uint16` 这类规则数值数组，常常可以改善压缩率。

推荐用法：

```python
DatasetCreationOptions(chunks=(512, 48), compression="lzf", shuffle=True)
```

如果没有启用压缩，`shuffle` 本身通常没有实际收益。对已经压缩过的图像字节流、随机噪声或高熵特征，收益可能很小，需要实测。

### 5.6 `fletcher32`：数据损坏检测，不是加速选项

`fletcher32=True` 会给每个 chunk 增加 checksum。读取时如果 checksum 不匹配，HDF5 可以报错，帮助发现文件损坏。

适合：

- 长期保存的实验结果。
- 需要跨机器、跨文件系统传输的数据。
- 生成成本高、不容易重新构建的数据。

不太适合：

- 临时训练缓存。
- 可以随时重建的中间文件。
- 极端追求读写吞吐的 DataLoader 热路径。

示例：

```python
DatasetCreationOptions(
    chunks=(512, 21, 3), compression="lzf", shuffle=True, fletcher32=True
)
```

### 5.7 `fillvalue`：预分配和 resize 后的默认值

`fillvalue` 用来指定未写入区域的默认值。例如你先创建完整大小 dataset，再分批写入，尚未写入的位置会读出 fill value。

常见例子：

```python
DatasetCreationOptions(chunks=(512, 21, 3), fillvalue=np.nan)
```

用途：

- 浮点标签可以用 `np.nan` 标记“还没有写入”或“无效”。
- mask 可以用 `False`。
- score 可以用 `-1.0` 或 `np.nan`，取决于下游是否允许 NaN。

不要依赖 `fillvalue` 表示复杂状态。复杂状态应该显式存一个 mask、valid flag 或 index dataset。

### 5.8 `rdcc_*`：raw data chunk cache，高级调参项

`rdcc_nbytes`、`rdcc_nslots`、`rdcc_w0` 控制 HDF5 raw data chunk cache。它们只对 chunked dataset 有意义，目标是减少同一 dataset 的 chunk 重复读写和 cache 冲突。

需要特别注意：在当前 `h5_store.py` 中，这三个参数是通过 `create_dataset()` / `require_dataset()` 传给 h5py 的 dataset access property list，不是持久化到文件里的 dataset layout。它们会影响当前打开句柄创建或访问该 dataset 时的 chunk cache；文件关闭后，后续 `open_h5_readonly()` 重新打开不会自动继承这里设置过的 `rdcc_nslots` / `rdcc_w0`。因此它们是高级临时调参项，不应作为训练读取性能的第一手段。

字段含义：

- `rdcc_nbytes`：cache 最多占用多少字节。要能容纳常用工作集中的若干 chunk。
- `rdcc_nslots`：cache hash 表槽数。槽太少时，不同 chunk 会频繁冲突。
- `rdcc_w0`：chunk 淘汰策略权重，范围是 `[0, 1]`。值越高，已经完整读写过的 chunk 越容易被淘汰；值越低，策略越接近普通 LRU。

只有当你已经确认瓶颈来自 chunk cache 抖动时才需要调这些参数。大多数情况下，优先级应该是：

1. 改 `chunks`，让常见 selection 命中更少 chunk。
2. 改 `compression`，避免 CPU 解压成为瓶颈。
3. 改 DataLoader 读取策略，例如连续 slice、排序 indices、按 shard 采样。
4. 最后再调 `rdcc_*`。

一个可能的读取复用场景：

```python
DatasetCreationOptions(
    chunks=(256, 2048),
    compression="lzf",
    rdcc_nbytes=128 * 1024 * 1024,
    rdcc_nslots=10007,
    rdcc_w0=0.25,
)
```

这个例子只适合当前写入或当前句柄访问阶段中“多个 batch 会反复访问相邻或重叠 chunk”的情况。对于几乎只顺序扫一遍的任务，增大 cache 未必有收益；对于训练读端，如果确实需要稳定调大 reopen 后的 chunk cache，当前 wrapper 还需要额外暴露读端 dataset access 参数。

### 5.9 常见配置组合

固定大小、主要整文件或大段连续读取：

```python
DatasetCreationOptions()
```

如果不需要压缩、append 或 resize，默认 contiguous layout 往往简单且快。

训练热路径标签或特征，想兼顾空间和速度：

```python
DatasetCreationOptions(chunks=(512, 21, 3), compression="lzf", shuffle=True)
```

未知长度、边生成边追加：

```python
DatasetCreationOptions(
    chunks=(512, 21, 3), maxshape=(None, 21, 3), compression="lzf", shuffle=True
)
```

归档或磁盘空间紧张：

```python
DatasetCreationOptions(
    chunks=(512, 21, 3),
    compression="gzip",
    compression_opts=4,
    shuffle=True,
    fletcher32=True,
)
```

预分配后分批写入，并希望未写区域可识别：

```python
DatasetCreationOptions(chunks=(512, 21, 3), fillvalue=np.nan)
```

### 5.10 选择 `DatasetCreationOptions` 的实际流程

推荐按这个顺序设计：

1. 先确定 schema：每个字段的 path、shape、dtype、单位和坐标系。
2. 判断是否需要 `append()` 或 `resize()`。需要就设置 `maxshape` 和 `chunks`。
3. 判断主要读取模式：整文件、连续 slice、随机 batch、时间窗口、按 view 读取。
4. 根据读取模式设置 `chunks`，让常见请求命中少量 chunk。
5. 根据空间和 CPU 预算选择 `compression`，训练热路径从 `None` 或 `"lzf"` 起测。
6. 数值数组配合压缩时试 `shuffle=True`。
7. 长期保存或跨机器传输再考虑 `fletcher32=True`。
8. 只有 chunk cache 明确成为瓶颈时才调 `rdcc_*`。

最终必须用代表性 workload 做小规模 benchmark。HDF5 的性能不是由某个单独参数决定的，而是由 dataset shape、chunk shape、selection 模式、压缩器、磁盘和 CPU 一起决定。

---

## 6. 进阶：原子写入、SWMR 与安全

这一章覆盖产物安全相关的进阶用法：原子替换的完整流程、SWMR 的边界，以及 `object_policy` 与安全性的关系。

### 6.1 原子替换的完整流程

`atomic_replace_h5()` 保证“写产物时即使中途异常，旧文件也不会被破坏”，它的内部流程是：

1. 在目标目录创建临时 `.tmp` 文件（`tempfile.mkstemp`）。
2. 在临时文件里写完整个 HDF5 文件。
3. flush 并 fsync 临时文件。
4. 提交前校验它是有效且 finalized 的 h5_store（`_validate_h5`：检查 HDF5 容器 + finalized 标记）。
5. 用 `os.replace` 原子替换目标文件。
6. fsync 目标目录（保证 rename 持久化）。

`save_h5_tree(..., overwrite=True)` 内部也是走 `AtomicH5Writer`，所以同样安全。`create_h5_file()` 则是另一种保证：它在 `"x"` 模式下，若上下文抛异常会删除刚写了一半的文件，不会留下孤儿。需要注意的是，finalized 标记主要用于这个原子提交流程；普通读端 API 目前不把它作为强制校验条件。

实操要点：

- **写最终产物用 `atomic_replace_h5()` 或 `save_h5_tree(..., overwrite=True)`**，这样旧文件始终可用。
- **就地改一部分用 `open_h5_readwrite()`**，但要清楚它不是原子替换；中途崩溃可能让目标文件处于半写状态。

### 6.2 SWMR 的边界

`open_h5_readonly(path, swmr=True)` 只配置**读端** SWMR。写端需要在合适时机切换 SWMR 模式并按 HDF5 的限制组织写入。**本模块没有自动启用写端 SWMR。**

如果你只是想多进程同时读一个静态产物，普通只读打开就够了；不要误以为加 `swmr=True` 就能无成本获得并发写。

### 6.3 `object_policy` 与安全

默认 `object_policy="error"` 是有意设计：它避免把任意 Python object 隐式塞进 HDF5，尤其避免重走 pickle 的安全和可移植性问题。只有很小、明确可 JSON 序列化的配置数据才建议用 `object_policy="json"`；大数据应转成规则数值数组。

---

## 7. 错误排查与反模式

本章把两类内容放在一起：先用错误对照表快速定位症状，再列常见反模式提醒“不要这样写”。

### 7.1 常见错误对照

| 错误 | 常见原因 | 解决 |
|---|---|---|
| `FileExistsError` | `save_h5_tree()` 不带 `overwrite` 且文件已存在 | 确认后加 `overwrite=True`，或改用新路径 |
| `FileExistsError` from `create_h5_file()` | 目标文件已存在 | 新建用新路径，更新用 `open_h5_readwrite()`，完整替换用 `atomic_replace_h5()` |
| `ValueError: dataset ... is not resizable` | 对没有 `maxshape` 的 dataset 调 `append()` | 创建时设置 `DatasetCreationOptions(maxshape=..., chunks=...)` |
| `TypeError: Unsupported HDF5 payload value` | payload 含任意 Python object | 小配置可用 `object_policy="json"`；大数据应转成规则数组 |
| `ValueError: ... reserved for h5_store metadata` | 用户 attr 以 `_h5store_` 开头 | 换用非保留 attr 名 |
| 读取速度慢 | chunk 不匹配访问模式，或压缩太重 | 调整 chunk，测试 `lzf` 或无压缩 |
| 内存爆 | 对大文件调用 `load_h5_tree()` | 使用 `open_h5_readonly()` + slice 读取 |
| 读到旧数据或中间文件 | 手写裸 HDF5 写入流程 | 使用 `atomic_replace_h5()` 或 finalized store API |

### 7.2 常见反模式

**对大文件调用 `load_h5_tree()`**

`load_h5_tree("train_cache.h5")` 会递归读取整棵 payload 树，大文件会占用大量内存，也失去 HDF5 局部读取优势。改用：

```python
with open_h5_readonly("train_cache.h5") as h5:
    batch = h5.read("annotation/joints3d", np.s_[start:end])
```

**用一个 `DatasetCreationOptions` 写所有字段**

```python
options = DatasetCreationOptions(chunks=(256, 21, 3), compression="lzf")
save_h5_tree(path, payload, options=options)
```

如果 payload 中既有 `[N, 21, 3]`，又有 `[N, 48]`、标量、字符串或 nested metadata，统一 chunk 不一定适配所有 dataset。大型缓存应逐个 `create_dataset()`，每个字段单独选择 options。`save_h5_tree()` 的 `options` 更适合结构简单、形状一致的小型 payload。

**把 attrs 当作大数据存储**

Attrs 适合小 metadata，不适合大数组。大数组永远应该存成 dataset。

**过度压缩训练热数据**

`gzip` 可以省空间，但可能拖慢训练读取。训练热路径先测试无压缩或 `lzf`。

**每个 sample 一个 dataset**

```text
/samples/000001/joints3d
/samples/000002/joints3d
/samples/000003/joints3d
```

这会产生大量小 dataset。通常应改成：

```text
/annotation/joints3d [N, 21, 3]
```

**忘记 `maxshape`**

`append()` 要求 dataset 可扩展。创建时必须设置 `maxshape`，通常也要设置 `chunks`。

```python
DatasetCreationOptions(chunks=(512, 21, 3), maxshape=(None, 21, 3))
```

---

## 8. 速查：API 索引

一页式 API 速查，便于检索。完整的参数契约以 `h5_store.py` 的 docstring 为准。

### 8.1 构造器

| 构造器 | 用途 | 返回 |
|---|---|---|
| `open_h5_readonly(path, *, swmr=False)` | 只读访问 | `H5ReadOnlyStore`（需 `with` 进入）|
| `create_h5_file(path)` | 新建文件，已存在报错 | `H5ReadWriteStore`（`"x"` 模式）|
| `open_h5_readwrite(path)` | 打开已有文件就地修改 | `H5ReadWriteStore`（`"r+"` 模式）|
| `atomic_replace_h5(path)` | 写临时文件，原子替换 | `AtomicH5Writer`（需 `with` 进入）|

### 8.2 读端方法（`H5ReadOnlyStore`）

```python
with open_h5_readonly(path) as h5:
    ds = h5.get_dataset("joints3d")  # lazy h5py.Dataset
    group = h5.get_group("mano")  # lazy h5py.Group
    full = h5.read("joints3d")  # materialize full dataset
    part = h5.read("joints3d", np.s_[0:32])
    meta = h5.read_attrs("joints3d")
    keys = h5.keys("/")
```

> `to_dict()` 和 `read_h5_tree()` 会物化子树。只在子树较小时使用。

### 8.3 写端方法（`H5ReadWriteStore`）

```python
with create_h5_file(path) as h5:
    h5.require_group("mano")
    h5.create_dataset("mano/pose", shape=(N, 48), dtype=np.float32)
    h5.require_dataset("score", shape=(N,), dtype=np.float32)
    h5.write("score", np.ones((32,), dtype=np.float32), np.s_[0:32])
    h5.append("stream/features", block, axis=0)
    h5.resize("stream/features", axis=0, size=new_size)
    h5.set_attrs("mano/pose", {"rotation": "axis-angle"})
    h5.flush()
```

### 8.4 整树工具

```python
save_h5_tree(path, payload)
payload = load_h5_tree(path)

with create_h5_file(path) as h5:
    write_h5_tree(h5, "debug", payload)

with open_h5_readonly(path) as h5:
    debug_payload = read_h5_tree(h5, "debug")
```

### 8.5 `DatasetCreationOptions` 字段

| 字段 | 类型 | 默认 |
|---|---|---|
| `chunks` | `tuple[int, ...] | bool | None` | `None` |
| `maxshape` | `tuple[int | None, ...] | None` | `None` |
| `compression` | `str | None` | `None` |
| `compression_opts` | `Any` | `None` |
| `shuffle` | `bool` | `False` |
| `fletcher32` | `bool` | `False` |
| `fillvalue` | `Any` | `None` |
| `rdcc_nbytes` | `int | None` | `None` |
| `rdcc_nslots` | `int | None` | `None` |
| `rdcc_w0` | `float | None` | `None` |

逐项含义与调参建议见第 5 章。
