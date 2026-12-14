# 用 h5_store 保存快照和逐批数组

从仓库根目录在项目 Python 环境运行。以下两段用临时目录，退出时自动清理。替换或就地修改真实数据前先读[写入方式和失败边界](../../docs/utils/h5-store.md)。

## 小快照整树往返

字典映射到组，数组和标量成为数据集。若只取一部分，直接按路径读取能避免把整棵树载入内存。

```python
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, os.getcwd())
from common.utils.io import load_h5_tree, open_h5_readonly, save_h5_tree

with TemporaryDirectory() as folder:
    path = Path(folder) / "points.h5"
    points = np.arange(12, dtype=np.float32).reshape(4, 3)
    save_h5_tree(path, {"hand": {"points": points}, "label": "right", "score": None})
    restored = load_h5_tree(path)
    np.testing.assert_array_equal(restored["hand"]["points"], points)
    assert restored["score"] is None
    with open_h5_readonly(path) as store:
        print(store.read("label", asstr=True))
        print(store.read("hand/points", selection=np.s_[1:3, 0]))
```

应看到 `right` 和 `[3. 6.]`。树内的每个键只表示一级，不能为空、包含 `/` 或取 `.`、`..`。`read` 的路径可跨级，省略选择器会读整个数据集。`asstr=True` 解码字符串，`astype=` 在读时指定类型，两者互斥。

### 哪些值能恢复

| 写入值 | 用 `load_h5_tree` 或 `read_h5_tree` 读取 |
| --- | --- |
| 数值数组、Tensor | NumPy 数组。Tensor 会脱离计算图并转到 CPU，设备与梯度不保留 |
| 数值标量、字符串、bytes、None | 按叶子类型还原，NumPy 标量可转成 Python 标量。直接 `read` 只读底层表示，例如 None 的占位数值 |
| 规则 list、tuple | 经 NumPy 统一元素类型，恢复外层 list 或 tuple。嵌套类型和混合数值精度可能变化 |
| 字符串数组 | Unicode 按 UTF-8 保存。object 数组须全部是字符串或全部是 bytes，混合对象会报错 |
| 不能直接存成数组的序列等 | 默认 `object_policy="error"`。显式 `"json"` 时被送入 JSON 分支的值须可序列化，按 JSON 类型恢复。混合 object ndarray 仍会报错 |

对已打开的文件可用 `write_h5_tree(store, "group", payload)`。**同名子项整体替换**。若组内已有 `hand/points` 和 `hand/score`，在根写 `{"hand": {"score": 1}}` 会删除旧的 points。只改分数时对已有数据集使用 `store.write("hand/score", 1)`，并确认原数据类型。

## 未知长度时逐批写入

以下沿用首例的导入。设每行保存一帧 21 个关节，每个关节三个米制坐标。新文件先从 0 行开始。

```python
from common.utils.io import DatasetCreationOptions, atomic_replace_h5, open_h5_readwrite

with TemporaryDirectory() as folder:
    path = Path(folder) / "sequence.h5"
    options = DatasetCreationOptions(chunks=(16, 21, 3), maxshape=(None, 21, 3))
    with atomic_replace_h5(path) as store:
        store.create_dataset("joints", shape=(0, 21, 3), dtype="f4",
                             options=options, attrs={"unit": "m"})
        rows = store.append("joints", np.zeros((2, 21, 3), dtype="f4"))
        print(rows)
    with open_h5_readwrite(path) as store:
        store.write("joints", np.array([0., 0., 0.6], dtype="f4"), selection=np.s_[1, 0])
    with open_h5_readonly(path) as store:
        print(store.read("joints", selection=np.s_[1, 0]), store.read_attrs("joints")["unit"])
```

第一批占 `slice(0, 2, None)`，第二帧 root 读回 `[0. 0. 0.6] m`。`append` 默认扩展轴 0，其他轴须完全一致。只加一帧时仍保留首轴，传 `(1,21,3)`。`maxshape` 的每个 None 表示该轴不限长。若长度已知，可一次创建完整形状，按行分段 `write`。缩小 `resize` 会丢弃截去的数据。

`append` 和 `write` 默认刷新。批量写入时可传 `flush=False` 后在需要的边界调用 `store.flush()`。就地更新若在扩容后、写入前失败，新增空间可能只含填充值。以填充值推断有效帧会把合法零坐标和未写入区域混淆。

## 按访问方式选择分块

先估计一次读取会碰到哪些块。上例每块 `16×21×3×4=4032` 字节，不含索引和压缩。完整读取 16 帧若从第 0 行开始只碰一块，从第 1 行开始跨两块。随机取单帧时，大块可能解压大量用不到的数据。比较布局时应保持同一批访问顺序、数据和文件系统。

| `DatasetCreationOptions` | 决策依据 |
| --- | --- |
| `chunks`、`maxshape` | 固定形状整读可用默认布局。需扩容或压缩时可显式给同秩块形状或让 h5py 自动分块。不同秩叶子不宜共用同一个形状元组 |
| `compression`、`compression_opts` | gzip 可指定 0–9 级，lzf 用自身设置。压缩需要额外 CPU，先比较实际文件大小和读取时间 |
| `shuffle`、`fletcher32` | 前者重排字节便于后续压缩，后者给块加校验。校验无法发现单位、顺序或身份错误 |
| `fillvalue` | 预分配或扩容后未写入部分的值。单独保存业务有效性 |
| `rdcc_nbytes`、`rdcc_nslots`、`rdcc_w0` | 原始块缓存容量、哈希槽和淘汰权重。重复访问相邻块时再考虑调节，估算多 worker 同时持有句柄的内存 |

用 `require_dataset(path, shape=..., dtype=...)` 可取得兼容的已有数据集或新建。默认允许安全的类型转换，`exact=True` 要求 dtype 一致。提供的 `attrs` 也会写到已存在的数据集上。

标量数据集不使用分块和过滤选项。选项在创建时传递，重新打开已有数据集不会改变磁盘布局。

## 读写问题从哪里查

- 找不到字段时用 `keys(path)` 看组内名称，用 `get_dataset(path)` 查 shape、dtype、chunks、maxshape。`get_group` 与 `get_dataset` 对节点类型有要求。
- 值出现在属性中时用 `read_attrs` 取字典，`get_attrs` 取依赖打开句柄的属性管理器。写属性用 `set_attrs`。
- 已有目标缓冲区可查 [read_direct 和 write_direct](h5_store.py) 的源、目标选择参数。`write` 支持广播，一条三维坐标可能被写入多行，复核选择范围和回读行。
- `open_h5_readonly(path, swmr=True)` 只开启读端选项。普通写入和 `flush` 不会自动建立并发写读协议。多进程读取固定产物时使用[进程本地句柄](../../docs/utils/h5-store.md)。
