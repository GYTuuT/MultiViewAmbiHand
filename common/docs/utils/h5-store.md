# 选择 HDF5 写入方式与核对帧身份

[存储接口](../../utils/io/h5_store.py)负责文件、数组树和属性。写完一份可打开的 H5 之后，还要根据使用它的 reader 检查行号、帧键、视角和坐标。先按文件损坏或覆盖的代价选择入口，再看[可运行的读写示例](../../utils/io/h5_store_TUTORIAL.md)。

## 先决定目标文件能否改变

从 `common.utils.io` 导入。除整树快捷函数外，以下入口均用 `with` 管理文件。

| 目的 | 接口 | 目标已存在或中途失败时 |
| --- | --- | --- |
| 读字段、切片或属性 | `open_h5_readonly(path)` | 只打开已有文件，退出后句柄失效 |
| 只创建新文件 | `create_h5_file(path)` | 拒绝已有目标。直接写目标路径，with 块抛异常时关闭并删除新文件 |
| 修改已有数组的一部分 | `open_h5_readwrite(path)` | 文件必须存在。先前完成的修改可能保留，没有回滚 |
| 生成整份替代品 | `atomic_replace_h5(path)` | 先写同目录临时文件，通过校验后替换。旧目标的字段不会自动带入 |
| 保存小型嵌套字典 | `save_h5_tree(path, payload)` | 默认禁止覆盖，`overwrite=True` 原子替换。两种情况都先写临时文件 |

如果旧文件仍需供读者使用，重建时要给新旧两份同时留空间。`AtomicH5Writer` 在正常退出时标记写完、刷新、关闭文件，按策略同步并重开校验 HDF5 格式和完成标记。允许替换时用 `os.replace`，禁止替换时通过硬链接安装。安装前的异常保留旧目标。安装后的目录同步若失败，目标可能已经改变，重试前先检查。多个文件各自提交。

`fsync_policy="auto"` 在识别为 9p、v9fs、drvfs 的文件系统上跳过显式 fsync，另可选 `"always"` 或 `"never"`。刷新缓冲、路径替换和断电后的持久性是不同问题。常规只读打开不会替你检查业务字段或写完标记。就地更新也不会把已有的完成标记当作事务日志。

## 文件能读，为什么对不上同一张图

以 [WiLoR 逐帧观测](../../../PerFrameMethods/WiLoR/docs/observation-export.md#用帧身份定位记录)的三张身份表为例。设观察只导出了真值文件的全局行 17 和 42。读观察行 1 时要查以下三项。

| 同一观察行的字段 | 应如何解释 |
| --- | --- |
| `metadata/annotation_indices[1]` | 得到 42，回到配套真值文件的全局行。局部行 1 只在这份观察中有效 |
| `metadata/frame_names[1]` | 读取完整图像键，与真值行 42 对照。不能仅比较帧号或文件名末段 |
| `metadata/frame_indexmap[1]` | 核对序列、物理视角与帧位置，视角索引需要对应文件的名称表 |

[预测索引读取](../../../MultiViewOpt/_benchmark/assemble/prepared_input_io.py)检查行数、三列布局、全局行非负及行号和名称各自唯一。多个来源合并还要核对同一身份的记录。`observation_N`、检测框或手槽只能在该帧内部定位。

不同[真值文件](../../../data/docs/groundtruth-h5/README.md)的磁盘布局由各自 reader 解释。例如有的文件从图像键建立内存索引，有的将关节打包在向量中。`metadata/` 是应用创建的普通组，HDF5 的 `attrs` 则附着在文件、组或数据集上，整树读取不会把后者并入字典。

## DataLoader 工作进程如何持有句柄

[ProcessLocalH5HandleMixin](../../utils/io/h5_handle_mixin.py) 的构造器接收 `annotation_h5_path`。第一次访问 `self.h5_handle` 才只读打开。相同 PID 复用，发现进程变化时先关闭继承的句柄，再按路径重开。序列化调用 `__getstate__` 时原对象也会关闭当前句柄，接收方首次访问时再打开。

在 `with` 外保存已读出的数组，避免保留依赖文件的 dataset 对象。交互调试结束或需要重新打开替换后的文件时用 `close_h5_handle()`。数据集如何从局部行回到全局行见[访问分层](../../../data/docs/access-layering.md)。
