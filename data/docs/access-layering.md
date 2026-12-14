# 从一个样本找回原图和同步视角

以 [Arctic 验证集的读帧示例](../README.md#读取一张图和对应的右手标注)为例。要追踪模型输入，先在当前视图里找行，再把这行交给全局 reader。这样即使只保留部分视角，也可以找到同一张原图。

## 最小读取与模型帧示例

下面的片段接在示例的 `try` 块内，使用已打开的 `frames`。它只改变索引视图，保留原来的 reader。

```python
subset = frames.index.select([1, 0])
row = subset.annotation_index(1)
assert row == frames.index.annotation_index(0)
assert subset.frame_names[1] == frames.reader.frame_name(row)
native = frames.reader.read_ground_truth(row)
sample = frames[0]
```

`subset` 第 1 行现在对应原视图第 0 行。若把 `1` 直接传给 `read_ground_truth`，很可能读出另一张完全合法的图。下表说明在每一步该传哪个编号。

| 手上的信息 | 调用 | 返回结果 |
| --- | --- | --- |
| 当前视图的 `sample_idx` | `index.annotation_index(sample_idx)` | 完整文件中的 `annotation_idx` |
| 全局 `annotation_idx` | `reader.frame_name`、`read_ground_truth`、`read_image` | 完整图像键、解包后的标注或 RGB |
| 当前单手样本号 `i` | `dataset.fetch_frame_data(i)` | 裁剪前的观测、相机、手和资格信息 |
| 同一个 `i` | `dataset[i]` | [变换后的模型张量](frame.md)，训练中可带随机增强 |

[共享索引](../_base/index.py)的 `select` 接受非空、不重复、未越界的一维局部行号，按给定顺序返回新视图。`frame_names`、`frame_indexmap` 和 `annotation_indices` 随之重排。全局行只在对应文件内有意义。跨重建或跨协议对齐时，核对数据源、完整图像键、相机和手槽。SynGraspXL 的全局行来自排序后的 JPEG 键，详见[各源存储布局](groundtruth-h5/README.md)。

## 一张图有两只手时

Arctic 等命名双手来源通过 `hand_type` 选 `hand_left` 或 `hand_right`。按手筛选可以改变成员，例如 HOT3D 要求这一侧有虚拟相机。两侧的局部第 0 行未必属于同一张图，应比较全局行和图像键。

[OakInk](groundtruth-h5/OakInk.md) 的一张图可以有两个同为右手的槽。模型按 `frame_hand_mask` 展开，`len(dataset)` 可以大于 `len(dataset.index)`。给定已构造的 `OakInkFrameDataset` 和单手样本号 `pseudo_idx`，用以下片段找回图像与手。

```python
leaf_idx, hand_idx = dataset.pseudo_frame_identity(pseudo_idx)
row = dataset.index.annotation_index(leaf_idx)
hand = dataset.reader.read_ground_truth(row)["hands"][f"hand_{hand_idx}"]
```

展开表 `pseudo_frame_table` 存的是图像局部行和槽号。索引的多视角矩阵仍以图像为单位，单手序列按槽分别组织。[InterHand](groundtruth-h5/InterHand.md) 还允许两只命名手共用一次图像裁剪，输出见[双手结构](frame.md#输出随模式变化的地方)。

## 按物理时刻取多视角

`index.frame_indexmap[i]` 的三列依次是序列、视角、帧。第三列可以是源图像号、对齐后的物理帧号或序列内编号。先查该源如何定义它，尤其要注意 H2O3D 的相机偏移和 OakInk 的重编号。

- 固定相机看时间序列时，`index.sequence_view_sample_indices` 按序列、相机分组，组内依帧号排序。连续性还要交给[时序适配器](temporal-chunks.md)判断。
- 固定时刻看各相机时，Arctic P1 可用 `index.multiview_sample_indices[t]` 取得该时刻的各个局部行。通过每行第二列查 `view_names`，保留真实相机身份。
- 若时刻 A 有相机 0、1，时刻 B 有 0、2，即使都是两张图，也不能把第二列当成同一机位。H2O3D、InterHand 等提供 `multiview_sample_groups` 保留实际成员。固定矩阵、分段矩阵或变长组由各源 `dataset_index.py` 定义。
- 支持 `decimate` 的索引可按物理时刻抽稀。例如 Arctic 依当前视图首次出现的 `(sequence, frame)` 顺序每隔 `stride` 个时刻取一个，保留该时刻已有的全部视角。直接用 `select` 每隔几行取一张可能只剩某台相机。
- DexYCB、HO3Dv3、HO3Dv3-Mv 和 OakInk 的单帧构造器按局部图像行应用 `decimation`。OakInk 先抽图再展开手槽。需要保留同一时刻的多路画面时，先核对抽稀后的相机集合。

## 图像键与磁盘图像

多数来源的完整键是相对图像路径。HanCo 按背景拼接 `rgb` 或 `rgb_homo`，不同背景共享标注。Arctic P2 的 `get_image_path` 指向畸变 JPEG，`read_image` 返回校正后的 RGB。几何复核应使用与标注匹配的画幅。

H5 读取器通过[进程本地句柄](../../common/utils/io/h5_handle_mixin.py)在当前进程复用只读文件，序列化时丢弃句柄。交互调试结束后调用 `reader.close_h5_handle()`。若需要复核训练中取到的样本，另查[访问表](mixtures.md)与[时序索引域](temporal-chunks.md#索引域与元数据调用)。

## 模型单帧样本契约

[完整字段表](frame.md#模型单帧样本契约)列出形状、类型、物理单位及特殊评估输出。左手镜像后判断 MANO 资产侧，见[投影和手侧](frame.md#哪个内参能投回这张图)。

### 交互邻近场

`include_proximity_field=True` 增加顶点监督与有效位。按[交互邻近场](interaction-proximity.md)核对原生手槽、阈值和零值的含义。
