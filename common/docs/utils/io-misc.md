# 图像、数组和检查点读写

按访问粒度选择入口。小文件需要整份解码时可以先把字节读入内存。大数组如果只按行取样，见 [HDF5 切片与追加](../../utils/io/h5_store_TUTORIAL.md)。计算姿态误差和时序统计见[评估指标](metrics.md)。

## 文件在挂载盘上

从 [common.utils.io.cross_filesystem](../../utils/io/cross_filesystem.py) 导入。每次调用先读完整文件，再把内存中的内容交给解析器。这样可以减少解析阶段对底层文件的零散访问，代价是文件字节和解码结果可能同时占用内存。

| 内容 | 调用 | 读出后检查 |
| --- | --- | --- |
| 图像 | `read_image_rgb(path)` 或 `read_image_bgr(path)` | `(H,W,3) uint8`。交给 [SingleWarp](../training/dataprocessing.md) 用 RGB |
| JSON 或 pickle | `load_json(path)` 或 `load_pickle(path)` | 由文件内容决定返回结构，只对可信文件反序列化 pickle |
| NumPy | `load_numpy(path, allow_pickle=False)` | npy 返回数组，npz 返回需要关闭的归档。整读会警告，无法使用 mmap |
| Torch 权重 | `load_torch_checkpoint(path, map_location="cpu", weights_only=True)` | 先确认文件是普通权重还是[训练检查点](../../training/ddp_runner/README.md#8-观测与产物)。函数提示整读开销，并把两个选项交给 Torch |

## 保存一个 Python 字典

从 [pickle_store](../../utils/io/pickle_store.py) 导入 `dump_pickle` 和 `load_mapping`。前者自动创建父目录，默认拒绝覆盖。`overwrite=True` 会直接写目标，需保留原文件时另选路径。后者检查读回内容是否为 Mapping，再转为字典。需要其他类型时用同模块的 `load_pickle`。这两个读取入口都需要可信输入。

## 检查图像序列的播放顺序

[create_gif_from_images](../../utils/io/gif.py) 需要 PATH 中的 FFmpeg。`create_gif_from_images(images_dir, output_dir, output_filename="preview.gif", prefix="frame_", fps=15)` 是调用片段，目录由调用者提供。**同名 GIF 会被覆盖**。省略文件名时按时间戳命名。

先按前缀筛选，再自然排序，`frame_2` 在 `frame_10` 前。`reverse=True` 先反转，`ping_pong=True` 再追加去掉两端的反序列。输入 1、2、3 时，单独开启往返得到 1、2、3、2。帧率默认 30，物理采样时间不等间隔的序列不会自动按时间戳重采样。
