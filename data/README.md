# 读取手部数据与评估 MANO 预测

`data` 把同一张图像的标注提供给单帧训练、时序训练和多视角处理。要看原始相机和手部参数，用 reader 读真值。要给模型送入裁剪好的 RGB 和监督张量，用 frame 或 temporal 数据集。先在[数据集对照表](docs/datasets.md)查划分、手侧和可用接口。

另有两类数据可以独立使用。[CustomMultiview](CustomMultiview/README.md) 提供实拍图像、时间和相机标定。[WildValidation](docs/wild-validation.md) 提供从实拍片段整理出的三视角双手伪标注，用来比较预测与离线估计的一致性。

## 读取一张图和对应的右手标注

从仓库根运行。示例使用 [ProjectPathManager](../ProjectPathManager.py) 中 `arctic.root` 下的 `H5Annotation/Arctic_GroundTruth_packed.h5`、`H5Annotation/splits/p1/val.txt` 及 `cropped_images/`。它读取验证集，关闭手指候选库，只生成一个姿态假设，无需加载 MANO 模型或使用 GPU。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" - <<'PY'
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.Arctic.dataset_frame import ArcticFrameDataset

frames = ArcticFrameDataset(
    PROJECT_PATH_MANAGER.arctic.root,
    protocol="p1", mode="val", hand_type="right",
    num_hypotheses=1, ambihand_mode="none",
)
try:
    row = frames.index.annotation_index(0)
    native = frames.reader.read_ground_truth(row)
    sample = frames[0]
    print(row, frames.reader.frame_name(row))
    print(native["hand_right"]["mano_pose"].shape)
    print(sample["image"].shape, sample["multi_rmt"].shape)
finally:
    frames.reader.close_h5_handle()
PY
```

第一行给出全局标注行和图像键。`0` 是验证集的第一行，可能对应 H5 中很靠后的位置。后两行应分别给出 `(48,)`、`torch.Size([3, 256, 256])` 和 `torch.Size([1, 16, 3, 3])`。原始姿态用轴角表示，模型收到 RGB 裁剪图和一组包含 16 个旋转矩阵的 MANO 姿态。

如果缺少划分文件，先检查协议和 `H5Annotation/splits/`。若能读出姿态但取 `frames[0]` 失败，用 `frames.reader.get_image_path(row)` 检查对应 JPEG。只有源标注时，先查[构建输入与写入范围](docs/building.md)。没有真实数据也可以运行[共享接口的合成测试](../tests/docs/data/README.md#推荐运行)。

## 接下来要做什么

| 任务 | 从这里开始 |
| --- | --- |
| 从预测找回图像，按物理时刻收集各视角 | [局部索引、全局行和多视角分组](docs/access-layering.md) |
| 解释裁剪、左手镜像、关节掩码和姿态假设 | [模型单帧样本](docs/frame.md) |
| 读取连续窗口，区分真实历史、隐藏观测和补齐槽 | [时序块](docs/temporal-chunks.md) |
| 选择训练配方，核算一轮的样本数 | [混合训练与有序测试](docs/mixtures.md) |
| 获取每个 MANO 顶点的接触监督 | [交互邻近场](docs/interaction-proximity.md) |
| 查一个数据源的字段、单位、手槽、时间或物体网格 | [真值 H5 索引](docs/groundtruth-h5/README.md) |
| 将预测与真值逐行对齐，解释 RA、PA 和动态误差 | [直接评估](evaluation/README.md) |
| 新增数据集或追踪共享行为 | [实现与验证路径](docs/development.md) |
