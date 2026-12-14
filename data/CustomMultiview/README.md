# 读取实拍多视角图像与相机

[CustomMultiviewsDataReader](dataset_reader.py) 一次打开一个来源中的一个采集组。它提供图像、时间和来源标定。需要手部伪标注时见 [WildValidation](../docs/wild-validation.md)。

| 来源与详细说明 | 时间对应 | 使用相机时的限制 |
| --- | --- | --- |
| [手机](docs/phone.md) `mobile_phone_3_views` | 组内输出帧号和 FPS | 部分组另有动态 `cam_m`，没有固定外参。读取器保留标定原单位 |
| [ego](docs/ego.md) `ego_mocap_6_views` | 共同原点的 30 Hz 网格，保留各路记录时间 | 默认原生 Double Sphere，显式整流得到虚拟针孔。两种画幅都不提供世界外参 |
| [八视角 rig](docs/rig.md) `rig_system_8_views` | 从全部设备的帧表建立时间轴 | 有缺图和损坏 JPEG。原始组保留帧号，派生组另有原帧映射 |
| [ZED 与 RealSense](docs/zed-realsense.md) `zed_realsense_4_views` | 迁移时固定的四路配对及主机锚点时间 | 当前四组共用联合标定，相机到 `zed_left` 的平移已经是米 |

## 读取同一时刻的三台相机

从仓库根用项目 Python 运行。需要 `CustomData/mobile_phone_3_views/groups/data602` 的元数据、标定和 JPEG。示例显式选择三台固定相机。换组前可用 `list_data_sources(root)` 和 `list_groups(root, data_source=...)` 枚举安装内容。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader

root = str(PROJECT_PATH_MANAGER.data_root / "CustomData")
reader = CustomMultiviewsDataReader(
    root, data_source="mobile_phone_3_views", group_name="data602",
    camera_names=("cam_0", "cam_1", "cam_2"),
)
views = next(reader.iter_multiview_sequence(0))
for view in views:
    print(view["cam_name"], view["frame_idx"], view["img"].shape, view["camera_K"].shape)
```

应按指定顺序打印三行，同一 `frame_idx`，RGB 最后一维为 3，内参为 `(3,3)`。同一帧号表达该来源的配对规则，不能单凭它判断曝光误差。跨组保存结果时同时记录 `data_source`、`group_name`、`sequence_name`、`cam_name` 和 `frame_idx`。

## 选择图像、几何和时间接口

| 需要的结果 | 接口与索引 |
| --- | --- |
| 定位单张图 | `frame_indexmap[data_idx]` 给出组内的 `(sequence_idx, cam_idx, frame_idx)`。`get_frame_metadata(data_idx)` 不解码图像 |
| 读取 RGB 及匹配的相机 | `fetch_frame_data(data_idx)`，只要几何可设 `get_img=False`。`undistort=False` 返回该来源定义的未去畸变画幅 |
| 沿某一视角读取 | `iter_view_sequence(sequence_idx, cam_idx)` 使用所选相机中的局部编号 |
| 按帧收集完整视角 | `iter_multiview_sequence(sequence_idx)` 按选中相机顺序返回元组。只查行号可用 `multiview_frame_indices` |
| 检查不完整时刻 | `get_sequence_timeline(sequence_idx)` 返回 `int32` 帧号和 `float64` 相对秒。逐来源的时间域和缺失规则见上表 |

[Web Studio 片段生成器](../../MultiViewWebStudio/scripts/build_test_clips.py)只编码所选相机都有图像的时刻。它从 `multiview_sequence_frame_indices` 取完整组，用原始帧号查时间轴，并按 `camera_names` 的顺序读取标定。

省略 `data_source` 时沿用旧手机接口，`data_dir` 直接指向手机平面或分组根。显式指定来源时才传入 `CustomData` 集合根。`sequence_names` 和 `num_sequences` 描述当前组，`subject_names` 和 `num_subjects` 是兼容名称。

## 准备与验证

读取已有成品无需重跑迁移。手机解帧与画幅变换见[准备和历史记录](docs/preparation.md)，其他来源的准备入口与标定条件见各自专页。部分原始录制已经清理，元数据中出现的源路径只用于追溯。[测试指南](../../tests/docs/data/custom-multiview.md)说明临时输入、FFmpeg 和 MCAP 依赖。
