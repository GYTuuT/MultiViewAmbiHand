# 检查、导出与读取重建结果

想快速判断一次重建能不能用，先在「筛选」里看同一双手能否贴合各路视频，再打开 3D 查看器检查运动。要把结果交给其他程序，通常只需下载 **筛选结果 H5**。若还要对照视频、追溯源帧或查看中间预测，请[导出整套结果](#导出目录)。

## 从画面定位问题

在「结果可视化」里暂停，切换上方标签，对比同一时刻。建议以「矫正后采样」为底图，尤其是广角视频，源画面和叠加画面的像素位置可能相差很大。

| 现象 | 先检查什么 |
| --- | --- |
| 一路手已经翻过书页，另一路还没开始 | 在「源视频」找同一动作，再看「矫正后采样」。源视频本身就错开时，先[重新对齐录像](input.md#录制与导入) |
| 检测框套错手或短暂消失 | 看 L、R 是否跟着被摄者的左右手移动。`measured` 表示关联到检测候选，`filled` 表示补框。比较遮挡前后几帧，检查框里是否仍有完整的手 |
| 某根手指明显弯错 | 在「预测热图」看指尖附近是否有响应，再对照其他相机。「预测位姿」只画每路的第一个候选，最终筛选可以采用别的姿态 |
| 网格在某一路持续错位 | 先比较该路的检测框和关节热图。若两者贴合，检查相机名是否绑反、内参是否适配当前画幅、外参方向和单位是否正确 |
| 3D 中有一只手暂时消失 | 查看该侧有效时刻数，必要时按行查 `valid`。无有效结果的帧仍留在时间轴上，查看器会隐藏对应的手 |

3D 窗口中的棋盘格每格约 3.3 厘米，用作尺度参照。平面按当前结果摆放，不能凭手与平面的距离判断是否接触了真实桌面。要判断手指是否碰到物体，回到视频从多个角度核对。

## 读懂统计

覆盖率表示在全部采样时刻中有多少比例可以给出相应结果。每个阶段的 `coverage.json` 都用 `frames` 记录这个分母，界面显示百分比时保留一位小数。

| 面板 | 计数对象 | 如何理解 |
| --- | --- | --- |
| 手部检测 | 各相机、各手侧的有效框 | 包括补框，不能当作原始检测器的检出率 |
| 位姿统计 | 各相机、各手侧有有效裁剪的时刻 | 「有效运动增量」另计跨帧变化，按所有相机和手侧累加 |
| 热图统计 | 有效裁剪中至少一个关节置信度非零的时刻 | 只说明有可用响应，不能推断所有指尖都定位准确 |
| 筛选统计 | 每只手有完整三维结果的时刻，以及两手同时有效的时刻 | 同一个时刻只计一次，与相机数量无关 |

以[翻书示例](../README.md#用翻书片段重建双手)为例，3 台相机各有 10 帧。若每路的两只手都连续可见，每只手有 9 次相邻帧变化，合计 `3 × 2 × 9 = 54` 条有效运动增量。此时筛选的「双手均有效」最多仍是 10 次。即使左右手分别都有 9 次有效结果，若各自缺失的时刻不同，同时有效的也只有 8 次。

## 导出目录

在真实片段完成全部处理后点 **导出处理结果**，选择服务端的绝对目录并确认。默认父目录为 `PROJECT_PATH_MANAGER.run_root / "MultiViewWebStudio" / "exports"`。每次导出都复制当前已发布的文件到新的子目录。下表路径相对于提示中的「导出完成」目录。

| 目录 | 数据文件 | 用途 |
| --- | --- | --- |
| `sampled/` | `samples.json` | 查相机顺序、两套标定、采样设置和逐帧映射 |
| `detection/` | `detection.h5` | 查候选、左右手框和来源 |
| `estimate/pose/` | `pose.h5` | 查位姿候选、手形和运动增量 |
| `estimate/heatmap/` | `heatmap.h5` | 查关节热图、置信度和深度 |
| `selection/` | `results.h5` | 取最终三维轨迹和各路投影 |

每个目录都有 `camera-<view>.mp4`，分别是矫正后采样视频或该阶段的叠加视频。`<view>` 从 0 开始，按 `samples.json` 的 `sources` 顺序编号。除 `sampled/` 外，各目录还包含 `coverage.json`。源录像、逐帧 PNG 和合成报告 `report.mp4` 留在导出包之外。若需要合成的检测视频，可从工作台「手部检测」单独下载。

对外分享前请检查画面和 `samples.json` 中的来源信息，其中会保留视频在服务端的路径。

## 读取三维关节

将下载的 `results.h5` 放在当前目录。若使用整套导出，文件位于导出目录的 `selection/results.h5`。下面的示例保留左右手都有效的时刻，按同一时间轴取出两只手的关节坐标。

```python
import h5py

with h5py.File("results.h5", "r") as f:
    valid = f["left/valid"][:] & f["right/valid"][:]
    seconds = f["sample_seconds"][:][valid]
    left = f["left/joints_reference_m"][:][valid]
    right = f["right/joints_reference_m"][:][valid]

print(seconds.shape, left.shape, right.shape)
```

每只手的数组形状为 `(N, 21, 3)`，`N` 是双手同时有效的采样时刻数。坐标以米为单位，第 0 个关节为手腕。只分析一只手时，使用该侧的 `valid` 即可。

若需要逐行追溯采样时刻，可以在仓库根目录用项目 Python 环境运行以下示例。把 `result_path` 改成下载的文件或导出目录中 `selection/results.h5` 的实际路径。示例按原始行号逐帧读取有效左手，右手可将 `side` 改为 `"right"`。

```python
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

from common.utils.io.h5_store import open_h5_readonly

result_path = Path("/path/to/selection/results.h5")
side = "left"
with open_h5_readonly(result_path) as result:
    sample_seconds = result.read("sample_seconds")
    valid = result.read(f"{side}/valid")
    for row in valid.nonzero()[0]:
        joints_m = result.read(f"{side}/joints_reference_m", row)
        print(row, sample_seconds[row], joints_m.shape, joints_m[0])
```

每行依次打印采样行号、视频采样秒、`(21, 3)` 和手根（root）的三维坐标。没有有效左手时不会打印行。左右手要按同一个行号对齐，做双手分析时取两个 `valid` 的交集。

以下用 `T` 表示采样时刻数，`V` 表示相机数。`left` 和 `right` 分组内的数组都保留完整的 `T` 行。

| 手侧分组内字段 | 形状 | 读法 |
| --- | --- | --- |
| `valid` | `(T,)` | 姿态有效、root 有效且手形参数均为有限值时为真。排查缺失时分别看 `pose_valid` 和 `root_valid` |
| `root_reference_m`、`joints_reference_m` | `(T,3)`、`(T,21,3)` | 公共参考系中的米制位置。21 点依次为 root、拇指、食指、中指、无名指、小指，每指从指根到指尖 4 点 |
| `projected_joints_px` | `(T,V,21,2)` | 对应矫正后采样图的 `(x,y)` 像素。相机后方的点为 `NaN`，有限坐标仍可能超出画幅或被遮挡 |
| `mano_pose_reference`、`mano_betas` | `(T,16,4)`、`(T,10)` | MANO 四元数按 `wxyz` 排列，第 0 个为参考系中的 root 朝向，其余为父关节局部旋转。手形由 10 个系数描述。注意[旋转与关节点的手指顺序不同](../../MultiViewTrajSelect/docs/data-contracts.md#两套手指顺序) |
| `observation_valid`、`pair_valid` | `(T,V)` | 该视角是否提供可用的空间观测、是否有连到当前时刻的运动信息 |
| `root_observed`、`candidate_available` | `(T,)` | 区分当前时刻有无直接的 root 观测和可用姿态候选。时间信息可以帮助填补缺测，因此这些标志可能与最终 `valid` 不同 |

根目录的 `camera_names`、`K`、`camera_to_reference` 对应同一组有序的矫正相机，`reference_frame` 标识公共参考系。`anchor_index` 和 `finger_index` 是选择器内部候选池的索引，不能直接拿来索引某台相机的 30 个原始候选。

## 把结果对回原始视频

以 `[0, 1)`、10 fps 处理「手机三视角 · 翻书」。在 `selection/camera-0.mp4` 看到第 6 帧时，使用从零开始的行号 **5** 查询。下表是这一行的实际对应关系。

| 想找的时间或帧 | `samples.json` 中的 `samples[5]` | `results.h5` 中行号为 5 的数据 | 示例值 |
| --- | --- | --- | --- |
| 工作台采样时刻 | `time_s` | `sample_seconds` | 0.5 秒 |
| 第一路源 MP4 的帧号和显示时间 | `source_frames[0]`、`source_times_s[0]` | `source_video_frames`、`source_video_pts_s` 的第 0 列 | 帧号 15，0.5 秒 |
| 轨迹选择使用的公共时间 | `capture_time_s` | `seconds` | 0.5 秒 |
| 第一路选中帧的时间 | `capture_camera_times_s[0]` | `camera_seconds` 的第 0 列 | 0.5 秒 |

内置片段和自定义上传都使用视频时间轴。公共时间取目标采样时刻，各路时间取选中帧的显示时间戳（PTS）。如果目标时刻落在两帧之间，两者可能略有差异。JSON 中的时间可能写作 `"1/2"` 这样的分数。

工作台视频区显示共同时间轴。导出的采样和叠加 MP4 从零起播，帧序与采样行一致。3D 查看器同样从零开始，终点显示最后一帧的时刻。因此 10 fps 的 10 帧视频长 1.00 秒，3D 滑条止于 0.90 秒，二者帧数相同。

## 查中间预测

检测和两项单视角估计使用 `(T,V,2)` 的排列，手侧索引 0 为左手、1 为右手。先看各自的有效标志，再使用对应数据。

- `detection.h5` 的 `slots/valid`、`slots/bbox_xyxy`、`slots/bbox_source` 和 `slots/segment_id` 描述最终左右手框。要找一幅图的原始候选，以 `i = row * V + view` 计算图像编号，取 `raw/offsets[i]` 到 `raw/offsets[i+1]` 之间的候选，排除右端点。
- `pose.h5` 的 `pose_samples_camera` 每个有效位置有 30 个姿态候选。预览使用 `sample0_joints_crop_px`，由第一个候选弱透视投影得到。运动增量 `root_delta_camera`、`finger_root_delta` 仅在 `pair_valid` 为真时读取。
- `heatmap.h5` 的 `heatmap_u8` 每个位置有 21 张 64 × 64 热图，另存 `confidence`、`joint_crop_px`、`depth_m` 和 `root_camera_m`。后两项以米计。
- 两项估计都有 `valid`、`image_to_crop` 和 `crop_K`。手部裁剪统一为右手朝向的 256 × 256 图像，左手裁剪已经镜像。要把裁剪像素放回采样图，应用 `image_to_crop` 的逆变换。输出的相机系旋转与 root 平移已经恢复到对应相机的手侧和方向。

## 找到未导出的运行

默认运行根目录为 `PROJECT_PATH_MANAGER.run_root / "MultiViewWebStudio" / "runs"`。改过「设置」时，去抽帧时使用的中间产物目录。每次抽帧都会新建运行目录，其中有 `samples.json`、`camera-<view>/<row>.png`、`camera-<view>/sampled.mp4` 和 `outputs.json`。

以 `outputs.json` 为准查已发布的阶段。相对路径以运行目录为起点。若指定了单独的最终产物目录，筛选结果可以指向该目录下的绝对路径。新旧阶段目录可能同时存在，按修改时间拼接容易混用不同批次。检测和筛选目录还包含合成的 `report.mp4`。

已有真实运行可以[从命令行继续处理](development.md#无界面运行)。导出包缺少逐帧图像和 `outputs.json`，不能直接用作续跑目录。
