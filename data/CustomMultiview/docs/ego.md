# ego 六视角的时间与虚拟相机

每个 group 对应一段录制，`group.json`、`frames.csv`、`calibration.json` 和 `images/<camera>/` 直接放在组目录下。接口将它表示为唯一的逻辑序列 `recording`。从仓库根运行以下示例，默认应读到原生 `ds` 图像和六路完整观测。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader

root = str(PROJECT_PATH_MANAGER.data_root / "CustomData")
reader = CustomMultiviewsDataReader(
    root, data_source="ego_mocap_6_views", group_name="20260914_135145_a4659d4c",
    camera_names=("cam_0", "cam_1", "cam_2", "cam_3", "cam_4", "cam_5"),
)
metadata = reader.get_frame_metadata(0)
frame = reader.fetch_frame_data(0)
views = next(reader.iter_multiview_sequence(0))
print(frame["camera_model"], len(views))
```

图像为原生 `1600×1300`（宽×高）RGB，未经裁剪、旋转、缩放或去畸变。默认 `undistort=None` 对手机沿用 True，对 ego 使用原图。ego 原图返回 `camera_model="ds"` 和原始 `calibration`，native／resize 分开保留。原图的 `camera_K`、`distort_coeffs`、`camera_to_world` 为 None。显式 `undistort=True` 的行为见下方。`T_b_c` 的方向、四元数和单位没有经过独立解释，不能作为固定世界外参。

## 如何对应六台设备的时刻

`get_frame_metadata()` 不请求针孔几何，返回 source、group、sequence、camera、frame、group 相对路径、`image_size_hw` 和时间。ego 的 `timestamp_ns` 保留 MCAP 原始整数 log_time，`timestamp_s=(timestamp_ns-t0_ns)/1e9`。`source_sequence_num` 是相机原生计数，`source_message_index` 是该相机原始消息 ordinal。手机后两字段和绝对纳秒时间为 `None`，其已有 FPS 时间不变。

`frame_idx` 是共同原点的最近 30 Hz 网格，不能用各相机独立计数或各自从零开始的时间替代。`frames.csv` 保留全部原始图像消息。首个 SPS/PPS+IDR 之前的行标记 `before_first_keyframe` 且没有图片路径。Reader 只索引已解码图片，完整多视角接口取所选相机的交集，保留每路额外首尾帧。

四组的成品 JPEG 解码及源消息／帧表核对结果见下表。

| group | 原始图像消息 | JPEG | 完整六视角时刻 |
| --- | --- | --- | --- |
| `20260914_135145_a4659d4c` | 11,197 | 11,193 | 1,864 |
| `20260914_135348_0c92e480` | 12,686 | 12,680 | 2,113 |
| `20261115_205533_29b29b48` | 22,046 | 22,046 | 3,674 |
| `20261115_210600_3218fbb5` | 39,746 | 39,746 | 6,624 |

共 10 条首个关键帧之前的消息只有帧表记录，均来自 2026-09-14 两组。这两组同网格记录时间差最大分别为 0.228／0.198 ms。2026-11-15 两组没有不可解码前缀，同网格记录时间差最大分别为 0.124／0.162 ms。这些统计不等同于独立测量的曝光同步误差。

## DS 到虚拟针孔图像

DS 矫正在数据接口内完成。`ego_pinhole_fov_deg=145.0` 与 `ego_pinhole_pitch_deg=25.0` 配置固定虚拟相机。`load_image(..., undistort=True)` 和 `fetch_frame_data(..., undistort=True)` 按需返回同尺寸矫正图，不修改原 JPEG。原生默认读取不变。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader

root = str(PROJECT_PATH_MANAGER.data_root / "CustomData")
reader = CustomMultiviewsDataReader(
    root, data_source="ego_mocap_6_views", group_name="20260914_135145_a4659d4c",
    ego_pinhole_fov_deg=145.0, ego_pinhole_pitch_deg=25.0,
)
corrected = reader.fetch_frame_data(0, undistort=True)
K = corrected["camera_K"]
R = corrected["pinhole_to_native_rotation"]
print(corrected["camera_model"], K.shape, R.shape)
```

矫正通过共享 `DoubleSphereCameraNumpy` 使用原生 `D=[fx,fy,cx,cy,xi,alpha]`，依据 [Double Sphere 原论文](https://arxiv.org/abs/1807.08957) 将虚拟针孔像素反投影为射线、旋转到原生光学坐标，再经 DS 投影采样原图。DS 参数不能传给 Brown 或 OpenCV fisheye 去畸变接口。映射按相机复用，双线性采样，模型域外和超出原图的像素填黑。相机模型的解析参考、射线往返与精度回归位于 `tests/common/utils/geometry/test_camera_models.py`。Reader 测试继续覆盖矫正像素和相机输出。

虚拟图像保留 `1600×1300`，采用等焦距正方形像素和主点 `((W-1)/2,(H-1)/2)`，`f=W/(2*tan(horizontal_fov/2))`。正下俯角使虚拟光轴指向原生正 y。`R` 满足列向量 `p_native=R@p_virtual`，行向量 `P_native=P_virtual@R.T`。矫正帧返回 `camera_model="pinhole"`、匹配的 K、零畸变系数与 `pinhole_to_native_rotation`。世界外参仍为 None。虚拟针孔不能保留全部原生广角视场，边缘存在拉伸和黑边，取景参数必须随检测与后续预测保存，不得在使用缓存时更换。

当前参数基于 2026-09-14 两组各五个完整时刻、全部六相机的抽样比较。以原图 WiLoR 检测中高置信度关键点作为取景参考，所选视图容纳抽样的 2,350 点。这不是 GT、全序列手部覆盖或检测精度证明。若其他录制的手部超出固定视图，应重新选择固定取景并重建下游产物，必要时另行设计多虚拟视图。

## 从 MCAP 准备图像

以下命令需要对应原始录制，运行前核对候选目录和磁盘空间。只读 JPEG 时可以跳过本节。

[prepare_ego_mocap.py](../prepare_ego_mocap.py) 的 `RunConfig` 当前选择 `PROJECT_PATH_MANAGER.data_root / "CustomData_raw/20261115/ego_mocap"` 中的两份 MCAP，候选组写入 `CustomData_build/20261115/ego_mocap_6_views/groups`。它用官方 `mcap`、`mcap-protobuf-support` 顺序解码嵌入 schema，只处理相机图像与标定。最多同时两个 FFmpeg 进程，各用两条解码线程，passthrough 输出质量 2 的 JPEG，不进行 FPS 重采样。每段使用独立的 30 分钟期限，入口在每组完成后检查候选组总量是否超过 32 GiB。每路输出数量与保留消息对照，全部 JPEG 解码检查后写入帧表与组信息。已有目录不覆盖，失败保留部分输出和解码日志。当前消息与图片的顺序对应以已核验的一消息一图、无 B 帧为边界。新录制若有 B 帧或解码数量不符，需要在此入口重新设计 PTS 对应，不能继续按消息行号配对。日常 JPEG Reader 不依赖这两个 MCAP 包。入口仅准备旁路输出，不自动发布。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_ego_mocap.py
```

### 20261115 ego 采集整理

2026-11-16 已将两个新组发布到 `PROJECT_PATH_MANAGER.data_root / "CustomData/ego_mocap_6_views/groups"`，共 61,792 张原生 1600×1300 JPEG、10,298 个完整六视角时刻，图片合计 14,173,858,862 字节。两份原始 MCAP 共 1,095,053,478 字节，归档在 `CustomData_raw/20261115/ego_mocap`。`archive_manifest.json` 记录 Windows 来源路径及逐字节复制核对结果。该归档和本批 `CustomData_build/20261115` 是 2026-10-24 清理之后新建的目录。

| group | 公共网格时刻 | 完整六视角时刻 | 末尾额外图像 | 原始图像时间首末跨度 |
| --- | ---: | ---: | --- | ---: |
| `20261115_205533_29b29b48` | 3,675 | 3,674 | 帧 3674 仅 cam_3、cam_5 有图 | 122.477192 s |
| `20261115_210600_3218fbb5` | 6,625 | 6,624 | 帧 6624 仅 cam_2、cam_5 有图 | 220.801301 s |

全部源图像消息已启用 MCAP CRC 校验并检查 H.264 slice header，每消息恰有一个起始 slice，只有 I／P slice。两段均从包含 SPS、PPS 的 IDR 开始，各相机原生计数和共同 30 Hz 网格连续且无重复。全部成品 JPEG 经过独立解码和尺寸检查，帧表逐行核对原始整数纳秒时间、相机计数、消息序号和图片路径，网格编号用有理数运算复核，每段自己的 native／resize 标定记录与源记录逐项比较。末尾的两路额外图像保留，缺图单元不生成替代 JPEG。

每组的 `validation_report.json` 保存全量核验范围、时间分布、Reader 接口检查及证据限制。`preview.png` 展示五个完整时刻的六视角，`motion_preview.mp4` 包含三个两秒运动片段，按名义 30 FPS 展示并叠加源时间，输出视频全部 180 帧已复解码。原生 DS 与显式虚拟针孔读取、相机子集重排和完整多视角交集均已检查。每相机 775 个测试像素的有效 DS 射线往返验证只检查解析一致性，不证明物理标定精度或手部覆盖。

本批旁路根 `CustomData_build/20261115/ego_mocap_6_views` 保留 `inspection/<group>/preflight.json`、完整 `source_messages.csv`、构建日志及 `publication_report.json`。`diagnostics/<group>` 保存候选路径的前 64 帧 capture 检查，`diagnostics_published/<group>` 保存正式路径重新生成并读回的原生 DS capture。每组 384 个单元的源路径与整数时间均已核对，不声明目标手先验。这些是接入诊断，不作为正式检测或预测缓存。读取新组时使用 `data_source="ego_mocap_6_views"`、对应的 `group_name` 和逻辑序列 `recording`。日常读取只依赖正式组目录。

[返回多来源读取](../README.md) · [测试条件与命令](../../../tests/docs/data/custom-multiview.md)
