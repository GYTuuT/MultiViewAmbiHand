# ZED 与 RealSense 的四视角配对

`frame_idx` 沿用 ZED 锚点编号，跳号表示中间有锚点未被保留。即使仅读一台 RealSense，也要用成品表中的锚点时间来对齐。下面的只读示例应返回四路观测和 1,352 个时刻。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader

reader = CustomMultiviewsDataReader(
    str(PROJECT_PATH_MANAGER.data_root / "CustomData"),
    data_source="zed_realsense_4_views",
    group_name="session_20261023_153301_ca5365fa",
)
views = next(reader.iter_multiview_sequence(0))
frame_ids, seconds = reader.get_sequence_timeline(0)
print(len(views), len(frame_ids))
```

## 主机接收时间与原始设备时间

`zed_realsense_4_views/groups/<session_id>/` 的逻辑序列为 `recording`，默认相机顺序是 `zed_left, zed_right, rs_1, rs_2`。成品包含 `group.json`、`frames.csv`、`unmatched_frames.csv`、`migration_report.json`、原始 `session.json`／`summary.json`／`timestamps/`、`calibration/` 与 `images/<camera>/<frame_idx:06d>.jpg`。迁移时原始 `captures/` 保持完整。成品仅复制保留组的 JPEG 字节，不重新编码、缩放或裁剪。

[prepare_zed_realsense.py](../prepare_zed_realsense.py) 在迁移阶段配对图像。每条 RS 记录归属于接收时间最近的 ZED 锚点，等距选较早锚点。同一锚点内选择使四路接收时间跨度最小的 RS 组合，并依次以总绝对偏差、源帧号打破并列。仅保留完整且跨度不超过 25 ms 的组，任何原始图片最多使用一次。输出帧号沿用 ZED 原始 `frame_id`，拒绝组留下编号缺口。该局部规则不保证全局最大配对数量。若新采集出现大量候选竞争和明显覆盖损失，应在迁移入口重新评估分配算法并重建成品。

`frames.csv` 每个保留时刻四行，包含公共 `frame_idx`、`camera_name`、成品路径、源帧号和源路径、`capture_frame_id`、整数 `host_monotonic_ns` 与 `anchor_host_monotonic_ns`，以及设备时间字符串、时钟域、帧计数和 gap。`timestamp_s=(anchor_host_monotonic_ns-group.t0_ns)/1e9`，其中 `t0_ns` 来自 session 开始的主机单调时钟。`offset_to_anchor_ns` 是每路接收时间相对锚点之差。`timestamp_ns=None`，避免把主机 perf-counter 误称为绝对时间或曝光时间。设备时间不参与跨设备配对。未使用记录及原因保存在 `unmatched_frames.csv`。ZED 一行代表左右两张图。

Reader 只读取成品帧表，不读取原始时间 CSV 做匹配。相机筛选不改变公共时间或对应关系。`get_sequence_timeline(0)` 返回已保留 ZED 帧号及实际相对秒，`get_sequence_fps(0)` 返回名义 30 FPS，不能用帧号除以 FPS 代替时间。编号间隙使既有跟踪／Motion 邻接逻辑断段。接收时间配对不证明曝光同步，快速运动误差仍受原始采集限制。

## 去畸变与米制外参

默认返回同尺寸去畸变图和匹配 K。`undistort=False` 返回原图。ZED 使用完整 OpenCV 有理八参数 `k1,k2,p1,p2,k3,k4,k5,k6`，RS 当前零畸变五参数在公共数组末尾补零，原始记录保留五参数及 SDK 模型说明。去畸变返回八个零系数，不使用双目立体校正、不旋转光学坐标。该来源当前只覆盖已归档的零畸变 RS RGB。非零 inverse Brown 不属于现有数据契约。

`group.json.joint_calibration` 显式指向 `calibration/joint/calibration.json`，未绑定时为 null，图像／内参可读而固定外参为空。四组业务录制及独立标定录制的机位固定由采集者确认，业务组共用 `offline_20261023_154104_9c3cdae2` 的联合标定。每组保存其完整证据目录及确认依据。源 `matrix_4x4` 满足 `X_camera=R@X_zed_left+t`，Reader 求逆返回 camera-to-zed_left，单位为米。下游指定 `reference_camera="zed_left", calibration_to_meter=1.0`。原始离线标定状态保持原样，不改采集系统的在线参数。

## 重新迁移的输入和输出

本机原始 `captures` 已清理。下列命令只适用于恢复原始录制和联合标定之后的重建，日常读取无需运行。

入口的 `RunConfig.session_names` 显式选择四段业务录制。`session_20261023_154104_9c3cdae2` 是棋盘格标定录制，迁移时保留在原始 captures 中，仅提供联合标定和证据，不作为数据组迁移。入口从 `PROJECT_PATH_MANAGER.data_root / "captures"` 读取并新建 `CustomData_build/zed_realsense_4_views`。全部成品 JPEG 经两路单线程 CPU worker 逐张字节比较、解码和尺寸核对，libjpeg 诊断导致该组失败，候选结果保留。通过验收后再发布到正式来源。已有候选或正式目录不覆盖。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_zed_realsense.py
```

## 安装时的核验记录

2026-10-23 正式发布四组业务录制，共 6,334 个完整四视角时刻、25,336 张 JPEG（6,255,958,011 字节图片）。全部成品经字节比较与解码。25,336 行来源映射、最近锚点、不复用和实际时间已核对，另抽样四组共 48 个原图／矫正图对及相机投影，并完成每组前 64 个 ZED 编号范围的 CPU capture／相机准备。163 条未使用设备记录对应 220 张原始图片，迁移时保留在 captures 中，已随 2026-10-24 的源目录清理删除。最大整组接收跨度为 20.9895 ms。完整接入验收见 [validation.json](../../../_rundir/CustomMultiview/zed_realsense_4_views/validation.json)。

| session | 完整四视角时刻 | 成品 JPEG |
| --- | ---: | ---: |
| `session_20261023_153301_ca5365fa` | 1,352 | 5,408 |
| `session_20261023_153449_5bf67844` | 1,746 | 6,984 |
| `session_20261023_153637_3640bd46` | 1,464 | 5,856 |
| `session_20261023_153932_5940e279` | 1,772 | 7,088 |

[返回多来源读取](../README.md) · [测试条件与命令](../../../tests/docs/data/custom-multiview.md)
