# 选择与准备内置片段

在 **导入同步视频** 中点击片段名，工作台就会载入各路视频和相机标定，直接读取视频时间戳。无需另外上传 JSON。初次使用推荐「手机三视角 · 翻书」，按[操作教程](../README.md#用翻书片段重建双手)先跑前 1 秒。想试广角矫正，可选头戴六视角。想看遮挡时不同相机提供了哪些信息，可选固定阵列的手物交互。

默认打开的「四视角双手示例」由程序生成，独立于这里的八组实拍素材。实拍素材不随 Git 仓库分发。按[项目首页的说明](../../README_zh.md#使用内置多视角片段)将片段目录放入 `MultiViewWebStudio/.built_in_clips/` 后刷新页面。工作台通过各目录中的 `calibration.json` 发现已登记的片段。没有安装时，导入框仍然可以[选择本地录像](input.md)。

## 片段对照表

每段长 20 秒，从 0 秒开始播放。片段标识也是目录名和生成命令使用的名称。

| 界面名称 | 片段标识 | 标称 fps | 每路帧数 |
| --- | --- | ---: | ---: |
| 手机三视角 · 翻书 | `mobile_phone_book_subject_2` | 30 | 600 |
| 手机三视角 · 水果 | `mobile_phone_fruit_subject_2` | 30 | 600 |
| 头戴六视角 · 09/14 | `ego_mocap_2609141353` | 30 | 600 |
| 头戴六视角 · 11/15 | `ego_mocap_2611152055` | 30 | 600 |
| 固定阵列八视角 · 双手动作 | `rig_system_dual_hand` | 60 | 1196 |
| 固定阵列八视角 · 手物交互 | `rig_system_hoi` | 60 | 1196 |
| ZED + RealSense 四视角 · 15:36 | `zed_realsense_10231536` | 30 | 600 |
| ZED + RealSense 四视角 · 15:39 | `zed_realsense_10231539` | 30 | 600 |

## 为什么固定阵列默认用 30 fps

两个 60 fps 的固定阵列窗口各有 4 个时刻缺少完整的八路图像。生成器只编码所有相机都有图像的时刻，保留缺图造成的时间间隔。这样每路都少了 4 帧，之后的动作仍出现在原来的时刻。工作台根据相邻帧的最大间隔把默认处理帧率降到 30 fps，避免连续两个采样时刻取到同一张图。

要查看每个采样时刻实际选中了视频中的哪一帧，请查阅[结果回查示例](results.md#把结果对回原始视频)。

## 从采集数据准备缺失片段

以翻书为例，`.built_in_clips/mobile_phone_book_subject_2/` 中应有 `cam_0.mp4`、`cam_1.mp4`、`cam_2.mp4` 和 `calibration.json`。如果列表里有片段名却无法打开，请检查各路 MP4 的文件名（不含扩展名）和画幅是否与标定一一对应，以及各路视频的逐帧显示时间戳是否一致。

若只有原始采集数据，需要先准备 [CustomData 对应的采集组、标定和图像](../../data/CustomMultiview/README.md)。生成器从 `PROJECT_PATH_MANAGER.data_root / "CustomData"` 读取。翻书片段使用 `mobile_phone_3_views` 下的 `data1015` 组、`book_subject_2` 序列。准备好项目 Python 环境、`ffprobe` 和带 `libx264` 的 `ffmpeg` 后，从仓库根目录运行以下命令。

```bash
PYTHON=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
"$PYTHON" MultiViewWebStudio/scripts/build_test_clips.py mobile_phone_book_subject_2
```

[生成器](../scripts/build_test_clips.py)会逐路编码和校验视频，打印帧数及编码误差，最后将完整目录放入 `.built_in_clips/`。目标目录已存在时会报 `FileExistsError` 并停止。可以在命令末尾列出多个缺失片段标识，省略标识会尝试按顺序生成全部八组。

## 不同来源的画幅和标定

所有内置片段都以 `calibration.json` 中的第一台相机为公共参考，外参平移统一换算为米。请保留文件中的相机顺序。更详细的采集约定见各来源的说明。

- [手机](../../data/CustomMultiview/docs/phone.md)取固定的 `cam_0`、`cam_1`、`cam_2`，按原始帧号和标称帧率定位。
- [头戴六视角](../../data/CustomMultiview/docs/ego.md)保留原生 Double Sphere 画面，执行「抽帧并矫正」时才生成虚拟针孔视图。参考系跟随头戴设备，不能把轨迹直接当作房间坐标。
- [固定阵列](../../data/CustomMultiview/docs/rig.md)使用完整的 2080 × 1200 JPEG，主点已从裁剪画幅换回全图。编码前会对直接入镜和背景屏幕中的人脸区域打码，编码误差按打码后的输入计算。遮挡范围专为表中两个区间设置，换区间时需重新检查画面边缘和屏幕预览。
- [ZED 与 RealSense](../../data/CustomMultiview/docs/zed-realsense.md)使用采集时已配对的四路画面，工作台按视频时间戳同步抽帧。
