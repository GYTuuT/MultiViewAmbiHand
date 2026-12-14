# 八视角 rig 的时间轴和缺图

`frame_indexmap` 只列可用图像。`get_sequence_timeline(0)` 保留录制时刻，`multiview_frame_indices` 只列所选相机都有可用图的时刻。例如 `take_001` 有 5,834 个录制时刻，选全八路只能得到 5,639 个完整时刻。需要为缺图保留位置时，从时间轴出发再查实际行。

每次录制对应 `rig_system_8_views/groups/<take>/`，包含 `group.json`、原始 `calib.json`、`index.csv`、`validation_report.json` 与 `cam0`～`cam7` JPEG 目录。逻辑序列为 `recording`。公共相机名 `cam_0`～`cam_7` 通过 `group.json.cameras` 映射到源设备和目录。该来源没有手部真值、bbox、关键点或 MANO 接口。检测／拟合文件和处理日志不参与迁移。

```python
import os
import sys

sys.path.insert(0, os.getcwd())
from ProjectPathManager import PROJECT_PATH_MANAGER
from data.CustomMultiview.dataset_reader import CustomMultiviewsDataReader

root = str(PROJECT_PATH_MANAGER.data_root / "CustomData")
reader = CustomMultiviewsDataReader(
    root, data_source="rig_system_8_views", group_name="take_001",
)
frame_ids, seconds = reader.get_sequence_timeline(0)
raw = reader.fetch_frame_data(0, undistort=False)
corrected = reader.fetch_frame_data(0, undistort=True)
print(len(frame_ids), reader.multiview_frame_indices.shape)
```

原始录制组的帧号保持不变，`frame_indexmap` 仅保存可用图片。完整多视角接口继续取所选视角交集。`get_sequence_timeline(sequence_idx)` 对 rig 从所有源设备建立公共时间轴，再选择相机，因此只选择缺图的 `cam_3` 也保留全部录制时刻。它返回 `(int32 frame_ids, float64 seconds)`，每个时刻取完整帧表中各视角记录时间的中位数，减去全组最早记录时间后除以 1e6。帧元数据按实际帧表保留该视角的整数 `source_start_us`／`source_end_us` 或 `source_timestamp_us`，并返回自身 `timestamp_s`。该时钟不被解释为 Unix 时间。原始组名义 FPS 为 60，不用于替代真实秒时间。手机和 ego 的公共时间轴沿用原有选中视角帧域和时间意义，旧平面手机无时间元数据时返回 NaN 秒。

`take_001` 的原始帧为 0～5833，共 5,834 个时刻、46,477 张 1920×1200（宽×高）JPEG。其他七路各 5,834 张，`cam3` 缺 195 张，完整八视角时刻为 5,639。没有整组共同缺失的帧号。缺失由 167 段单帧、8 段双帧和4段三帧构成。源时间首末跨度约 96.98043 秒，按 `frame/60` 会累计偏差约 0.236 秒。同帧记录时间最大差 2 μs，仅说明记录值接近，不证明实际曝光同步精度。

Reader 默认按供应的 Brown 畸变模型提供同尺寸去畸变针孔图，`undistort=False` 返回原始 JPEG 与原 K／畸变系数。标定中的尺寸是 `(H,W)`，区别于源 `meta.json` 的 `(W,H)`。`rvec/tvec` 按 camera-to-world 解释，Reader 保留标定平移单位。当前毫米解释由迁移前内部投影比较支持，米制消费需显式乘以 0.001。背景匹配抽查可靠对应不足，不能独立确定原始物理精度。该解释的证据范围保存在组元数据中。若其他录制的外参或源像素定义不同，应在来源 IO 和准备入口明确适配后重新构建。

下游 capture 保存完整时间网格和 `image_present=False`／`data_index=-1` 缺图单元，所有网格单元使用公共时间，并保留真实图片的整数源时间。缺图只在展示时生成灰色雪花与 `SIGNAL LOST`，不写成原始 JPEG，也不进入检测和预测。

## 复用 fruit 的两个动作子组

`fruit_p1` 取原帧 601、603、…、4799，处理编号为 0–2099。`fruit_p2` 取 4801、4803、…、12349，编号为 0–3774。两个子组标称 30 FPS。`group.json` 保存 `source_group_directory`、半开 `source_frame_range` 与 `source_frame_step`。原图名、标定、公共时间原点和记录时间保持不变。复制子组时连同父组一起保留，因为 JPEG 目录通过相对链接复用。

[子组准备脚本](../prepare_rig_parts.py)只创建候选目录，已有目标会拒绝覆盖。检查原帧映射和质量清单后再发布。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_rig_parts.py
```

## 原始录制的迁移和恢复

旧的 `hoi`、`dual_hands` 和 `take_001` 源目录已清理。重跑迁移前须先恢复所选组的源文件。

入口内 `RunConfig` 选择源与候选目录。直接执行时依次从 `PROJECT_PATH_MANAGER.data_root` 下的 `hoi`、`dual_hands` 构建对应的 `CustomData_build/rig_system_8_views/groups/<group>`。`take_001` 可通过显式配置重建，不在默认执行范围。仅复制 JPEG、相机标定及图片索引，从源元数据提取采集字段。两个单线程 CPU 工作进程逐张复制、比较原始字节并检查解码，核对画幅、缺帧集合和单路时间单调性，写入验收报告。已有候选目录拒绝覆盖，失败保留现场。脚本不自动发布。

2026-10-22，`take_001` 的 46,477 张图片通过逐字节比较和全量解码，随后发布到 `CustomData/rig_system_8_views/groups/take_001`。从正式路径重新打开 reader 后，完整 capture 与八台相机变换的读写检查均通过。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_rig_system.py
```

### 从损坏的 261115 ZIP 恢复 fruit

`prepare_rig_archive.py` 读取 `C:\Users\gyting\Desktop\261115.zip` 中位于包首、连续存放的 `fruit/`，按本地文件头和 Deflate 流结束位置读取成员，校验 CRC、解压大小和压缩大小，不依赖损坏的中央目录。只提取八路 JPEG、`meta.json`、`calib.json` 和 `index.csv`。检测、MANO 拟合及处理日志仅列入排除记录。读取到下一个主题即停止，不尝试恢复其他主题。

入口的 `RunConfig` 指定原 ZIP、`PROJECT_PATH_MANAGER.data_root / "CustomData_recovery/261115/fruit"` 恢复目录，以及 `CustomData_build/rig_system_8_views/groups/fruit` 候选目录。恢复文件名与帧表对应后，调用现有 `prepare_group()` 完成逐图字节比较和解码检查，候选额外保留 `recovery_report.json`。已有恢复或候选目录拒绝覆盖。入口不自动发布。当前恢复边界仅支持包首连续主题、stored／Deflate 成员及带签名的 32 位 Deflate data descriptor。新输入若使用其他位置或 ZIP 编码，应先扩展该入口并增加对应验证。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_rig_archive.py
```

`fruit` 的源元数据记录开始时间为 `2026-11-15 21:06:01`，共13,033个时刻，原始帧号0～13032，名义60 FPS。104,197张 JPEG 与帧表对应，`cam3` 原始缺67张，其他七路完整。源图2080×1200、`crop_x=160`、1920×1200标定画幅和 `timestamp_ms` 沿用下节的相同读取语义。标定说明明确为相机到cam0的刚体变换、平移毫米。最终可用图像、解码诊断及完整可用八视角数量以发布后的 `validation_report.json` 为准。

2026-11-17 已完成恢复和正式发布。104,213个 ZIP 成员均通过 CRC、解压大小和压缩大小核对。104,197张 JPEG 全部逐字节比较并尝试解码。`cam3` 另有14张源 JPEG 存在解码诊断，原字节保留并列入 `unusable_images.csv`。可用图片104,183张，完整可用八视角时刻12,952个。公共时间首末为0.001596／216.673452秒，跨度216.671856秒，同帧记录时间差最大3.978 ms。capture 的104,264个槽位中81个不可用，分别来自67张原始缺图和14张解码排除。

正式组 `CustomData/rig_system_8_views/groups/fruit` 保存 `recovery_report.json`、`validation_report.json`、`integration_validation.json` 和 `publication_validation.json`。验收覆盖逐图复制与质量、独立时间轴和缺图身份、相机子集重排、24组首／中／末帧的原图裁剪及矫正读取、完整 capture 槽位／源时间／H5 读回，以及毫米到米的相机转换。发布后从正式路径另行复查全量图片计数和24组读图。临时 capture／相机 H5 已清理。原 ZIP 和恢复副本保留。该验收不包含独立测量的物理标定精度、曝光同步精度或手部姿态准确率。

### hoi 与 dual_hands 的 camera JPEG 布局

这两组继续归属 `rig_system_8_views`，各自是独立 group 和 `recording` 序列。按原始清点记录，`hoi` 有15,481个时刻、123,719张 JPEG，`cam3` 缺129张。`dual_hands` 有5,890个时刻、47,043张 JPEG，`cam3` 缺77张。其他七路完整，没有整组共同缺失的原帧号。JPEG 原始画布为宽2080、高1200，采集元数据声明 `crop_x=160`，标定描述裁出后的1920×1200画幅。

原 JPEG 原字节保留。`load_image` 先取 `image[:,160:2080]`，再按 `undistort` 选择是否去畸变。`undistort=False` 表示标定画幅中的原畸变像素，仍会应用必要的采集裁剪。K 已对应该裁剪，主点不再减160。`get_image_size` 和 `image_size_hw` 都是实际返回画幅 `(1200,1920)`。`source_image_size_hw=(1200,2080)` 与 `image_crop_xywh=(160,0,1920,1200)` 保存在组／帧元数据，并冻结到 capture identity。`take_001` 没有裁剪描述，继续返回完整1920×1200源画面。

帧表为 `frame,device,timestamp_ms,path`。十进制毫秒精确转换为 `source_timestamp_us`，不伪造曝光开始或结束时间。公共时间由完整帧表建立，再筛选相机和图像质量，因此 `hoi` 的 `cam3` 第0帧缺失也不改变公共时间原点。原始 CSV 不要求按帧排序。两组同帧记录时间差最大约3.970／3.964 ms。实际首末跨度约257.358832／97.905681秒，不能用 `frame/60` 替代。标定 `notes.rvec_tvec` 明确说明相机到cam0、平移毫米，记录为来源依据，不构成现场物理精度验收。

2026-10-22，`hoi` 已完成全部123,719张源图片的字节比较与解码检查并发布。`cam3` 原始缺图129张，另有55张损坏 JPEG 按无信号处理。可用图像123,664张，完整可用八视角时刻15,297个，保留全部15,481个时刻。损坏原文件保留，地址与诊断见组内 `unusable_images.csv`，统计见 `validation_report.json`。

`dual_hands` 同日完成全部47,043张源图片的字节比较与解码检查并发布。`cam3` 原始缺图77张，另有28张损坏 JPEG。可用图像47,015张，完整可用八视角时刻5,785个，保留全部5,890个时刻。两组均未导入手部检测、关键点、MANO或原处理日志。

### 损坏 JPEG 与可用性

原始 camera JPEG 中存在解码器能返回完整尺寸、但报告熵码流损坏的文件。准备入口在两个独立进程中捕获各文件的 libjpeg 诊断，避免线程间混淆文件归属。没有像素输出或有解码诊断的图片均写入 `unusable_images.csv`，记录原帧号、设备、路径和具体诊断。源 JPEG、复制内容与 `index.csv` 不改写。

Reader 依据该清单排除不可用图片，时间轴仍使用全部原始帧表。capture 中这类槽与缺文件槽一样为 `image_present=False`、`data_index=-1`，展示雪花且跳过模型。验收报告分别记录物理图片数、缺文件帧、不可用帧、可用图像数和完整可用多视角时刻。`decoded_images`／`all_images_decoded` 只表示解码器是否返回像素，不能代替 `usable_images`／`unusable_images` 的质量结果。无诊断的解码也不等于图像内容或物理标定精度已被验证。

[返回多来源读取](../README.md) · [测试条件与命令](../../../tests/docs/data/custom-multiview.md)
