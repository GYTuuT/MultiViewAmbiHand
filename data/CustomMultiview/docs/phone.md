# 手机录像的机位、像素与时间

`mobile_phone_3_views` 沿用历史名称。实际相机数取决于组，按固定外参处理时应显式选 `cam_0`、`cam_1`、`cam_2`。示例见[读取同一时刻](../README.md#读取同一时刻的三台相机)。

手机组默认枚举组元数据声明的相机，`calibrated_camera_names` 列出有固定外参的选中相机。`cam_m` 是采集者确认的动态相机，只有图像和内参。`fetch_frame_data()` 对它返回 `camera_to_world=None`，直接调用固定外参 getter 会产生对应相机名的 `KeyError`。`knownExtr` 使用三个固定相机，动态相机留给自适应相机实验。主要右手先验仅适用于 `legacy`。标定尺度的依据按组核对。

手机分组帧返回 `group_name` 和 `timestamp_s=frame_idx/fps`。手机新增组的 `frame_idx` 是 30 FPS 输出 JPEG 的编号，不是原始 60 FPS MP4 的帧号。原有平面目录没有时间元数据时，新增字段返回 `None`。`CustomMultiviewsDataReader(str(flat_root))` 保持原有平面读取接口。省略 data_source 时 data_dir 继续指向旧手机平面／分组根，不自动定位新集合。`sequence_names`／`num_sequences` 是准确的序列属性，`subject_names`／`num_subjects` 是相同状态的兼容访问。

## 手机像素空间与序列接口

`fetch_frame_data(data_idx)` 默认返回去畸变后的 RGB `uint8` 图像、对应的针孔 `camera_K`、零 `distort_coeffs`、`camera_to_world`、`image_size_hw`，以及 subject、camera、原生帧号和文件名。每台相机根据原始内参和五个畸变系数，以 OpenCV `getOptimalNewCameraMatrix(..., alpha=1)` 计算同尺寸新内参，并复用去畸变映射。`fetch_frame_data(data_idx, undistort=False)` 返回原始 JPEG 像素、原始内参和原始畸变系数。`load_image`、`get_camera_K`、`get_distort_coeffs` 也接受相同的 `undistort` 参数。`get_img=False` 只读取身份与相机参数。外参平移保留标定文件的原始单位。标定文件没有声明长度单位。

[dataset_reader.py](../dataset_reader.py) 导出全局 `CALIBRATION_TO_METER=0.001`，作为已确认 legacy / data605 标定单位到米的换算系数。`get_camera_to_world()` 和帧接口仍返回原始标定平移。knownExtr 等需要米制几何的消费者显式采用该常量并保存本次尺度依据，不能对 reader 输出重复换算。这是单位量级确认，不是新增精密尺度标定。

`iter_view_sequence(subject_idx, cam_idx)` 按原生帧号逐帧读取一个相机流。`iter_multiview_sequence(subject_idx)` 每次返回同一原生帧号下按相机顺序排列的完整视角元组。两种迭代默认返回去畸变后的图像和内参，也可用 `undistort=False` 取得原始序列。`sequence_frame_indices()`、`multiview_frame_indices` 和 `multiview_sequence_frame_indices` 可在解码图像前用于选帧。三视角集合只包含各相机都有的原生帧，单相机流保留自身全部帧。

原有平面源文件没有记录 FPS 或时间戳。`legacy` 迁移元数据记录采集者已确认的 30 FPS。手机新增组的相同输出帧号只是初始视角配对，尚不证明曝光同步。reader 的完整多视角集合按所选相机求帧号交集，各单相机流保留自己的完整帧序列。检测框、手性、裁剪和预测结果由后续阶段产生。WiLoR 检测器使用 BGR，调用方需在检测前转换 reader 输出的 RGB 图像。默认图像的黑边由去畸变重采样产生。检测框、裁剪仿射、预测二维点和多视角针孔投影必须沿用同一像素坐标空间。

## 组与序列

手机组使用 `groups/<group>/{group.json,intrinsics,extrinsics,sequences}`，按 `sequence.json` 识别序列。`data1015` 按物品命名，`legacy` 保留 `subjcet_2` 的原始拼写。下表为整理时的记录。重新抽帧、画幅变换和内参更新见[手机准备](preparation.md#手机解帧与整理)。

| 采集组 | 序列数 | 每序列相机数 | JPEG 数 |
| --- | --- | --- | --- |
| `legacy` | 2 | 3 | 18,501 |
| `data602` | 3 | 4 | 26,820 |
| `data604` | 3 | 4 | 27,508 |
| `data605` | 3 | 4 | 45,496 |
| `data609` | 3 | 4 | 108,512 |
| `data1015` | 6 | 3 | 53,493 |
| 合计 | 20 | — | 280,330 |

`data605` 使用完整的 `calibration_frames_1/output` 内外参，包括 `cam_m` 内参。两套标定的最大旋转差约 0.60°、最大焦距差约 1.31%，按当前外参解释的最大基线长度差约 0.84%。这些比较不构成完整精度验收。手机新增组的畸变系数均为零，设备是否已去畸变尚未确认，因此初期显式使用 `undistort=False` 保留源像素空间。标定角点抽查支持 `camera_to_world` 解释，但视频背景匹配覆盖有限，曝光同步仍未确认。采集者随后确认 data605 与 legacy 使用相同标定长度单位，采用原始平移乘以 0.001 转为米。其他手机新增组的尺度依据仍须分别确认。

## legacy 的外参证据及适用范围

以下记录只对应 `legacy` 在 2026-09-27 核验的数据，区分采集者提供的信息、文件盘点和图像支持的推断。这些背景信息由后续运行配置显式采用，Reader 不转换外参单位。

### 数据范围与时间

相机按 `cam_0`、`cam_1`、`cam_2` 排列，图像尺寸为 1920×1080（宽×高）。当前每段序列的三个相机均具有相同、连续的原生帧号，合计 6167 个完整三视角时刻、18501 张图片。

| 序列目录 | 每相机图片数 | 原生帧号 | 首帧至末帧时间跨度（30 fps） |
| --- | --- | --- | --- |
| `subjcet_2` | 2934 | 0–2933 | 97.767 s |
| `subject_1` | 3233 | 0–3232 | 107.733 s |

采集者确认源帧率为 30 fps，且各视角时间基本同步。初始运行采用相同原生帧号对应的同步映射、各相机零帧偏移，当前两段均从帧 0 开始，因此相对时间为 $t=n/30$ 秒。帧号完整和基本同步不证明曝光时刻严格一致。现有文件没有可用于量化同步误差的时间戳，亚帧偏移与时间漂移尚未测量。后续若从实际运动发现固定偏移，应显式记录同步映射及其依据。

### 相机方向、固定性与尺度

| 项目 | 核验结果 | 依据与限制 |
| --- | --- | --- |
| 外参方向 | 图像证据支持将标定 `rvec/tvec` 解释为 `camera_to_world` | 两段各取帧 0、600、1500、2700，对去畸变图像做对比度增强、SIFT 双向匹配及独立基础矩阵内点筛选。cam_0–cam_1 共 8 组的极线 Sampson 距离中位数为 1.4–2.0 px，按 `world_to_camera` 解释为 76.6–104.8 px。这是方向诊断，不是手部重投影精度评测 |
| 录制期间机位 | 抽样支持相机基本固定 | 两段、三相机共 90 次跨时间背景匹配比较，各次匹配内点位移中位数均小于 0.76 px。不等于每一帧均无抖动 |
| 标定长度单位 | 与毫米解释一致，后续 `knownExtr` 采用原始平移乘以 0.001 转为米 | 采集者提供桌宽约 60–70 cm。图像重建的两条桌面长边间距约 618–627 个标定单位，对应 61.8–62.7 cm |
| 相机基线 | 按毫米解释，cam_0–cam_1、cam_0–cam_2、cam_1–cam_2 分别约 0.813、0.848、0.600 m | 由标定相机中心距离换算，尺度依据仍来自桌宽核验 |

桌面宽度通过 cam_0–cam_1 的桌面纹理匹配三角化、平面拟合和 cam_1、cam_2 中人工选取的桌边射线与平面求交估计。以 `subject_1` 帧 1800 的桌边取点为基准，并用 `subject_1` 帧 600 和 `subjcet_2` 帧 0 重建的桌面平面复核。该结果用于判断单位量级，不是精密尺度校准。不根据 60–70 cm 的中点重新缩放标定。桌面重复纹理会产生误匹配，其他相机对的自动匹配并非全部通过，不能把方向核验解释为整套标定已完成精度验收。

Reader 继续原样返回外参平移。米制转换属于下游 `knownExtr` 相机准备阶段，转换依据应随运行保存。`adaptCam` 使用自身 metric DA3 输出，桌宽与标定基线仅用于独立诊断，不用于修正其尺度。

### 手部场景与后续验证

`legacy` 采集者确认该组每段序列只关注一个主要右手对象。新增组的主要目标先验需分别确认。抽查中，`subjcet_2` 帧 1530–1605 区间可见额外入镜手。

[返回多来源读取](../README.md) · [测试条件与命令](../../../tests/docs/data/custom-multiview.md)
