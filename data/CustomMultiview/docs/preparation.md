# 手机视频准备与历史迁移

日常使用见[手机读取与标定](phone.md)。以下命令从仓库根执行，写入候选目录。先检查原始输入、FFmpeg 和目标目录，恢复已清理的材料后再使用对应入口。`data609` 的横向处理针对原竖图，只能对尚未转换的副本执行。

2026-10-24，本机已清理 `PROJECT_PATH_MANAGER.data_root` 下的迁移源目录 `data1015`、`OtherData`、`take_001`、`hoi`、`dual_hands`、`captures`，以及 `CustomData_build`、`CustomMultiviews_data609_cam1_landscape`、`CustomMultiviews_data609_cam1_portrait_backup`。正式 `CustomData` 集合、项目缓存和输出保留，日常读取不依赖已删除目录。重新解帧、迁移配对、标定或恢复 data609 原竖图需要另行恢复相应原始材料。下文迁移记录和成品元数据中的来源路径仅记录历史来源。

## 手机解帧与整理

[prepare.py](../prepare.py) 从 `ZDQ/multiview_CUG/data*/subject_*/cam_*.mp4` 构建旁路集合，排除标定视频和标定可视化视频。入口内 `RunConfig` 通过 `PROJECT_PATH_MANAGER` 配置源数据、原有平面数据和构建目录。输出为 `CustomData_build/mobile_phone_3_views`。现有 18,501 张 JPEG 直接复制到 `legacy`，新视频按 FFmpeg 时间戳经 `fps=30` 解码为从零开始的 `%06d.jpg`，沿用质量 2，不缩放、裁剪或预先去畸变。

构建和单路解帧只写新目录。已有目录会导致 `FileExistsError`，失败的部分输出保留供检查。构建器不自动发布或替换正式数据。完整构建后写入 `build_report.json`。当前入口从 `CustomMultiviews_original` 读取保留的原平面数据，重建输出到新的 `CustomData_build/mobile_phone_3_views`。首次迁移其他机器上的平面目录时，在 `RunConfig` 中指定实际来源。

当前机器的原 MP4 目录已由采集者删除，原平面备份目录也已不可用。元数据中的原视频和原标定路径保留为历史来源。`prepare.py` 依赖这些来源，只能在原始数据可用时重新构建。对现有集合的图像方向调整使用下面的 JPEG 处理入口。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare.py
```

[frame.py](../frame.py) 也可独立处理单段录制或一个视频，命令为 `/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/frame.py -i <视频或单段目录> -o <新的序列输出目录> --fps 30`。输入目录内视频 stem 必须不同。整理整套集合应使用 `prepare.py`。FFmpeg 优先来自 PATH，否则复用已安装的 `imageio_ffmpeg` 二进制，无需另装解码依赖。输入 FPS 由视频头读取作来源记录，解码时使用视频时间戳。

### 当前整理结果

2026-10-13 已完成全部 48 路 MP4 解码并发布分组集合，旧平面目录当时完整保留为 `PROJECT_PATH_MANAGER.data_root / "CustomMultiviews_original"`。同一序列各相机输出帧数一致。验收遍历全部流的计数与连续编号，解码检查各流首/中/末共 162 张图片，并对旧数据的 18,501 张 JPEG 逐张比较字节。`build_report.json` 保存来源与实际计数，`validation_report.json` 保存验收范围，`calibration_check.json` 保存有限的标定角点和视频匹配诊断。这些检查不构成米制精度、曝光同步或完整去畸变状态的证明。

完整成员见[组与序列](phone.md#组与序列)。

## data1015 统一画幅与物品优先命名

[prepare_data1015.py](../prepare_data1015.py) 从 `PROJECT_PATH_MANAGER.data_root / "data1015"` 的 `subject_*/{book,cup,fruit}/cam_*.mp4` 生成单一 `data1015` group。六段序列为 `book_subject_1`、`book_subject_2`、`cup_subject_1`、`cup_subject_2`、`fruit_subject_1`、`fruit_subject_2`。每段序列仍保留三路固定相机和独立时间线，`sequence.json` 分别保存原受试者和物品。

所有图像统一为宽 1080、高 608 的横向画幅和 30 FPS，编号从 `000000.jpg` 开始。`subject_1/book` 的 `cam_0/2` 裁剪 `y∈[656,1264)`。其 `cam_1` 逆时针旋转 90° 后从 1920×1080 下采样到 1080×608。其余五段的 `cam_0/2` 从 1920×1080 下采样。`cam_1` 裁剪 `x∈[656,1264)` 后逆时针旋转 90°。裁剪、旋转、area 缩放和质量 2 的 JPEG 编码在同一次 FFmpeg 处理中完成，不进行预先去畸变。

每路 `cam_*/frames.csv` 保存 `output_frame,output_pts,output_time_base,source_frame,source_pts,source_time_base`，由 FFmpeg 编码前统计提供原解码帧号和 PTS。秒数为 PTS 乘以对应 time base，不以文件行号替代原始时间。Reader 保留现有 `frame_idx/30` 输出网格语义。该表用于追溯原视频采样，不改变已有 Reader 字段。

标定使用本批 `calibration/calibration_frames/output`。单目标定与联合标定同步更新图像尺寸、内参和 `cam_1` 的相机坐标轴。相机位置和原平移单位保留。像素变换含缩放的像素中心偏移，横轴采用 `u_new=(u_old+0.5)*scale_x-0.5`，纵轴同理。相机轴旋转与 data609 的约定相同。原始拟合误差另存为 `source_rms_reproj_err_px`，不能作为新画幅下的重估误差。`group.json.calibration_image_transforms` 和每路元数据分别保存源标定、源视频到统一像素的映射。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/prepare_data1015.py
```

入口内 `RunConfig` 默认将候选输出到 `CustomData_build/mobile_phone_3_views_data1015`。目录必须尚不存在。`frame_limit` 可用于独立目录中的小样本检查，默认 None 执行全片，原始 MP4 和标定均不改动。FFmpeg 使用两条解码、滤镜和编码线程。正式整理覆盖六段序列、十八路视频，建议预留 20 GiB 输出空间。入口完整解码验收全部 JPEG、连续编号、帧时间表、视角计数与统一尺寸，再验证相机变换的解析投影和 Reader 的首／中／末帧，结果写在组内 `build_report.json` 与 `validation_report.json`，不自动发布。

标定角点抽查支持 `camera_to_world` 解释。动作画面的固定背景匹配支持两种源画布的近似缩放关系。解析投影验证只说明图像与相机参数的变换一致，不证明原始物理标定精度。曝光同步、标定平移的米制换算和设备去畸变状态仍未确认。

独立回归测试使用 `tmp_path` 中的真实微型视频验证四种画布／相机组合的裁剪方向、输出尺寸和源 PTS，用独立像素操作验证世界点投影。分组 Reader 测试覆盖物品优先命名。运行 `/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/data/CustomMultiview/test_prepare_data1015.py tests/data/CustomMultiview/io/test_mobile_phone_3_views.py`，无需真实采集、MANO、checkpoint 或 GPU。

2026-10-19 已将完整候选发布到 `PROJECT_PATH_MANAGER.data_root / "CustomData/mobile_phone_3_views/groups/data1015"`。六段序列每路分别为 3,665、4,140、2,220、3,284、2,414、2,108 帧，共 53,493 张 JPEG、17,831 个完整三视角时刻。全部 JPEG 已逐张解码，帧时间表的全部行已用有理数核对原视频帧号 `2*n` 与时间 `n/30`。发布时，原始视频和标定保留在 `data1015`，旧集合两份索引报告备份于 `CustomData_build/mobile_phone_3_views_data1015/publication_backup`。

组内 `removed_border_report.json` 记录七路裁剪视频的全部 42,986 个原始帧检查，被裁区域最大 Y 值为 18–19，处于黑电平 16 附近。`pixel_comparison.json` 记录首／中／末共 54 张图像与独立 OpenCV 源帧变换的比较，PSNR 为 39.83–42.31 dB。`preview.png` 为六段序列的三视角总览。`calibration_check.json` 属于原始标定像素空间，`validation_report.json` 汇总当前画幅的完整验收。解析投影最大差约 `1.7e-13` 像素，只验证变换一致性。

## data609 cam_1 横向画幅

[normalize.py](../normalize.py) 处理现有 `data609/cam_1` JPEG。从 `1920×1080` 画布裁剪 `x∈[656,1264)` 的 `608×1080` 有效区域，再逆时针旋转 90°，输出 `1080×608` 横图，JPEG 质量为 95。三段序列的 9,232、7,622、10,274 帧共 27,128 张图像保留文件名、30 FPS 网格和视角对应。此步骤包含一次 JPEG 再编码，不缩放有效图像，也不估计畸变。

像素坐标变为 `(u_new,v_new)=(v_old,1263-u_old)`，因此 `fx_new=fy_old`、`fy_new=fx_old`、`cx_new=cy_old`、`cy_new=1263-cx_old`，`image_size` 变为 `[608,1080]`。旋转后的相机坐标为 `Q @ camera_old`，其中 `Q=[[0,1,0],[-1,0,0],[0,0,1]]`。`camera_to_world` 的旋转更新为 `R_old @ Q.T`，平移保持不变。单相机与联合标定中的内参和图像尺寸同步更新，径向畸变系数保留，切向系数变为 `p1_new=-p2_old`、`p2_new=p1_old`（当前二者均为零）。该变换保持世界点投影与图像位置一致，无需重新标定。

入口只准备旁路目录 `CustomData_build/mobile_phone_3_views_data609_cam1_landscape`，正式发布需要单独执行。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python data/CustomMultiview/normalize.py
```

`prepare_cam1_landscape(group_dir, output_dir)` 生成替换帧、内外参、组和序列元数据，以及 `cam1_landscape_report.json`。已有输出目录会产生 `FileExistsError`，已旋转的标定尺寸会产生 `ValueError`，避免重复裁剪。验收输出后，`publish_cam1_landscape(group_dir, prepared_dir, backup_dir)` 将原 `cam_1` 目录移至新的备份目录，备份被替换的 JSON，再发布替换文件。发布期间须关闭 reader，随后重新构造 reader。多个目录与文件按顺序替换，中断时原图和参数保留在备份中。`group.json.image_transforms.cam_1` 保存原像素到新像素及相机坐标的映射。reader 直接读取处理后的图像和参数，按每台相机分别管理尺寸，无需运行时额外旋转。

如果日后从原 MP4 重建，`prepare.py` 仍产出源画幅，需在该集合上再次执行上述准备与发布步骤。`calibration_check.json` 中原标定角点和原视频的诊断仍属于原像素空间，比较处理后的图像时应先应用保存的映射。

已完成三段序列全部 27,128 张图像的发布。发布时，原竖图及被替换的 JSON 保留在 `PROJECT_PATH_MANAGER.data_root / "CustomMultiviews_data609_cam1_portrait_backup"`。验收逐张解码原图与横图、核对尺寸和全部连续编号，并在每段序列抽查九帧的再编码差异（PSNR 约 51.15–52.31 dB）。用实际标定参数变换 1,000 个测试世界点，投影坐标与像素变换的最大差异约 `9.1e-11` 像素。后者验证解析变换，不证明原始标定精度。发布后的 reader 已验证三段序列首/中/末帧在源像素和默认针孔模式下均能读取。其他相机保留原尺寸。详细结果见组内 `cam1_landscape_report.json`，集合根 `validation_report.json.geometry_updates` 指向该报告。上述入口适用于尚未处理的副本，当前正式数据不应重复转换。

[返回多来源读取](../README.md) · [测试条件与命令](../../../tests/docs/data/custom-multiview.md)
