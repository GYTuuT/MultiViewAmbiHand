# WiLoR Hand Detector

`PerViewMethods.HandDetection.WiLoRDetector` 提供 WiLoR 的单视角、单帧检测器。检测器从原始 BGR 图像预测每只手的原图框、手性及 21 个关键点，可在 CPU 或 CUDA 上使用。

```python
from PerViewMethods.HandDetection.WiLoRDetector import WiLoRHandDetector

detector = WiLoRHandDetector(device="cuda:0")
detections = detector.predict_bgr(image_bgr, confidence=0.3)
```

`image_bgr` 是 OpenCV 顺序的 `H×W×3`、`uint8` 图像。结果的 `boxes_xyxy` 是未扩张的原图像素框，`class_ids` 中 `0` 表示左手、`1` 表示右手，`is_right` 是对应布尔掩码。`keypoints_xy` 和 `keypoint_scores` 保留 WiLoR 检测器的索引顺序，覆盖低置信度关键点。各字段按相同检测顺序排列。`predict_bgr` 的默认值为 `confidence=0.3`、`image_size=512`、`iou_threshold=0.7`。

## 权重

默认路径为项目的 `checkpoints/PerViewMethods/WiLoRDetector/detector_state_dict.pt`。运行时使用 PyTorch、TorchVision、OpenCV 和 NumPy。首次准备权重时，从仓库根目录在装有 Ultralytics 的转换环境运行以下命令。脚本读取 `PROJECT_PATH_MANAGER.wilor_checkpoint_root / "detector.pt"`，该文件反序列化时会执行 pickle，仅用于可信的 WiLoR 原件。生成的权重保留参数键和 dtype，项目的 `checkpoints/` 由 Git 忽略。

```bash
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python PerViewMethods/HandDetection/WiLoRDetector/scripts/convert_wilor_detector.py
```

网络按 [YOLOv8-Pose 的层连接](https://github.com/ultralytics/ultralytics/blob/v8.1.0/ultralytics/cfg/models/v8/yolov8-pose.yaml) 和 WiLoR 发布权重实现。行为对照使用本仓现有 WiLoR 封装及 Ultralytics `8.4.163`。

## 测试

```bash
OMP_NUM_THREADS=2 /home/gyting/miniconda3/envs/env_Pytorch_213/bin/python -m pytest -q tests/PerViewMethods/HandDetection/WiLoRDetector/test_wilor_detector.py
```

真实数据、CUDA 和独立进程对照的命令与资源要求见 [HandDetection 测试指南](../../../tests/docs/PerViewMethods/HandDetection.md)。
