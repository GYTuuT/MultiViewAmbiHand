"""Localized text shared by the workspace, player and dialogs."""

import json
from pathlib import Path

__all__ = ["Translator"]

_TEXT = json.loads(
    (Path(__file__).parent / "frontend/content/strings.json").read_text()
)
_PROGRESS_EN = {
    "已排队": "Queued",
    "计算采样映射": "Mapping sample times",
    "准备矫正": "Preparing rectification",
    "抽帧": "Sampling frames",
    "抽帧与矫正": "Sampling and rectifying frames",
    "生成采样视频": "Encoding sampled video",
    "校验采样视频": "Checking sampled video",
    "计算观测": "Computing observations",
    "等待推理设备": "Waiting for inference device",
    "手部检测": "Detecting hands",
    "关联左右手检测框": "Linking left and right hand boxes",
    "单视角估计": "Estimating per-view observations",
    "多视角筛选": "Selecting multiview trajectories",
    "生成视频": "Encoding videos",
    "校验视频": "Checking videos",
    "左手": "Left hand",
    "右手": "Right hand",
}


class Translator:
    """Select interface copy for one browser tab."""

    def __init__(self) -> None:
        self.locale = "zh-CN"

    def __call__(self, key: str, **values: str | int) -> str:
        return _TEXT[self.locale][key].format(**values)

    def progress(self, message: str) -> str:
        if self.locale == "zh-CN":
            return message
        step, *details = message.split(" · ")
        if step in ("单视角估计", "多视角筛选") and details:
            details[-1] = _PROGRESS_EN[details[-1]]
        return " · ".join((_PROGRESS_EN.get(step, step), *details))
