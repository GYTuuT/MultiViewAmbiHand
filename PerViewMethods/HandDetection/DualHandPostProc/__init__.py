"""Offline dual-hand bbox post-processing."""

from .boxes import DualHandBoxResult
from .pipeline import postprocess_dual_hand_detections

__all__ = ["DualHandBoxResult", "postprocess_dual_hand_detections"]
