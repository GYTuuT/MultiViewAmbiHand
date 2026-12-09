"""Single-frame WiLoR hand detection."""

from .detector import (
    DEFAULT_WILOR_CHECKPOINT_PATH,
    WiLoRDetections,
    WiLoRHandDetector,
)

__all__ = ["DEFAULT_WILOR_CHECKPOINT_PATH", "WiLoRDetections", "WiLoRHandDetector"]
