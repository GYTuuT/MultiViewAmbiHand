"""Private value types shared by the single-object viser facade."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np

UpDirection: TypeAlias = Literal["+x", "+y", "+z", "-x", "-y", "-z"]
Scale: TypeAlias = float | tuple[float, float, float]
RgbInput: TypeAlias = tuple[int, int, int] | tuple[float, float, float] | np.ndarray
MeshMaterial: TypeAlias = Literal["standard", "toon3", "toon5"]
MeshSide: TypeAlias = Literal["front", "back", "double"]
RenderPresetName: TypeAlias = Literal["analysis", "studio", "pbr"]


@dataclass(frozen=True, slots=True)
class _Pose:
    """Store one validated local-to-parent pose in caller coordinates."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    scale: Scale = 1.0

    def __post_init__(self) -> None:
        position = _finite_tuple("position", self.position, 3)
        quaternion = _finite_tuple("wxyz", self.wxyz, 4)
        quaternion_norm = math.sqrt(sum(value * value for value in quaternion))
        if quaternion_norm <= 0.0:
            raise ValueError("wxyz must have non-zero norm")

        normalized_quaternion = tuple(
            value / quaternion_norm for value in quaternion
        )
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", normalized_quaternion)
        object.__setattr__(self, "scale", _positive_scale(self.scale))


def _finite_tuple(
    name: str, values: tuple[float, ...], expected_length: int
) -> tuple[float, ...]:
    try:
        converted = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if len(converted) != expected_length:
        raise ValueError(f"{name} must contain {expected_length} values")
    if not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{name} must contain only finite values")
    return converted


def _positive_scale(scale: Scale) -> Scale:
    if isinstance(scale, tuple):
        values = _finite_tuple("scale", scale, 3)
        if any(value <= 0.0 for value in values):
            raise ValueError("scale components must be positive")
        return (values[0], values[1], values[2])

    converted = float(scale)
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError("scale must be finite and positive")
    return converted
