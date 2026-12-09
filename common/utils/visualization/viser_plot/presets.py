"""Apply bounded lighting presets through the public viser scene API."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from viser import SceneApi
from viser.transforms import SO3

from .types import RenderPresetName, UpDirection

_VIEWER_ROOT = "/__viser_plot__"


def _apply_render_preset(
    scene: SceneApi,
    preset: RenderPresetName,
    *,
    up_direction: UpDirection,
    show_grid: bool,
) -> None:
    """Replace viewer-owned lights and ground with one stock-viser preset."""
    scene.remove_by_name(_VIEWER_ROOT)
    scene.configure_fog(near=1.0, far=100.0, enabled=False)

    if preset == "analysis":
        scene.configure_environment_map(None, background=False)
        scene.configure_default_lights(enabled=True, cast_shadow=False)
        shadow_opacity = 0.0
    elif preset == "studio":
        scene.configure_default_lights(enabled=False)
        scene.configure_environment_map(
            "studio", background=False, environment_intensity=0.8
        )
        scene.add_light_directional(
            f"{_VIEWER_ROOT}/key_light",
            intensity=2.0,
            cast_shadow=True,
            wxyz=_downward_light_wxyz(up_direction),
        )
        shadow_opacity = 0.22
    elif preset == "pbr":
        scene.configure_default_lights(enabled=False)
        scene.configure_environment_map(
            "warehouse",
            background=True,
            background_blurriness=0.3,
            background_intensity=0.8,
            environment_intensity=1.0,
        )
        scene.add_light_directional(
            f"{_VIEWER_ROOT}/key_light",
            intensity=1.25,
            cast_shadow=True,
            wxyz=_downward_light_wxyz(up_direction),
        )
        shadow_opacity = 0.18
    else:  # pragma: no cover - ViserPlot validates this boundary.
        raise ValueError(f"unsupported render preset: {preset}")

    if show_grid:
        scene.add_grid(
            f"{_VIEWER_ROOT}/grid",
            width=10.0,
            height=10.0,
            plane=_grid_plane(up_direction),
            cell_size=0.1,
            section_size=0.5,
            infinite_grid=True,
            fade_distance=100.0,
            shadow_opacity=shadow_opacity,
            plane_opacity=0.0,
        )


def _grid_plane(up_direction: UpDirection) -> Literal["xy", "xz", "yz"]:
    axis = up_direction[-1]
    if axis == "x":
        return "yz"
    if axis == "y":
        return "xz"
    return "xy"


def _downward_light_wxyz(up_direction: UpDirection) -> np.ndarray:
    rotations = {
        "+z": SO3.identity(),
        "-z": SO3.from_x_radians(math.pi),
        "+y": SO3.from_x_radians(-math.pi / 2.0),
        "-y": SO3.from_x_radians(math.pi / 2.0),
        "+x": SO3.from_y_radians(math.pi / 2.0),
        "-x": SO3.from_y_radians(-math.pi / 2.0),
    }
    return np.asarray(rotations[up_direction].parameters(), dtype=np.float64)
