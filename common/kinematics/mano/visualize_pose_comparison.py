"""Write an offline 3D comparison of MANO axis-angle and anatomical controls."""

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())

import torch
from plotly import graph_objects as go

from ProjectPathManager import PROJECT_PATH_MANAGER
from common.kinematics.mano import AnatomicalManoLayer, RotVectorManolayer
from common.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from common.utils.visualization.web_plot import WebPlot

_INDEX_PIP_ROTATION = 1  # MANO finger-rotation order, excluding root
_INDEX_PIP_CONTROL = 2  # 22-angle anatomical control order
_INDEX_PIP_JOINT = 6  # Natural order of the 21 decoded joints


@dataclass(frozen=True)
class RunConfig:
    """Set the two comparison angles and the destination HTML file."""

    bend_degrees: float = 45.0
    twist_degrees: float = 45.0
    output_path: Path = (
        PROJECT_PATH_MANAGER.cache_root
        / "mano_pose_comparison"
        / "compare_pose.html"
    )


@torch.inference_mode()
def _build_figure(bend_degrees: float, twist_degrees: float) -> go.Figure:
    model_path = str(PROJECT_PATH_MANAGER.mano_model_dir)
    anatomical = AnatomicalManoLayer(model_path, hand_type="right")
    standard = RotVectorManolayer(model_path, hand_type="right")
    pip_basis = anatomical.anatomical_basis[_INDEX_PIP_ROTATION]
    twist_axis, _, bend_axis = pip_basis.unbind(dim=-1)
    bend_radians = math.radians(bend_degrees)
    twist_radians = math.radians(twist_degrees)

    bend_rotvec = bend_radians * bend_axis
    # Twist the bent finger about the reference axis at the PIP joint.
    twisted_rotation = axis_angle_to_matrix(
        twist_radians * twist_axis
    ) @ axis_angle_to_matrix(bend_rotvec)
    finger_rvc = pip_basis.new_zeros((2, 15, 3))
    finger_rvc[0, _INDEX_PIP_ROTATION] = bend_rotvec
    finger_rvc[1, _INDEX_PIP_ROTATION] = matrix_to_axis_angle(twisted_rotation)
    standard_vertices, _ = standard(
        pip_basis.new_zeros((2, 1, 3)), finger_rvc, pip_basis.new_zeros((2, 10))
    )

    finger_angles = pip_basis.new_zeros((1, 22))
    finger_angles[0, _INDEX_PIP_CONTROL] = bend_radians
    root_rmt = torch.eye(3, dtype=pip_basis.dtype, device=pip_basis.device)[
        None, None
    ]
    anatomy_vertices, anatomy_joints = anatomical(
        root_rmt, finger_angles, pip_basis.new_zeros((1, 10))
    )

    pip_center = anatomy_joints[0, _INDEX_PIP_JOINT]
    axis_directions = torch.stack((bend_axis, twist_axis))
    axis_half_length = 0.028  # metres
    axis_segments = torch.stack(
        (
            pip_center - axis_half_length * axis_directions,
            pip_center + axis_half_length * axis_directions,
        ),
        dim=1,
    )
    anatomy_input = (
        f"finger_angles[0, {_INDEX_PIP_CONTROL}] = {bend_radians:.3f} rad"
    )
    bend_label = f"屈伸 {bend_degrees:g}°"
    plot = WebPlot(
        rows=2,
        cols=2,
        title=(
            "MANO 姿态输入对照 · 食指 PIP<br>"
            '<sup><span style="color:#47e1a2">屈伸轴</span>　'
            '<span style="color:#ffad66">扭转轴</span></sup>'
        ),
    )
    faces = anatomical.faces.numpy()
    # Highlight the same index finger on all four surfaces.
    index_weights = anatomical.lbs_weights[:, 1:4].sum(dim=-1, keepdim=True)
    surface_color = pip_basis.new_tensor([165.0, 180.0, 201.0])
    index_color = pip_basis.new_tensor([76.0, 164.0, 252.0])
    vertex_colors = (
        torch.lerp(surface_color, index_color, index_weights)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    for batch_index, motion in enumerate(
        (bend_label, f"{bend_label} + 扭转 {twist_degrees:g}°")
    ):
        row = batch_index + 1
        rotvec_text = ", ".join(
            f"{value:.3f}"
            for value in finger_rvc[batch_index, _INDEX_PIP_ROTATION].tolist()
        )
        standard_input = (
            f"finger_rvc[{batch_index}, {_INDEX_PIP_ROTATION}] = [{rotvec_text}] rad"
        )
        anatomy_motion = bend_label if row == 1 else f"{bend_label} · 扭转固定为 0°"
        panels = (
            (
                1,
                standard_vertices[batch_index],
                f"常规 MANO · {motion}",
                standard_input,
            ),
            (
                2,
                anatomy_vertices[0],
                f"Anatomical MANO · {anatomy_motion}",
                anatomy_input,
            ),
        )
        for column, vertices, label, pose_input in panels:
            pos = (row, column)
            plot.add_mesh3d(
                vertices.numpy(),
                faces,
                pos=pos,
                panel_title=f"{label}<br><sup>{pose_input}</sup>",
                vertex_colors=vertex_colors,
                opacity=1.0,
                name=label,
            )
            plot.add_segments3d(
                axis_segments[:1].numpy(), pos=pos, color="#47e1a2", width=6.0
            )
            plot.add_segments3d(
                axis_segments[1:].numpy(), pos=pos, color="#ffad66", width=6.0
            )

    points = torch.cat(
        (
            standard_vertices.flatten(0, 1),
            anatomy_vertices[0],
            axis_segments.flatten(0, 1),
        )
    )
    lower, upper = torch.aminmax(points, dim=0)
    center = (lower + upper) * 0.5
    half_span = (upper - lower).max() * 0.55
    x_limits, y_limits, z_limits = torch.stack(
        (center - half_span, center + half_span), dim=1
    ).tolist()
    pip_x, pip_y, pip_z = pip_center.tolist()
    figure = plot.to_figure()
    figure.update_scenes(
        xaxis={"range": x_limits, "visible": False},
        yaxis={"range": y_limits, "visible": False},
        zaxis={"range": z_limits, "visible": False},
        camera={"eye": {"x": 0.67, "y": -1.13, "z": 0.59}},
        bgcolor="#111827",
        annotations=[
            {
                "x": pip_x,
                "y": pip_y,
                "z": pip_z,
                "text": "PIP",
                "showarrow": True,
                "ax": 23,
                "ay": -20,
                "arrowhead": 1,
                "arrowcolor": "#dbeafe",
                "font": {"color": "#dbeafe"},
            }
        ],
    )
    figure.update_layout(margin={"t": 115, "b": 25, "l": 25, "r": 25})
    return figure


def main() -> None:
    """Write the configured figure with Plotly.js embedded for offline viewing."""
    config = RunConfig()
    figure = _build_figure(config.bend_degrees, config.twist_degrees)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        config.output_path,
        include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
    )
    print(config.output_path)


if __name__ == "__main__":
    main()
