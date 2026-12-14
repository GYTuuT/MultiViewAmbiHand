"""Read source camera calibration and derive the sampled pinhole cameras."""

import json
from math import isfinite
from typing import Literal, NotRequired, TypedDict

import cv2
import numpy as np

from common.utils.geometry.camera_models import DoubleSphereCameraNumpy

__all__ = [
    "Camera",
    "DEFAULT_DS_FOV_DEG",
    "DEFAULT_DS_PITCH_DEG",
    "read_calibration",
    "rectify_camera",
    "validate_ds_angles",
]

DEFAULT_DS_FOV_DEG = 145.0
DEFAULT_DS_PITCH_DEG = 0.0


class Camera(TypedDict):
    """Calibration in its associated image pixels and a common metric reference."""

    K: list[list[float]]
    camera_to_reference: list[list[float]]
    size: list[int]
    camera_model: NotRequired[Literal["pinhole", "double_sphere"]]
    distortion_coeffs: NotRequired[list[float]]


def _numeric_field(record: dict, camera: str, key: str) -> np.ndarray:
    try:
        value = np.asarray(record[key], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{camera} · {key} 无效") from exc
    if not np.isfinite(value).all():
        raise ValueError(f"{camera} · {key} 必须为有限数值")
    return value


def read_calibration(
    content: bytes,
    names: list[str],
    sizes: list[tuple[int, int]],
    *,
    legacy: bool = False,
) -> list[Camera]:
    """Bind uploaded source calibration to decoded views in physical order.

    ``legacy`` permits a K-only built-in fixture whose pixels are already pinhole.
    Double Sphere stores [xi, alpha] separately from the four intrinsic values
    in K. Pinhole distortion uses OpenCV coefficient order, with [] for none.
    Camera-to-reference transforms map optical camera metres to shared metres.
    """
    data = json.loads(content)
    if (
        not isinstance(data, dict)
        or set(data) != set(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("标定 JSON 的相机名须与视频一一对应")
    result: list[Camera] = []
    for name, size in zip(names, sizes, strict=True):
        source = data[name]
        if not isinstance(source, dict) or source.get("size") != list(size):
            raise ValueError(f"{name} · size 须匹配视频画幅")
        unmarked = legacy and not {"camera_model", "distortion_coeffs"}.intersection(
            source
        )
        model = "pinhole" if unmarked else source.get("camera_model")
        if model not in ("pinhole", "double_sphere"):
            raise ValueError(f"{name} · camera_model 须为 pinhole 或 double_sphere")
        coeffs = (
            np.empty(0)
            if unmarked
            else _numeric_field(source, name, "distortion_coeffs")
        )
        if model == "double_sphere":
            if coeffs.shape != (2,) or not 0 <= coeffs[1] <= 1:
                raise ValueError(
                    f"{name} · distortion_coeffs 须为 [xi, alpha]，alpha 在 [0, 1]"
                )
        elif coeffs.shape not in ((0,), (4,), (5,), (8,), (12,), (14,)):
            raise ValueError(
                f"{name} · distortion_coeffs 须为 [] 或 4、5、8、12、14 个 OpenCV 系数"
            )

        k = _numeric_field(source, name, "K")
        if (
            k.shape != (3, 3)
            or not np.allclose(k[2], [0, 0, 1])
            or min(k[0, 0], k[1, 1]) <= 0
            or np.linalg.det(k) == 0
        ):
            raise ValueError(f"{name} · K 须为有效的 3 × 3 内参矩阵")
        if (model == "double_sphere" or coeffs.any()) and (
            k[0, 1] != 0 or k[1, 0] != 0
        ):
            raise ValueError(f"{name} · K 的非对角轴间项在矫正时须为零")
        transform = _numeric_field(source, name, "camera_to_reference")
        rotation = transform[:3, :3] if transform.shape == (4, 4) else None
        if (
            rotation is None
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1)
        ):
            raise ValueError(f"{name} · camera_to_reference 须为 4 × 4 米制刚体变换")
        result.append(
            Camera(
                K=k.tolist(),
                camera_to_reference=transform.tolist(),
                size=list(size),
                camera_model=model,
                distortion_coeffs=coeffs.tolist(),
            )
        )
    return result


def validate_ds_angles(horizontal_fov_deg: float, pitch_deg: float) -> None:
    """Require a finite pinhole field of view and optical-axis pitch in degrees."""
    if not 0 < horizontal_fov_deg < 180:
        raise ValueError("水平视场角须大于 0° 且小于 180°")
    if not isfinite(pitch_deg):
        raise ValueError("俯仰角须为有限数值")


def rectify_camera(
    source: Camera, horizontal_fov_deg: float, pitch_deg: float
) -> tuple[Camera, tuple[np.ndarray, np.ndarray] | None]:
    """Derive one zero-distortion camera and its reusable inverse pixel map.

    DS rays from the output camera rotate into the source optical frame before
    projection. The same rotation composes with the source extrinsic, so the
    virtual camera looks in the chosen direction from the original centre.
    The optional pair of float32 maps addresses source x/y for each output pixel.
    """
    width, height = source["size"]
    k = np.asarray(source["K"], dtype=np.float64)
    distortion = np.asarray(source.get("distortion_coeffs", []))
    rectified = source.copy()
    rectified.update(
        camera_model="pinhole",
        distortion_coeffs=[],
        size=[width + width % 2, height + height % 2],
    )
    if source.get("camera_model") == "double_sphere":
        validate_ds_angles(horizontal_fov_deg, pitch_deg)
        focal = width / (2 * np.tan(np.deg2rad(horizontal_fov_deg) / 2))
        cx, cy = (width - 1) / 2, (height - 1) / 2
        output_k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
        pitch_rad = np.deg2rad(pitch_deg)
        c, s = np.cos(pitch_rad), np.sin(pitch_rad)
        source_from_rectified = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        y, x = np.indices((height, width), dtype=np.float64)
        rectified_rays = np.stack(
            ((x - cx) / focal, (y - cy) / focal, np.ones_like(x)), -1
        )
        source_rays = rectified_rays @ source_from_rectified.T
        ds_parameters = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2], *distortion])
        source_xy, valid = DoubleSphereCameraNumpy.project(
            source_rays, ds_parameters
        )
        source_xy[~valid] = -1
        maps = (
            source_xy[..., 0].astype(np.float32),
            source_xy[..., 1].astype(np.float32),
        )
        rectified["K"] = output_k.tolist()
        reference_from_source = np.array(
            source["camera_to_reference"], dtype=np.float64
        )
        reference_from_source[:3, :3] = (
            reference_from_source[:3, :3] @ source_from_rectified
        )
        rectified["camera_to_reference"] = reference_from_source.tolist()
        return rectified, maps
    if not distortion.any():
        return rectified, None

    size = width, height
    output_k, _ = cv2.getOptimalNewCameraMatrix(k, distortion, size, 1.0, size)
    rectified["K"] = output_k.tolist()
    map_x, map_y = cv2.initUndistortRectifyMap(
        k, distortion, None, output_k, size, cv2.CV_32FC1
    )
    return rectified, (map_x, map_y)
