"""Pure fisheye projection and crop-geometry operations for HOT3D frames."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._base.joint_supervision import joint_image_support

__all__ = [
    "build_fisheye624_crop_map",
    "compute_joint_validity",
    "crop_camera_intrinsics",
    "fisheye624_project_points",
]

# FISHEYE624 parameter layout shared by Aria cameras:
# [f, cu, cv, k0..k5 (radial theta polynomial), p0, p1 (tangential), s0..s3
#  (thin prism)].
FISHEYE624_PARAM_SIZE = 15


def fisheye624_project_points(
    points_camera: NDArray[np.floating], projection_params: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Project camera-space points through the Aria FISHEYE624 model.

    Implements the official ``FisheyeRadTanThinPrism<6, tangential, thin
    prism, single-focal>`` model from projectaria_tools: an atan-based theta
    polynomial absorbs the strong radial distortion of the Aria fisheye
    lenses, while tangential and thin-prism terms absorb the residual
    decentering. A pinhole approximation of the same parameters misplaces
    hands by hundreds of pixels, so every HOT3D pixel computation must go
    through this projection.

    Parameters
    ----------
    points_camera : numpy.ndarray
        OpenCV camera-space points in metres. Shape: (N, 3).
    projection_params : numpy.ndarray
        FISHEYE624 parameter vector. Shape: (15,).

    Returns
    -------
    numpy.ndarray
        Source-image pixel coordinates. Shape: (N, 2). Dtype: float32.

    Notes
    -----
    The model is symmetric under point inversion, so points behind the camera
    project like their negated counterparts instead of mirroring; callers
    decide whether such rows are meaningful.
    """
    params = np.asarray(projection_params, dtype=np.float64).reshape(
        FISHEYE624_PARAM_SIZE
    )
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    focal, principal_u, principal_v = params[0], params[1], params[2]
    radial = params[3:9]
    tangential = params[9:11]
    thin_prism = params[11:15]

    ab = points[:, :2] / points[:, 2:3]
    radius = np.linalg.norm(ab, axis=1, keepdims=True)
    theta = np.arctan(radius)
    theta_squared = theta * theta
    theta_radial = np.ones_like(theta)
    for order in range(6):
        theta_radial = theta_radial + radial[order] * theta ** (2 * order + 2)
    # Limit th/r -> 1 for rays on the optical axis
    theta_over_radius = np.where(
        radius < 1e-12, 1.0, theta / np.maximum(radius, 1e-12)
    )
    distorted = theta_radial * theta_over_radius * ab

    # Tangential decentering: 2 (p . x_r) x_r + |x_r|^2 p
    distorted_squared_norm = np.sum(distorted**2, axis=1, keepdims=True)
    dot = 2.0 * (
        distorted[:, 0:1] * tangential[0] + distorted[:, 1:2] * tangential[1]
    )
    uv = distorted + dot * distorted + distorted_squared_norm * tangential[None, :]

    # Thin prism: independent r^2 / r^4 shifts per axis
    powers = np.concatenate(
        (distorted_squared_norm, distorted_squared_norm**2), axis=1
    )
    uv = uv.copy()
    uv[:, 0:1] = (
        uv[:, 0:1] + thin_prism[0] * powers[:, 0:1] + thin_prism[1] * powers[:, 1:2]
    )
    uv[:, 1:2] = (
        uv[:, 1:2] + thin_prism[2] * powers[:, 0:1] + thin_prism[3] * powers[:, 1:2]
    )
    pixels = focal * uv + np.asarray([principal_u, principal_v])[None, :]
    return np.asarray(pixels, dtype=np.float32)


def crop_camera_intrinsics(fov: float, crop_size: int) -> NDArray[np.float32]:
    """Build the pinhole intrinsics of one GT-conditioned virtual crop camera.

    Official HOT3D hand crops parameterize each per-hand virtual camera by a
    scalar field of view. Converting per requested crop size (instead of
    storing pixels) keeps the same crop usable at any model resolution.

    Parameters
    ----------
    fov : float
        Full field of view of the crop camera in radians. Expected to be in
        (0, pi). This function does not validate the value.
    crop_size : int
        Square crop resolution in pixels. Expected to be positive.

    Returns
    -------
    numpy.ndarray
        OpenCV intrinsics with an isotropic focal length. Shape: (3, 3).
        Dtype: float32.
    """
    focal = crop_size / 2.0 / np.tan(fov / 2.0)
    center = (crop_size - 1) / 2.0
    return np.asarray(
        [[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def build_fisheye624_crop_map(
    projection_params: NDArray[np.floating],
    camera_to_world: NDArray[np.floating],
    crop_camera_to_world: NDArray[np.floating],
    fov: float,
    crop_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build the backward warp grid from one virtual crop camera to its source.

    HOT3D source images keep their raw fisheye distortion, so producing a
    pinhole hand crop requires resampling the source image along the rays of
    the GT-conditioned crop camera. This helper precomputes that mapping once
    per sample as two ``cv2.remap`` coordinate grids; only the projection
    direction of the FISHEYE624 model is needed because every destination
    pixel unprojects through the exactly known crop pinhole.

    Parameters
    ----------
    projection_params : numpy.ndarray
        FISHEYE624 parameters of the source stream. Shape: (15,).
    camera_to_world : numpy.ndarray
        Source camera pose ``[R_w | t_w; 0 | 1]`` with
        ``X_world = T @ X_camera``. Shape: (4, 4).
    crop_camera_to_world : numpy.ndarray
        Virtual crop camera pose ``[R_c | t_c; 0 | 1]``. Shape: (4, 4).
    fov : float
        Full field of view of the crop camera in radians.
    crop_size : int
        Square crop resolution in pixels.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``map_x`` and ``map_y`` grids of source-image pixel coordinates for
        ``cv2.remap``. Shape: (crop_size, crop_size) each. Dtype: float32.
        Source locations outside the fisheye frame remap to border pixels.
    """
    intrinsics = crop_camera_intrinsics(fov, crop_size)
    focal = float(intrinsics[0, 0])
    center = float(intrinsics[0, 2])
    coords = np.arange(crop_size, dtype=np.float64)
    grid_u, grid_v = np.meshgrid(coords, coords)
    # Crop pixels -> crop-camera rays; only ray direction matters, so the
    # camera translation drops out of the rotation-only world round trip.
    rays_crop = np.stack(
        (
            (grid_u.reshape(-1) - center) / focal,
            (grid_v.reshape(-1) - center) / focal,
            np.ones(crop_size * crop_size),
        ),
        axis=1,
    )
    source_from_crop = (
        np.asarray(camera_to_world, dtype=np.float64)[:3, :3].T
        @ np.asarray(crop_camera_to_world, dtype=np.float64)[:3, :3]
    )
    rays_source = rays_crop @ source_from_crop.T
    pixels = fisheye624_project_points(rays_source, projection_params)
    return (
        np.asarray(pixels[:, 0].reshape(crop_size, crop_size), dtype=np.float32),
        np.asarray(pixels[:, 1].reshape(crop_size, crop_size), dtype=np.float32),
    )


def compute_joint_validity(
    joint3d_camera: NDArray[np.floating],
    joint2d: NDArray[np.floating],
    image_hw: tuple[int, int],
    *,
    source_valid: NDArray[np.bool_] | NDArray[np.integer],
    hand_type_valid: bool,
) -> NDArray[np.bool_]:
    """Tighten source validity with hand-type and observable geometry.

    HOT3D joints are MANO-derived, so the source mask marks derivation
    validity only; observable geometry is the only tightening signal and the
    result is never an occlusion-visibility mask.

    Parameters
    ----------
    joint3d_camera : numpy.ndarray
        Natural-order camera-space joints in metres. Shape: (J, 3).
    joint2d : numpy.ndarray
        Source- or model-image pixel coordinates. Shape: (J, 2).
    image_hw : tuple[int, int]
        Image height and width in pixels.
    source_valid : numpy.ndarray
        Source joint-validity mask. Shape: (J,). It can only be tightened.
    hand_type_valid : bool
        Source confidence in the frame-level hand-type classification.

    Returns
    -------
    numpy.ndarray
        Derived mask aligned with natural MANO joint order. Dtype: bool.
    """
    return (
        joint_image_support(
            np.asarray(joint3d_camera), np.asarray(joint2d), image_hw
        )
        & np.asarray(source_valid, dtype=np.bool_).reshape(-1)
        & bool(hand_type_valid)
    )
