"""Reference-frame transforms, quaternion interpolation and MANO rotation factors."""

import torch
from torch import Tensor

from common.kinematics import mano_local_to_global_rotations
from common.utils.geometry.rotation_conversions_native import (
    matrix_to_quaternion,
    quaternion_to_matrix,
)

__all__ = [
    "transform_pose_hypotheses_to_reference",
    "transform_pose_reference_to_cameras",
    "transform_roots_to_reference",
    "transform_points_to_cameras",
    "interpolate_quaternion_pairs",
    "weighted_average_quaternions",
    "mano_motion_factors",
    "mano_factors_to_local",
]


def transform_pose_hypotheses_to_reference(
    pose_camera: Tensor, camera_to_reference: Tensor
) -> Tensor:
    """Map ``(V,H,16,4)`` camera poses to reference poses, changing only the root.

    Quaternions are scalar-first; the fifteen finger rotations are local.
    ``camera_to_reference`` has shape ``(V,4,4)`` and maps column vectors.
    Both inputs may have matching leading frame dimensions.
    """
    root_camera = quaternion_to_matrix(pose_camera[..., 0, :])
    root_reference = camera_to_reference[..., None, :3, :3] @ root_camera
    root = matrix_to_quaternion(root_reference)
    return torch.cat((root.unsqueeze(-2), pose_camera[..., 1:, :]), dim=-2)


def transform_roots_to_reference(
    roots_camera: Tensor, camera_to_reference: Tensor
) -> Tensor:
    """Map metre-valued roots ``(...,V,3)`` with ``(...,V,4,4)`` cameras."""
    rotation = camera_to_reference[..., :3, :3]
    return (rotation @ roots_camera.unsqueeze(-1)).squeeze(-1) + camera_to_reference[
        ..., :3, 3
    ]


def transform_pose_reference_to_cameras(
    pose_reference: Tensor, camera_to_reference: Tensor
) -> Tensor:
    """Map ``(...,16,4)`` poses with ``(...,V,4,4)`` cameras to ``(...,V,16,4)``."""
    rotation = camera_to_reference[..., :3, :3].transpose(-1, -2)
    root_reference = quaternion_to_matrix(pose_reference[..., 0, :])
    root = matrix_to_quaternion(rotation @ root_reference.unsqueeze(-3))
    fingers = pose_reference[..., None, 1:, :].expand(
        *camera_to_reference.shape[:-2], 15, 4
    )
    return torch.cat((root.unsqueeze(-2), fingers), dim=-2)


def transform_points_to_cameras(
    points_reference: Tensor, camera_to_reference: Tensor
) -> Tensor:
    """Map metre-valued points ``(...,3)`` to ``(V,...,3)`` for ``(V,4,4)`` cameras.

    For row vectors the inverse rigid transform is ``(P_reference - t) @ R``.
    Cameras may have leading frame dimensions, which must also lead the points.
    """
    batch = camera_to_reference.shape[:-3]
    point_shape = points_reference.shape[len(batch) :]
    rotation = camera_to_reference[..., :3, :3]
    translation = camera_to_reference[..., None, :3, 3]
    points = (points_reference.reshape(*batch, 1, -1, 3) - translation) @ rotation
    return points.reshape(*camera_to_reference.shape[:-2], *point_shape)


def _align_to_reference(quaternions: Tensor, reference: Tensor) -> Tensor:
    dot = (quaternions * reference).sum(dim=-1, keepdim=True)
    return torch.where(dot < 0, -quaternions, quaternions)


def interpolate_quaternion_pairs(
    first: Tensor, second: Tensor, weights: Tensor
) -> Tensor:
    """NLERP ``(...,C,16,4)`` poses using shared ``(C,)`` weights in [0,1]."""
    second = _align_to_reference(second, first)
    weight = weights[:, None, None]
    pose = (1 - weight) * first + weight * second
    return pose / pose.norm(dim=-1, keepdim=True)


def weighted_average_quaternions(
    poses: Tensor, weights: Tensor, reference: Tensor
) -> Tensor:
    """Average ``(k,16,4)`` poses around a ``(16,4)`` reference pose.

    Nonnegative ``(k,)`` weights sum to one and include a positive weight for
    the reference candidate. After hemisphere alignment, that contribution
    keeps each quaternion sum nonzero. This is a local normalized linear mean. Matching leading frame dimensions
    batch independent means.
    """
    aligned = _align_to_reference(poses, reference.unsqueeze(-3))
    pose = (aligned * weights[..., None, None]).sum(dim=-3)
    return pose / pose.norm(dim=-1, keepdim=True)


def mano_motion_factors(pose: Tensor) -> Tensor:
    """Build root and cumulative root-relative rotations for candidate scoring.

    Parameters
    ----------
    pose : Tensor
        MANO parent-local wxyz quaternions ``(...,16,4)`` in reference coordinates.

    Returns
    -------
    Tensor
        ``(...,16,3,3)`` factors [Q,F1,...,F15] with the input dtype and device.
        Fingers are the forward rotation chain with an identity root, not local
        rotations. Adjacent factors supply left increments for Motion scoring.
    """
    local = quaternion_to_matrix(pose)
    identity = torch.eye(3, dtype=local.dtype, device=local.device).expand_as(
        local[..., :1, :, :]
    )
    relative = mano_local_to_global_rotations(
        torch.cat((identity, local[..., 1:, :, :]), dim=-3)
    )
    return torch.cat((local[..., :1, :, :], relative[..., 1:, :, :]), dim=-3)


def mano_factors_to_local(factors: Tensor) -> Tensor:
    """Recover MANO local quaternions from root/cumulative-relative matrices.

    Parameters
    ----------
    factors : Tensor
        Shape (...,16,3,3), ordered as root and five three-joint chains.
        Root is reference-global; every finger factor is relative to the root.

    Returns
    -------
    Tensor
        Owned (...,16,4) wxyz local pose with the input dtype and device.
        Parent transposes cancel the cumulative chain without multiplying by Q.
    """
    fingers = factors[..., 1:, :, :].reshape(*factors.shape[:-3], 5, 3, 3, 3)
    with torch.autocast(device_type=factors.device.type, enabled=False):
        remaining = (
            fingers[..., :-1, :, :].transpose(-1, -2) @ fingers[..., 1:, :, :]
        )
    local = torch.cat((fingers[..., :1, :, :], remaining), dim=-3).flatten(-4, -3)
    matrices = torch.cat((factors[..., :1, :, :], local), dim=-3)
    return matrix_to_quaternion(matrices)
