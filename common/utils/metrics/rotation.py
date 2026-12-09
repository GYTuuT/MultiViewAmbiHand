"""Torch geodesic angular distances for axis-angle, matrix and quaternion inputs."""

import warnings
from collections.abc import Callable

import torch
from torch import Tensor

from ..geometry.rotation_conversions import (
    axis_angle_to_matrix,
    axis_angle_to_quaternion,
)

__all__ = ["RotationDistance"]


class RotationDistance:
    """Compute geodesic distances between 3D rotations in SO(3) space.

    Supports axis-angle, rotation matrix, and quaternion representations.
    The geodesic distance represents the minimum rotation angle in [0, π].

    Attributes
    ----------
    EXPECTED_DATA_FORMAT : dict
        Mapping from rotation type to expected tensor shape.
        Keys: 'aa' (axis-angle), 'rmt' (rotation matrix), 'quat' (quaternion).
    input_type : str
        Selected input rotation representation type.
    aa_2_quat : Callable
        Converter from axis-angle to quaternion.
    aa_2_rmt : Callable
        Converter from axis-angle to rotation matrix.
    """

    EXPECTED_DATA_FORMAT = {
        "aa": (None, 3),  # Axis-angle rotation vectors, shape (..., 3)
        "rmt": (None, 3, 3),  # Rotation matrices, shape (..., 3, 3)
        "quat": (None, 4),  # Quaternions, shape (..., 4)
    }

    def __init__(
        self,
        input_type: str = "aa",
        aa_2_quat: Callable = axis_angle_to_quaternion,
        aa_2_rmt: Callable = axis_angle_to_matrix,
    ) -> None:
        """Initialize rotation distance calculator.

        Parameters
        ----------
        input_type : str, optional
            Input rotation representation type. Must be one of {'aa', 'rmt', 'quat'}.
            Default: 'aa'.
        aa_2_quat : Callable, optional
            Function to convert axis-angle to quaternion. Default: axis_angle_to_quaternion.
        aa_2_rmt : Callable, optional
            Function to convert axis-angle to rotation matrix. Default: axis_angle_to_matrix.

        Raises
        ------
        ValueError
            If `input_type` is not one of the supported types.
        """
        if input_type not in self.EXPECTED_DATA_FORMAT:
            raise ValueError(
                f"input_type must be one of {list(self.EXPECTED_DATA_FORMAT.keys())}"
            )

        self.input_type = input_type
        self.aa_2_quat = aa_2_quat
        self.aa_2_rmt = aa_2_rmt

    def __call__(self, r1: Tensor, r2: Tensor, **kwargs) -> Tensor:
        """Compute angular distance between two rotations.

        This is a shorthand for calling `forward()` directly.

        Parameters
        ----------
        r1 : Tensor
            First rotation. Shape depends on `input_type`:
            - 'aa': (..., 3)
            - 'rmt': (..., 3, 3)
            - 'quat': (..., 4)
        r2 : Tensor
            Second rotation. Must have the same shape as `r1`.
        **kwargs
            Additional arguments passed to the underlying distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.
        """
        return self.forward(r1, r2, **kwargs)

    def _check_rotations_shape(self, rotation_type: str, rotations: Tensor) -> None:
        """Assert rotation tensor matches expected shape for its type."""
        if rotation_type not in self.EXPECTED_DATA_FORMAT:
            raise ValueError(f"Unsupported rotation type: {rotation_type}")

        if rotation_type == "aa":
            if not (rotations.ndim >= 2 and rotations.shape[-1] == 3):
                raise ValueError(
                    f"Expected shape (..., 3) for axis-angle, got {rotations.shape}"
                )
        elif rotation_type == "rmt":
            if not (rotations.ndim >= 3 and rotations.shape[-2:] == (3, 3)):
                raise ValueError(
                    f"Expected shape (..., 3, 3) for rotation matrix, got {rotations.shape}"
                )
        elif rotation_type == "quat" and not (
            rotations.ndim >= 2 and rotations.shape[-1] == 4
        ):
            raise ValueError(
                f"Expected shape (..., 4) for quaternion, got {rotations.shape}"
            )

    def forward(self, r1: Tensor, r2: Tensor, **kwargs) -> Tensor:
        """Dispatch to the appropriate distance computation method.

        Parameters
        ----------
        r1 : Tensor
            First rotation. Shape depends on `input_type`.
        r2 : Tensor
            Second rotation. Must match shape of `r1`.
        **kwargs
            Additional arguments passed to the distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `input_type` is not one of the supported types.
        """
        distance_func = {
            "aa": self.axis_angle_distance,
            "rmt": self.rotation_matrix_distance,
            "quat": self.quaternion_distance,
        }

        if self.input_type not in distance_func:
            raise ValueError(f"Unsupported input type: {self.input_type}")

        return distance_func[self.input_type](r1, r2, **kwargs)

    def axis_angle_distance(
        self, r1: Tensor, r2: Tensor, dist_method: str = "quat", **kwargs
    ) -> Tensor:
        """Compute geodesic distance between axis-angle rotation vectors.

        Converts axis-angle vectors to quaternions or rotation matrices,
        then computes the angular distance.

        Parameters
        ----------
        r1 : Tensor
            First axis-angle rotation vector. Shape: (..., 3).
        r2 : Tensor
            Second axis-angle rotation vector. Shape: (..., 3).
        dist_method : str, optional
            Computation method. Must be 'quat' (quaternion) or 'rmt' (rotation matrix).
            Default: 'quat'.
        **kwargs
            Additional arguments passed to the underlying distance method.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes, or if `dist_method` is unsupported.
        """
        self._check_rotations_shape("aa", r1)
        self._check_rotations_shape("aa", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        if dist_method == "quat":
            r1_quat = self.aa_2_quat(r1)
            r2_quat = self.aa_2_quat(r2)
            return self.quaternion_distance(r1_quat, r2_quat)
        elif dist_method == "rmt":
            r1_rmt = self.aa_2_rmt(r1)
            r2_rmt = self.aa_2_rmt(r2)
            return self.rotation_matrix_distance(r1_rmt, r2_rmt)
        else:
            raise ValueError(
                f"Unsupported distance method: {dist_method}, must be 'quat' or 'rmt'"
            )

    def quaternion_distance(
        self,
        r1: Tensor,
        r2: Tensor,
        normalize: bool = True,
        eps: float = 1e-6,
        **kwargs,
    ) -> Tensor:
        """Compute geodesic distance between quaternion representations.

        Uses the formula: distance = 2 * arccos(|q1 · q2|).

        Parameters
        ----------
        r1 : Tensor
            First quaternion. Shape: (..., 4).
        r2 : Tensor
            Second quaternion. Shape: (..., 4).
        normalize : bool, optional
            Whether to normalize input quaternions to unit length. Default: True.
        eps : float, optional
            Numerical stability epsilon for arccos domain clamping. Default: 1e-6.
        **kwargs
            Ignored. Present for API consistency.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.

        Notes
        -----
        The eps parameter is crucial for gradient-based optimization as arccos
        has infinite derivative at domain boundaries ±1.
        """
        if eps <= 1e-8:
            warnings.warn(
                "Using a very small epsilon value can lead to numerical instability. "
                "Consider using a larger value like 1e-6 or 1e-5.",
                stacklevel=1,
            )

        self._check_rotations_shape("quat", r1)
        self._check_rotations_shape("quat", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        if normalize:
            r1 = r1 / torch.norm(r1, dim=-1, keepdim=True)
            r2 = r2 / torch.norm(r2, dim=-1, keepdim=True)

        dot = torch.sum(r1 * r2, dim=-1)
        abs_dot = torch.abs(dot)
        clipped_dot = torch.clamp(abs_dot, min=0.0 + eps, max=1.0 - eps)
        distance = 2.0 * torch.acos(clipped_dot)

        return distance

    def rotation_matrix_distance(
        self, r1: Tensor, r2: Tensor, eps: float = 1e-6, **kwargs
    ) -> Tensor:
        """Compute geodesic distance between rotation matrix representations.

        Uses the formula: theta = arccos((trace(R1 @ R2^T) - 1) / 2).

        Parameters
        ----------
        r1 : Tensor
            First rotation matrix. Shape: (..., 3, 3).
        r2 : Tensor
            Second rotation matrix. Shape: (..., 3, 3).
        eps : float, optional
            Numerical stability epsilon for arccos domain clamping. Default: 1e-6.
        **kwargs
            Ignored. Present for API consistency.

        Returns
        -------
        Tensor
            Angular distance in radians, range [0, π]. Shape: (...).

        Raises
        ------
        ValueError
            If `r1` and `r2` have mismatched shapes.
        """
        if eps <= 1e-8:
            warnings.warn(
                "Using a very small epsilon value can lead to numerical instability. "
                "Consider using a larger value like 1e-6 or 1e-5.",
                stacklevel=1,
            )

        self._check_rotations_shape("rmt", r1)
        self._check_rotations_shape("rmt", r2)

        if r1.shape != r2.shape:
            raise ValueError(f"Shape mismatch: {r1.shape} != {r2.shape}")

        R_relative = torch.matmul(r1, torch.transpose(r2, -2, -1))
        trace = torch.diagonal(R_relative, dim1=-2, dim2=-1).sum(-1)
        argument = (trace - 1.0) / 2.0
        argument = torch.clamp(argument, min=-1.0 + eps, max=1.0 - eps)
        distance = torch.acos(argument)

        return distance
