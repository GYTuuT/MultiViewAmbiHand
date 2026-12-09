"""Native inference conversions for column-vector rotations (``p_out = R @ p``).

The conversion functions and ``RotationCvt`` preserve batch dimensions, input
container, floating dtype and device. NumPy uses CPU. Tensors support float16,
bfloat16, float32 and float64 on CPU and CUDA. Angles are in radians and
quaternions use real-first (w, x, y, z) order. Use the module for inference.
On first use each backend loads its local shared library, building it if needed.
"""

import subprocess
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "quaternion_to_matrix",
    "matrix_to_quaternion",
    "euler_angles_to_matrix",
    "matrix_to_euler_angles",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "axis_angle_to_quaternion",
    "quaternion_to_axis_angle",
    "rotation_6d_to_matrix",
    "matrix_to_rotation_6d",
    "RotationCvt",
]

_Array = TypeVar("_Array", Tensor, np.ndarray)
_LIBRARY_DIR = Path(__file__).with_name("_rotation_native")
_BUILD_SCRIPT = _LIBRARY_DIR / "build.py"


@cache
def _load_backend(backend: str) -> Callable[..., Tensor]:
    if backend == "cuda":
        _load_backend("cpu")  # The CPU library owns the operator schema.
    library = _LIBRARY_DIR / f"rotation_conversions_native_{backend}.so"
    try:
        torch.ops.load_library(str(library))
    except OSError:
        # The builder loads its temporary library. Isolate that registration so
        # this process registers only the atomically installed library.
        subprocess.run(
            [
                sys.executable,
                str(_BUILD_SCRIPT),
                f"--{backend}-only",
                "--output-dir",
                str(_LIBRARY_DIR),
            ],
            check=True,
        )
        torch.ops.load_library(str(library))
    return torch.ops.rotation_conversions.evaluate.default


def _evaluate(
    operation: str, value: _Array, convention: str = "", eps: float = 1e-6
) -> _Array:
    if isinstance(value, np.ndarray):
        array = np.require(
            value, dtype=value.dtype.newbyteorder("="), requirements=["C", "W", "A"]
        )
        if any(stride < 0 for stride in array.strides):
            # A reversed singleton axis can still be marked C-contiguous.
            array = array.copy()
        tensor = torch.from_numpy(array)
    else:
        tensor = value
    backend = tensor.device.type
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"Expected a CPU or CUDA rotation, got {tensor.device}")
    result = _load_backend(backend)(operation, tensor, convention, eps)
    return cast(
        _Array,
        result.numpy().astype(value.dtype, copy=False)
        if isinstance(value, np.ndarray)
        else result,
    )


def quaternion_to_matrix(quaternions: _Array) -> _Array:
    """Convert (..., 4) real-first quaternions to (..., 3, 3) matrices.

    Nonzero quaternion scale cancels in the matrix formula. A zero quaternion
    produces NaNs.
    """
    return _evaluate("quaternion_to_matrix", quaternions)


def matrix_to_quaternion(matrix: _Array) -> _Array:
    """Convert (..., 3, 3) matrices to (..., 4) real-first quaternions.

    Select the best-conditioned component, keeping the first in a tie, and
    choose the quaternion sign with nonnegative real part.
    """
    return _evaluate("matrix_to_quaternion", matrix)


def euler_angles_to_matrix(euler_angles: _Array, convention: str) -> _Array:
    """Compose (..., 3) Euler angles in radians into (..., 3, 3) matrices.

    The three uppercase axes in ``convention`` give the matrix product order.
    Adjacent axes must differ.
    """
    return _evaluate("euler_angles_to_matrix", euler_angles, convention)


def matrix_to_euler_angles(matrix: _Array, convention: str) -> _Array:
    """Extract (..., 3) Euler angles in radians from (..., 3, 3) matrices.

    ``convention`` specifies the three uppercase product axes. The middle
    angle uses asin for distinct outer axes and acos for repeated outer axes.
    """
    return _evaluate("matrix_to_euler_angles", matrix, convention)


def axis_angle_to_matrix(axis_angle: _Array) -> _Array:
    """Convert (..., 3) full-angle rotation vectors to (..., 3, 3) matrices."""
    return _evaluate("axis_angle_to_matrix", axis_angle)


def matrix_to_axis_angle(matrix: _Array) -> _Array:
    """Convert (..., 3, 3) matrices to (..., 3) principal rotation vectors in radians."""
    return _evaluate("matrix_to_axis_angle", matrix)


def axis_angle_to_quaternion(axis_angle: _Array) -> _Array:
    """Convert (..., 3) full-angle rotation vectors to (..., 4) real-first quaternions."""
    return _evaluate("axis_angle_to_quaternion", axis_angle)


def quaternion_to_axis_angle(quaternions: _Array) -> _Array:
    """Convert (..., 4) unit quaternions to (..., 3) rotation vectors in radians.

    The input sign selects the angle branch, including angles above pi.
    """
    return _evaluate("quaternion_to_axis_angle", quaternions)


def rotation_6d_to_matrix(d6: _Array) -> _Array:
    """Orthonormalize two (..., 6) row vectors into (..., 3, 3) matrices.

    Uses ordinary Gram-Schmidt with the input dtype's normalization precision.
    See ``RotationCvt.orthogonalize_r6d_tensor`` for explicit basis repair.
    """
    return _evaluate("rotation_6d_to_matrix", d6)


def matrix_to_rotation_6d(matrix: _Array) -> _Array:
    """Copy the first two rows of (..., 3, 3) matrices into (..., 6) row order."""
    return _evaluate("matrix_to_rotation_6d", matrix)


class RotationCvt:
    """Native inference facade for Euler, matrix, quaternion, axis-angle and 6D inputs.

    Methods preserve the input container, floating dtype and tensor device.
    Euler order defaults to XYZ. Explicit repair methods use Gram-Schmidt with
    canonical-axis fallbacks for input basis vectors shorter than ``eps``.
    """

    @staticmethod
    def euler_2_rmt(euler: _Array, order: str = "XYZ") -> _Array:
        """Compose Euler angles in radians in the specified axis order."""
        return euler_angles_to_matrix(euler, order)

    @staticmethod
    def rmt_2_euler(rmt: _Array, order: str = "XYZ") -> _Array:
        """Extract Euler angles in radians in the specified axis order."""
        return matrix_to_euler_angles(rmt, order)

    @staticmethod
    def rvc_2_rmt(rvc: _Array) -> _Array:
        """Convert full-angle rotation vectors to matrices."""
        return axis_angle_to_matrix(rvc)

    @staticmethod
    def rmt_2_rvc(rmt: _Array) -> _Array:
        """Convert matrices to principal rotation vectors."""
        return matrix_to_axis_angle(rmt)

    @staticmethod
    def r6d_2_rmt(r6d: _Array) -> _Array:
        """Build matrices from their 6D row representation."""
        return rotation_6d_to_matrix(r6d)

    @staticmethod
    def rmt_2_r6d(rmt: _Array) -> _Array:
        """Return the first two rows of each matrix as six components."""
        return matrix_to_rotation_6d(rmt)

    @staticmethod
    def rmt_2_quat(rmt: _Array) -> _Array:
        """Convert matrices to real-first quaternions with nonnegative real part."""
        return matrix_to_quaternion(rmt)

    @staticmethod
    def quat_2_rmt(quaternion: _Array) -> _Array:
        """Convert real-first quaternions to matrices."""
        return quaternion_to_matrix(quaternion)

    @staticmethod
    def quat_2_rvc(quaternion: _Array) -> _Array:
        """Convert real-first unit quaternions to full-angle rotation vectors."""
        return quaternion_to_axis_angle(quaternion)

    @staticmethod
    def rvc_2_quat(rvc: _Array) -> _Array:
        """Convert full-angle rotation vectors to real-first quaternions."""
        return axis_angle_to_quaternion(rvc)

    @staticmethod
    def orthogonalize_r6d_tensor(r6d: _Array, eps: float = 1e-6) -> _Array:
        """Repair two basis vectors packed in (..., 6), retaining their packing.

        Nonfinite components become zero. Short or collinear vectors use a
        canonical axis before the final orthogonalization.
        """
        return _evaluate("orthogonalize_r6d_tensor", r6d, eps=eps)

    @staticmethod
    def orthogonalize_rotation_matrix(rmt: _Array, eps: float = 1e-6) -> _Array:
        """Rebuild (..., 3, 3) right-handed frames from the first two columns.

        ``eps`` is the norm threshold for canonical-axis fallback. The third
        column comes from the normalized cross product of the repaired basis.
        """
        return _evaluate("orthogonalize_rotation_matrix", rmt, eps=eps)
