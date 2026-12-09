"""Opt-in C++/CUDA evaluation for real-first quaternion and SO(3) operations.

Tensor inputs stay on their device and NumPy arrays use the CPU. Computation
uses FP32 unless all supplied arrays or tensors are FP64. Each backend
 loads its prebuilt shared library on first use. A missing or unloadable
 library is rebuilt for the current environment.
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import torch
from torch import Tensor

from . import quaternion_ops as reference

__all__ = [
    "QuaternionOperations",
    "standardize_quaternion",
    "quaternion_raw_multiply",
    "quaternion_multiply",
    "quaternion_invert",
    "quaternion_apply",
]

_Array = TypeVar("_Array", Tensor, np.ndarray)
_LIBRARY_DIR = Path(__file__).with_name("_quaternion_native")


def _build_backend(device_type: str) -> None:
    from ._quaternion_native.build import install

    install(_LIBRARY_DIR, cpu=device_type == "cpu", cuda=device_type == "cuda")


@cache
def _load_backend(device_type: str) -> Callable[..., Tensor]:
    if device_type == "cuda":
        _load_backend("cpu")  # The CPU library defines the operator schema.
    # The namespace rename also changed the artifact name, so a pre-rename
    # library that loads successfully cannot be mistaken for the current one.
    library = _LIBRARY_DIR / f"quaternion_ops_native_{device_type}.so"
    try:
        if not library.is_file():
            raise OSError(f"missing shared library {library}")
        torch.ops.load_library(str(library))
    except OSError:
        library.unlink(missing_ok=True)
        _build_backend(device_type)
        torch.ops.load_library(str(library))
    return torch.ops.quaternion_ops.evaluate.default


def _numpy_tensor(
    array: np.ndarray, dtype: type[np.float32] | type[np.float64]
) -> Tensor:
    if array.dtype.kind != "f":
        raise TypeError(f"Expected a floating-point array, got {array.dtype}")
    converted = np.asarray(array, dtype=dtype)
    if not converted.flags.writeable or any(
        stride < 0 for stride in converted.strides
    ):
        converted = converted.copy()
    return torch.from_numpy(converted)


def _prepare(
    a: Tensor | np.ndarray, b: Tensor | np.ndarray | None
) -> tuple[Tensor, Tensor | None]:
    if isinstance(a, np.ndarray):
        if b is not None and not isinstance(b, np.ndarray):
            raise TypeError("Inputs must both be tensors or both be NumPy arrays")
        dtype = (
            np.float64
            if a.dtype.type == np.float64
            and (b is None or b.dtype.type == np.float64)
            else np.float32
        )
        return _numpy_tensor(a, dtype), None if b is None else _numpy_tensor(
            b, dtype
        )

    if b is not None and not isinstance(b, Tensor):
        raise TypeError("Inputs must both be tensors or both be NumPy arrays")
    if not a.is_floating_point() or (b is not None and not b.is_floating_point()):
        raise TypeError("Expected floating-point tensors")
    math_dtype = (
        torch.float64
        if a.dtype == torch.float64 and (b is None or b.dtype == torch.float64)
        else torch.float32
    )
    return a.to(dtype=math_dtype), None if b is None else b.to(dtype=math_dtype)


def _needs_reference(a: Tensor, b: Tensor | None) -> bool:
    return (
        torch.compiler.is_compiling()
        or (
            torch.is_grad_enabled()
            and (a.requires_grad or (b is not None and b.requires_grad))
        )
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    )


def _evaluate(
    operation: str | None,
    fallback: Callable[..., Tensor],
    a: _Array,
    b: _Array | None = None,
    *,
    epsilon: float = 1e-8,
    args: tuple = (),
    composite: Callable[..., Tensor] | None = None,
    has_optional_weights: bool = False,
) -> _Array:
    left, right = _prepare(a, b)
    device_type = left.device.type
    if device_type not in ("cpu", "cuda"):
        raise ValueError(f"Expected inputs on CPU or CUDA, got {left.device}")

    if operation is not None and right is not None and left.device != right.device:
        raise ValueError(
            f"Expected inputs on the same device, got {left.device} and {right.device}"
        )
    use_reference = _needs_reference(left, right)
    if operation is not None and not use_reference:
        result = _load_backend(device_type)(operation, left, right, epsilon)
    else:
        function = fallback if composite is None or use_reference else composite
        operands = (
            (left, right) if right is not None or has_optional_weights else (left,)
        )
        if torch.is_autocast_enabled(device_type):
            with torch.autocast(device_type, enabled=False):
                result = function(*operands, *args)
        else:
            result = function(*operands, *args)
    return cast(_Array, result.numpy() if isinstance(a, np.ndarray) else result)


def standardize_quaternion(quaternions: _Array) -> _Array:
    """Choose the quaternion sign with a nonnegative real component.

    Parameters
    ----------
    quaternions : Tensor or ndarray
        Real-first quaternions with shape (..., 4).

    Returns
    -------
    Tensor or ndarray
        Standardized quaternions in the input container and compute dtype.
    """
    return _evaluate("standardize", reference.standardize_quaternion, quaternions)


def quaternion_raw_multiply(a: _Array, b: _Array) -> _Array:
    """Compute the Hamilton product with broadcasting over leading axes.

    Parameters
    ----------
    a, b : Tensor or ndarray
        Real-first quaternions with shape (..., 4).

    Returns
    -------
    Tensor or ndarray
        Product a ⊗ b in the input container and compute dtype.
    """
    return _evaluate("raw_multiply", reference.quaternion_raw_multiply, a, b)


def quaternion_multiply(a: _Array, b: _Array) -> _Array:
    """Compose rotations and choose a nonnegative real component.

    Parameters
    ----------
    a, b : Tensor or ndarray
        Real-first quaternions with shape (..., 4) and broadcastable batches.

    Returns
    -------
    Tensor or ndarray
        Standardized Hamilton product a ⊗ b.
    """
    return _evaluate("multiply", reference.quaternion_multiply, a, b)


def quaternion_invert(quaternion: _Array) -> _Array:
    """Invert a unit quaternion by conjugation.

    Parameters
    ----------
    quaternion : Tensor or ndarray
        Unit real-first quaternions with shape (..., 4).

    Returns
    -------
    Tensor or ndarray
        Conjugated quaternions.
    """
    return _evaluate("conjugate", reference.quaternion_invert, quaternion)


def quaternion_apply(quaternion: _Array, point: _Array) -> _Array:
    """Rotate column-vector points by unit quaternions.

    Parameters
    ----------
    quaternion : Tensor or ndarray
        Unit real-first quaternions with shape (..., 4).
    point : Tensor or ndarray
        Points with shape (..., 3) and a broadcastable leading shape.

    Returns
    -------
    Tensor or ndarray
        Rotated points.
    """
    return _evaluate("apply", reference.quaternion_apply, quaternion, point)


class QuaternionOperations(reference.QuaternionOperations):
    """Evaluate quaternion algebra and SO(3) maps through the native backend.

    Parameters
    ----------
    epsilon : float, default=1e-8
        Lower bound on the tolerances used by the numerical safeguards.

    Notes
    -----
    Methods accept floating-point tensors or NumPy arrays and return the same
    container kind. See the reference class for shapes, units and mean rules.
    Autograd and graph capture retain the equivalent PyTorch composition.

    See Also
    --------
    common.utils.geometry.quaternion_ops.QuaternionOperations
    """

    # Methods keep their reference signatures and numerical contracts.
    def _elementwise(
        self,
        operation: str,
        fallback: Callable[..., Tensor],
        a: _Array,
        b: _Array | None = None,
        *args,
    ) -> _Array:
        return _evaluate(operation, fallback, a, b, epsilon=self.epsilon, args=args)

    def _reference(self) -> reference.QuaternionOperations:
        return reference.QuaternionOperations(self.epsilon)

    def validate_quaternion(self, quaternion: Tensor | np.ndarray) -> None:
        prepared, _ = _prepare(quaternion, None)
        super().validate_quaternion(prepared)

    def conjugate(self, quaternion: _Array) -> _Array:
        return self._elementwise(
            "conjugate", self._reference().conjugate, quaternion
        )

    def hamilton_product(self, q1: _Array, q2: _Array) -> _Array:
        return self._elementwise(
            "raw_multiply", reference.quaternion_raw_multiply, q1, q2
        )

    def normalize(self, quaternion: _Array) -> _Array:
        return self._elementwise(
            "normalize", self._reference().normalize, quaternion
        )

    def quaternion_logarithm(self, quaternion: _Array, handle_pi: bool) -> _Array:
        return self._elementwise(
            "log_pi" if handle_pi else "log",
            self._reference().quaternion_logarithm,
            quaternion,
            None,
            handle_pi,
        )

    def quaternion_exponential(self, pure_quaternion: _Array) -> _Array:
        return self._elementwise(
            "exp", self._reference().quaternion_exponential, pure_quaternion
        )

    def align_with_reference(self, quaternion: _Array, reference: _Array) -> _Array:
        return self._elementwise(
            "align", self._reference().align_with_reference, quaternion, reference
        )

    def to_pure_quaternion(self, quaternion: _Array) -> _Array:
        return self._elementwise(
            "pure", self._reference().to_pure_quaternion, quaternion
        )

    def quaternion_to_log_space_vector(self, quaternions: _Array) -> _Array:
        return self._elementwise(
            "log_vector",
            self._reference().quaternion_to_log_space_vector,
            quaternions,
        )

    def log_space_vector_to_quaternion(self, log_vectors: _Array) -> _Array:
        return self._elementwise(
            "exp_vector",
            self._reference().log_space_vector_to_quaternion,
            log_vectors,
        )

    def geodesic_distance(
        self, quaternion_a: _Array, quaternion_b: _Array, method: str = "log_space"
    ) -> _Array:
        if method == "log_space":
            operation = "distance_log"
        elif method == "arithmetic":
            operation = "distance_arithmetic"
        else:
            raise ValueError(f"Unsupported distance computation method: {method}")
        return self._elementwise(
            operation,
            self._reference().geodesic_distance,
            quaternion_a,
            quaternion_b,
            method,
        )

    def left_jacobian(self, phi: _Array) -> _Array:
        return self._elementwise("jacobian", self._reference().left_jacobian, phi)

    def left_jacobian_inverse(self, phi: _Array) -> _Array:
        return self._elementwise(
            "jacobian_inverse", self._reference().left_jacobian_inverse, phi
        )

    def quaternion_to_rotation_matrix(self, quaternion: _Array) -> _Array:
        return self._elementwise(
            "matrix", self._reference().quaternion_to_rotation_matrix, quaternion
        )

    def rotation_add(self, rotation_a: _Array, rotation_b: _Array) -> _Array:
        return self._elementwise(
            "add", self._reference().rotation_add, rotation_a, rotation_b
        )

    def rotation_subtract(self, rotation_a: _Array, rotation_b: _Array) -> _Array:
        return self._elementwise(
            "subtract", self._reference().rotation_subtract, rotation_a, rotation_b
        )

    def ensure_hemisphere_consistency(self, quaternion_sequence: _Array) -> _Array:
        return _evaluate(
            None,
            self._reference().ensure_hemisphere_consistency,
            quaternion_sequence,
            composite=super().ensure_hemisphere_consistency,
        )

    def arithmetic_mean(
        self, quaternions: _Array, weights: _Array | None = None, dim: int = -2
    ) -> _Array:
        return _evaluate(
            None,
            self._reference().arithmetic_mean,
            quaternions,
            weights,
            args=(dim,),
            composite=super().arithmetic_mean,
            has_optional_weights=True,
        )

    def log_space_mean(
        self, quaternions: _Array, weights: _Array | None = None, dim: int = -2
    ) -> _Array:
        return _evaluate(
            None,
            self._reference().log_space_mean,
            quaternions,
            weights,
            args=(dim,),
            composite=super().log_space_mean,
            has_optional_weights=True,
        )

    def compute_mean(
        self,
        quaternions: _Array,
        weights: _Array | None = None,
        method: str = "arithmetic",
        dim: int = -2,
    ) -> _Array:
        if method == "arithmetic":
            return self.arithmetic_mean(quaternions, weights, dim)
        if method == "log_space":
            return self.log_space_mean(quaternions, weights, dim)
        raise ValueError(f"Unsupported averaging method: {method}")
