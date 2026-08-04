"""Public kinematics layers with lazy PyTorch and NumPy exports."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "RotVectorManolayer",
    "RotMatrixManolayer",
    "RotQuaternionManolayer",
    "ManoPcaLayer",
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "convert_finger_order",
    "flip_mano_pose",
    "NumpyManoBasic",
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
]

_TORCH_MANO_EXPORTS = {
    "RotVectorManolayer",
    "RotMatrixManolayer",
    "RotQuaternionManolayer",
    "ManoPcaLayer",
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "convert_finger_order",
    "flip_mano_pose",
}
_NUMPY_MANO_EXPORTS = {
    "NumpyManoBasic",
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
}

if TYPE_CHECKING:
    from .mano import (
        Mano_Rotvec_Mean_Left,
        Mano_Rotvec_Mean_Right,
        ManoPcaLayer,
        RotMatrixManolayer,
        RotQuaternionManolayer,
        RotVectorManolayer,
        convert_finger_order,
        flip_mano_pose,
    )
    from .mano_numpy import (
        NumpyManoBasic,
        NumpyRotMatrixManolayer,
        NumpyRotQuaternionManolayer,
        NumpyRotVectorManolayer,
    )


def __getattr__(name: str) -> Any:
    """Load the implementation module owning a requested public symbol."""
    if name in _TORCH_MANO_EXPORTS:
        module = import_module(".mano", __name__)
    elif name in _NUMPY_MANO_EXPORTS:
        module = import_module(".mano_numpy", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(module, name)
    globals()[name] = value
    return value
