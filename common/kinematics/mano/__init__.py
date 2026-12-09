"""MANO layers and pose conventions with independent Torch and NumPy imports."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "AnatomicalManoLayer",
    "BilateralManoJointDecoder",
    "ManoBasic",
    "ManoPcaLayer",
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "NumpyManoBasic",
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
    "RotMatrixManolayer",
    "RotQuaternionManolayer",
    "RotVectorManolayer",
    "convert_finger_order",
    "flip_mano_pose",
    "mano_global_to_local_rotations",
    "mano_local_to_global_rotations",
]

_MODULE_BY_EXPORT = {
    "AnatomicalManoLayer": ".anatomical",
    "BilateralManoJointDecoder": ".bilateral",
    "ManoBasic": ".model",
    "ManoPcaLayer": ".pca",
    "Mano_Rotvec_Mean_Left": ".pose",
    "Mano_Rotvec_Mean_Right": ".pose",
    "NumpyManoBasic": ".numpy_model",
    "NumpyRotMatrixManolayer": ".numpy_layers",
    "NumpyRotQuaternionManolayer": ".numpy_layers",
    "NumpyRotVectorManolayer": ".numpy_layers",
    "RotMatrixManolayer": ".layers",
    "RotQuaternionManolayer": ".layers",
    "RotVectorManolayer": ".layers",
    "convert_finger_order": ".pose",
    "flip_mano_pose": ".pose",
    "mano_global_to_local_rotations": ".pose",
    "mano_local_to_global_rotations": ".pose",
}

if TYPE_CHECKING:
    from .anatomical import AnatomicalManoLayer
    from .bilateral import BilateralManoJointDecoder
    from .layers import (
        RotMatrixManolayer,
        RotQuaternionManolayer,
        RotVectorManolayer,
    )
    from .model import ManoBasic
    from .numpy_layers import (
        NumpyRotMatrixManolayer,
        NumpyRotQuaternionManolayer,
        NumpyRotVectorManolayer,
    )
    from .numpy_model import NumpyManoBasic
    from .pca import ManoPcaLayer
    from .pose import (
        Mano_Rotvec_Mean_Left,
        Mano_Rotvec_Mean_Right,
        convert_finger_order,
        flip_mano_pose,
        mano_global_to_local_rotations,
        mano_local_to_global_rotations,
    )


def __getattr__(name: str) -> Any:
    """Load the module that owns a public MANO symbol."""
    module_name = _MODULE_BY_EXPORT.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
