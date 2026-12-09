"""Public kinematics layers with lazy PyTorch and NumPy exports."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "BilateralManoJointDecoder",
    "RotVectorManolayer",
    "RotMatrixManolayer",
    "RotQuaternionManolayer",
    "ManoPcaLayer",
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "convert_finger_order",
    "flip_mano_pose",
    "mano_local_to_global_rotations",
    "mano_global_to_local_rotations",
    "NumpyManoBasic",
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
    "ArmanoBasic",
    "RotVectorArmanoLayer",
    "NimbleTextureGenerator",
    "NimbleBasic",
    "NimbleOutput",
    "NimblePcaLayer",
    "RotVectorNimbleLayer",
    "RotQuaternionNimbleLayer",
]

_MANO_EXPORTS = {
    "BilateralManoJointDecoder",
    "RotVectorManolayer",
    "RotMatrixManolayer",
    "RotQuaternionManolayer",
    "ManoPcaLayer",
    "Mano_Rotvec_Mean_Left",
    "Mano_Rotvec_Mean_Right",
    "convert_finger_order",
    "flip_mano_pose",
    "mano_local_to_global_rotations",
    "mano_global_to_local_rotations",
    "NumpyManoBasic",
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
}
_ARMANO_EXPORTS = {"ArmanoBasic", "RotVectorArmanoLayer"}
_NIMBLE_EXPORTS = {
    "NimbleBasic",
    "NimbleOutput",
    "NimblePcaLayer",
    "NimbleTextureGenerator",
    "RotVectorNimbleLayer",
    "RotQuaternionNimbleLayer",
}

if TYPE_CHECKING:
    from .armano import ArmanoBasic, RotVectorArmanoLayer
    from .mano import (
        BilateralManoJointDecoder,
        Mano_Rotvec_Mean_Left,
        Mano_Rotvec_Mean_Right,
        ManoPcaLayer,
        NumpyManoBasic,
        NumpyRotMatrixManolayer,
        NumpyRotQuaternionManolayer,
        NumpyRotVectorManolayer,
        RotMatrixManolayer,
        RotQuaternionManolayer,
        RotVectorManolayer,
        convert_finger_order,
        flip_mano_pose,
        mano_global_to_local_rotations,
        mano_local_to_global_rotations,
    )
    from .nimble import (
        NimbleBasic,
        NimbleOutput,
        NimblePcaLayer,
        NimbleTextureGenerator,
        RotQuaternionNimbleLayer,
        RotVectorNimbleLayer,
    )


def __getattr__(name: str) -> Any:
    """Load the implementation module owning a requested public symbol."""
    if name in _MANO_EXPORTS:
        module = import_module(".mano", __name__)
    elif name in _ARMANO_EXPORTS:
        module = import_module(".armano", __name__)
    elif name in _NIMBLE_EXPORTS:
        module = import_module(".nimble", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(module, name)
    globals()[name] = value
    return value
