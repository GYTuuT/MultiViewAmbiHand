"""SMPL body model and adapters for three rotation representations."""

from .layers import RotMatrixSmplLayer, RotQuaternionSmplLayer, RotVectorSmplLayer
from .model import SmplBasic

__all__ = [
    "SmplBasic",
    "RotMatrixSmplLayer",
    "RotVectorSmplLayer",
    "RotQuaternionSmplLayer",
]
