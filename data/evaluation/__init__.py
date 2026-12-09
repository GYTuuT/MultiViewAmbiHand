"""Shared geometry, metrics, and dataset interfaces for hand evaluation."""

from .datasets import (
    ArcticEvaluator,
    DexYCBEvaluator,
    HO3Dv3Evaluator,
    HO3Dv3MvEvaluator,
    OakInkEvaluator,
)
from .evaluator import ManoEvaluator
from .formatting import print_metrics
from .geometry import AlignedData, decode_mano, make_alignment
from .ground_truth import GroundTruthData

__all__ = [
    "AlignedData",
    "ArcticEvaluator",
    "DexYCBEvaluator",
    "GroundTruthData",
    "HO3Dv3Evaluator",
    "HO3Dv3MvEvaluator",
    "ManoEvaluator",
    "OakInkEvaluator",
    "decode_mano",
    "make_alignment",
    "print_metrics",
]
