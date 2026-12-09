"""
Flow Matching Generative Model Package
======================================

This package implements Flow Matching, a simulation-free generative modeling
approach that learns continuous normalizing flows.

Modules:
    mlp_predictor     : MLP velocity predictor, base class, constants, and MLP config
    dit_predictor     : DiT Transformer velocity predictor and DiT config
    paths             : Mathematical definitions of probability paths
    flow_matching     : Main model class, training, sampling, and density estimation
"""

from .dit_predictor import (
    ConditionalDiTVelocityPredictor,
    DiTVelocityPredictorConfig,
)
from .flow_matching import FlowMatching, create_flow_matching_model
from .mlp_predictor import (
    MLPVelocityPredictorConfig,
    ResidualMLPVelocityPredictor,
    VelocityFieldPredictor,
)
from .paths import (
    OptimalTransportPath,
    ProbabilityPath,
    StochasticInterpolantPath,
    VariancePreservingPath,
)

__all__ = [
    "ConditionalDiTVelocityPredictor",
    "DiTVelocityPredictorConfig",
    "FlowMatching",
    "MLPVelocityPredictorConfig",
    "OptimalTransportPath",
    "ProbabilityPath",
    "ResidualMLPVelocityPredictor",
    "StochasticInterpolantPath",
    "VariancePreservingPath",
    "VelocityFieldPredictor",
    "create_flow_matching_model",
]
