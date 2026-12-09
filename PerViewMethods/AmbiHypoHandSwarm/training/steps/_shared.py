"""Access model-owned geometry and config behind the training forward wrapper."""

from typing import TypeVar, cast

from torch import nn
from torch.nn.parallel import DistributedDataParallel

_Model = TypeVar("_Model", bound=nn.Module)


def unwrap_model(model: nn.Module, _model_type: type[_Model]) -> _Model:
    """Return the declared model type for non-forward attributes under DDP."""
    return cast(
        _Model, model.module if isinstance(model, DistributedDataParallel) else model
    )
