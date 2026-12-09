"""Build layer-wise AdamW parameter groups for vision transformer backbones."""

from collections import defaultdict
from collections.abc import Collection
from typing import Any

from torch import nn
from torch.optim import AdamW

type NamedParameter = tuple[str, nn.Parameter]


def _is_no_decay_parameter(
    name: str, parameter: nn.Parameter, no_decay_name_parts: Collection[str]
) -> bool:
    if parameter.ndim <= 1 or name.endswith(".bias"):
        return True
    for name_part in name.lower().split("."):
        if name_part in no_decay_name_parts:
            return True
        if name_part.startswith("norm") or name_part.endswith("_norm"):
            return True
        if name_part == "embedding" or name_part.endswith("_embedding"):
            return True
    return False


def _backbone_layer_id(name: str, num_blocks: int, backbone_prefix: str) -> int:
    backbone_name = name.removeprefix(backbone_prefix)
    name_parts = backbone_name.split(".", maxsplit=2)
    if (
        len(name_parts) >= 3
        and name_parts[0] == "blocks"
        and name_parts[1].isdigit()
    ):
        block_id = int(name_parts[1])
        if block_id >= num_blocks:
            raise ValueError(
                f"backbone block id {block_id} exceeds block count {num_blocks}"
            )
        return block_id + 1
    if backbone_name.startswith(
        ("patch_embed.", "pos_embed", "rope_embed.")
    ) or backbone_name in {"cls_token", "storage_tokens", "mask_token"}:
        return 0
    return num_blocks + 1


def _append_parameter_groups(
    groups: list[dict[str, Any]],
    named_parameters: list[NamedParameter],
    learning_rate: float,
    weight_decay: float,
    no_decay_name_parts: Collection[str],
) -> None:
    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []
    for name, parameter in named_parameters:
        target = (
            no_decay_parameters
            if _is_no_decay_parameter(name, parameter, no_decay_name_parts)
            else decay_parameters
        )
        target.append(parameter)
    if decay_parameters:
        groups.append(
            {
                "params": decay_parameters,
                "lr": learning_rate,
                "weight_decay": weight_decay,
            }
        )
    if no_decay_parameters:
        groups.append(
            {"params": no_decay_parameters, "lr": learning_rate, "weight_decay": 0.0}
        )


def create_layerwise_adamw(
    model: nn.Module,
    *,
    backbone_prefix: str,
    num_blocks: int,
    no_decay_name_parts: Collection[str],
    base_learning_rate: float,
    weight_decay: float,
    layerwise_decay_factor: float = 0.85,
) -> AdamW:
    """Group trainable parameters by backbone depth and weight-decay eligibility.

    ``backbone_prefix`` locates a ViT with ``blocks`` and its stem in model
    parameter names. Heads use the base rate; preceding backbone layers use
    successively smaller rates. Biases, vectors, norms, embeddings and the
    explicitly named queries/tokens receive no weight decay. Frozen parameters
    are omitted, and group ordering is stable for optimizer checkpoint restore.
    """
    if not 0.0 < layerwise_decay_factor <= 1.0:
        raise ValueError("layerwise_decay_factor must be in (0, 1]")

    backbone_parameters: list[NamedParameter] = []
    other_parameters: list[NamedParameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(backbone_prefix):
            backbone_parameters.append((name, parameter))
        else:
            other_parameters.append((name, parameter))

    parameter_groups: list[dict[str, Any]] = []
    if backbone_parameters:
        by_layer: dict[int, list[NamedParameter]] = defaultdict(list)
        for name, parameter in backbone_parameters:
            by_layer[_backbone_layer_id(name, num_blocks, backbone_prefix)].append(
                (name, parameter)
            )
        num_decay_layers = num_blocks + 2
        for layer_id in sorted(by_layer):
            exponent = num_decay_layers - layer_id - 1
            layer_learning_rate = base_learning_rate * (
                layerwise_decay_factor**exponent
            )
            _append_parameter_groups(
                parameter_groups,
                by_layer[layer_id],
                layer_learning_rate,
                weight_decay,
                no_decay_name_parts,
            )
    _append_parameter_groups(
        parameter_groups,
        other_parameters,
        base_learning_rate,
        weight_decay,
        no_decay_name_parts,
    )
    if not parameter_groups:
        raise ValueError("model has no trainable parameters")
    return AdamW(
        parameter_groups, lr=base_learning_rate, betas=(0.9, 0.999), eps=1e-8
    )


__all__ = ["create_layerwise_adamw"]
