"""Combine the independently trained pose and motion state dictionaries."""

from collections.abc import Mapping

from torch import Tensor

__all__ = ["merge_pose_dynamics_state_dicts"]


def merge_pose_dynamics_state_dicts(
    stage1: Mapping[str, Tensor],
    pose_sampler: Mapping[str, Tensor],
    motion: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    """Select each PoseDynamics subtree from its trained export.

    Supply matching full model exports with both branches initialized
    from the supplied Stage 1 export. Returned tensors reference the
    source tensors. Load the result with `model.load_state_dict(...,
    strict=True)` to verify completeness and tensor shapes.
    """
    return {
        name: tensor
        for prefix, state in (
            ("frame_pose.", stage1),
            ("mano.", stage1),
            ("sampler.", pose_sampler),
            ("motion.", motion),
        )
        for name, tensor in state.items()
        if name.startswith(prefix)
    }
