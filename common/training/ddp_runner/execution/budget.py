"""Update budget derived from loader capacity and accumulation window size."""

from dataclasses import dataclass

__all__ = ["TrainingBudget", "resolve_training_budget"]


@dataclass(frozen=True, slots=True)
class TrainingBudget:
    """Updates per epoch and the loader capacity that supports them.

    Attributes
    ----------
    minimum_batches_per_rank : int
        Smallest training loader length across ranks.
    accumulation_steps : int
        Micro-batches that form one update window.
    updates_per_epoch : int
        Successful updates required to complete one training epoch.
    """

    minimum_batches_per_rank: int
    accumulation_steps: int
    updates_per_epoch: int

    @property
    def max_updates_per_epoch(self) -> int:
        """Return the number of complete windows the loader can supply."""
        return self.minimum_batches_per_rank // self.accumulation_steps

    @property
    def required_batches_per_rank(self) -> int:
        """Return the batches needed by the configured update target."""
        return self.updates_per_epoch * self.accumulation_steps

    @property
    def capacity_batches_per_rank(self) -> int:
        """Return the batches available across complete loader windows."""
        return self.max_updates_per_epoch * self.accumulation_steps


def resolve_training_budget(
    minimum_batches_per_rank: int,
    accumulation_steps: int,
    requested_updates_per_epoch: int | None,
) -> TrainingBudget:
    """Resolve the update target and reject targets beyond loader capacity."""
    max_updates = minimum_batches_per_rank // accumulation_steps
    updates_per_epoch = (
        max_updates
        if requested_updates_per_epoch is None
        else requested_updates_per_epoch
    )
    if updates_per_epoch == 0 or updates_per_epoch > max_updates:
        target = (
            "At least one update per epoch"
            if requested_updates_per_epoch is None
            else f"updates_per_epoch={requested_updates_per_epoch}"
        )
        required_batches = max(1, updates_per_epoch) * accumulation_steps
        suggestion = (
            f"Set updates_per_epoch to {max_updates} or less, "
            "or increase the number of training batches."
            if max_updates > 0
            else "Reduce gradient_accumulation_steps or increase the number "
            "of training batches to allow at least one update per epoch."
        )
        raise ValueError(
            f"{target} requires "
            f"{required_batches} batches per rank with gradient_accumulation_steps="
            f"{accumulation_steps}, but the shortest training DataLoader "
            f"provides {minimum_batches_per_rank} batches per rank. {suggestion}"
        )
    return TrainingBudget(
        minimum_batches_per_rank=minimum_batches_per_rank,
        accumulation_steps=accumulation_steps,
        updates_per_epoch=updates_per_epoch,
    )
