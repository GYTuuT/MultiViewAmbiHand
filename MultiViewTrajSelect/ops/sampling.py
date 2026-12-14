"""Draw, interpolate and resample MANO pose hypotheses."""

from dataclasses import dataclass

import torch
from torch import Tensor

from common.kinematics import RotMatrixManolayer

from .geometry import interpolate_quaternion_pairs
from .mano import decode_mano_joints

__all__ = [
    "ManoPoseCandidates",
    "ManoResamplingResult",
    "build_mano_pose_candidates",
    "resample_mano_pose_candidates",
]


@dataclass(frozen=True, eq=False)
class ManoPoseCandidates:
    """Complete MANO pose hypotheses and their decoded reference geometry.

    ``pose_reference`` (...,C,16,4) uses unit wxyz quaternions: one reference
    root rotation and fifteen MANO parent-local rotations. Root translations
    (...,C,3) and natural-order joints (...,C,21,3) are in reference-frame metres.
    Shared shape and observations belong to the decoder/caller context.
    """

    pose_reference: Tensor
    translation_reference: Tensor
    joints_reference: Tensor


@dataclass(frozen=True, eq=False)
class ManoResamplingResult:
    """Weighted candidates and copy indices for reusing decoded evidence.

    ``copied_indices`` (...,O) indexes the input pool. The candidates contain
    O copies followed by I newly decoded interpolations, on the input device.
    """

    candidates: ManoPoseCandidates
    copied_indices: Tensor


def resample_mano_pose_candidates(
    candidates: ManoPoseCandidates,
    resample_weights: Tensor,
    *,
    mano: RotMatrixManolayer,
    mano_shape: Tensor,
    num_candidates_from_origin: int,
    num_candidates_from_interpolation: int,
    seed: int,
) -> ManoResamplingResult:
    """Construct weighted copies and interpolated MANO poses from supplied weights.

    Both parts draw with replacement from the complete scored pool. Independent
    parent draws can coincide. One uniform mixing coefficient per interpolation
    drives all sixteen rotations and the metre-valued root translation.

    Parameters
    ----------
    candidates : ManoPoseCandidates
        Complete reference-frame poses, roots and joints on one device.
    resample_weights : Tensor
        Nonnegative sampling weights (...,C), aligned with the input pool.
        Weights are normalized directly; an all-zero row uses a uniform distribution.
    mano : RotMatrixManolayer
        Decoder matching the candidates' handedness, dtype and device.
    mano_shape : Tensor
        Shared shape (...,10) used to decode new interpolations. Copied joints
        are reused from the input candidates.
    num_candidates_from_origin, num_candidates_from_interpolation : int
        Independent nonnegative copy and interpolation counts, with positive sum.
    seed : int
        Independent CPU RNG seed. Each leading frame uses the same uniforms
        against its own distribution, preserving individual/batched draws.

    Returns
    -------
    ManoResamplingResult
        O copies followed by I interpolations with newly decoded joints, and
        copy indices for reusing scores from the input pool.

    Raises
    ------
    ValueError
        If either count is negative or both counts are zero.

    Notes
    -----
    Distribution normalization and CDF arithmetic use the candidate dtype on CPU.
    The fixed float64 random stream is cast before inverse-CDF selection.
    """
    original = num_candidates_from_origin
    interpolated = num_candidates_from_interpolation
    if original < 0 or interpolated < 0 or original + interpolated == 0:
        raise ValueError("Resampling counts must be nonnegative with positive sum")
    count = resample_weights.shape[-1]
    leading = resample_weights.shape[:-1]
    support = resample_weights.to(
        device="cpu", dtype=candidates.pose_reference.dtype
    )
    support = torch.where(support.sum(-1, keepdim=True) == 0, 1.0, support)
    cumulative = support.cumsum(-1)
    cumulative = cumulative / cumulative[..., -1:]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand(
        original + 2 * interpolated, generator=generator, dtype=torch.float64
    )
    # Casting U[0,1) to float32 may round the largest variates to one.
    uniforms = uniforms.to(cumulative).clamp_max(
        torch.nextafter(cumulative.new_tensor(1), cumulative.new_tensor(0))
    )
    draws = torch.searchsorted(
        cumulative, uniforms.expand(*leading, len(uniforms)).contiguous(), right=True
    ).to(device=candidates.pose_reference.device)
    original_indices = draws[..., :original]
    parents = draws[..., original:].reshape(*leading, interpolated, 2)
    weights = torch.rand(interpolated, generator=generator, dtype=torch.float32).to(
        device=candidates.pose_reference.device,
        dtype=candidates.pose_reference.dtype,
    )
    flat_pose = candidates.pose_reference.reshape(-1, count, 16, 4)
    flat_roots = candidates.translation_reference.reshape(-1, count, 3)
    flat_parents = parents.reshape(flat_pose.shape[0], interpolated, 2)
    frame = torch.arange(flat_pose.shape[0], device=flat_pose.device)[:, None]
    first, second = flat_parents.unbind(-1)
    child_pose = interpolate_quaternion_pairs(
        flat_pose[frame, first], flat_pose[frame, second], weights
    ).reshape(*leading, interpolated, 16, 4)
    child_roots = (
        (1 - weights[:, None]) * flat_roots[frame, first]
        + weights[:, None] * flat_roots[frame, second]
    ).reshape(*leading, interpolated, 3)
    child_joints = candidates.joints_reference[..., :0, :, :]
    if interpolated:
        child_joints = decode_mano_joints(mano, child_pose, child_roots, mano_shape)
    copied_pose = candidates.pose_reference.gather(
        -3, original_indices[..., None, None].expand(*original_indices.shape, 16, 4)
    )
    copied_roots = candidates.translation_reference.gather(
        -2, original_indices[..., None].expand(*original_indices.shape, 3)
    )
    copied_joints = candidates.joints_reference.gather(
        -3, original_indices[..., None, None].expand(*original_indices.shape, 21, 3)
    )
    return ManoResamplingResult(
        ManoPoseCandidates(
            torch.cat((copied_pose, child_pose), dim=-3),
            torch.cat((copied_roots, child_roots), dim=-2),
            torch.cat((copied_joints, child_joints), dim=-3),
        ),
        original_indices,
    )


def build_mano_pose_candidates(
    pose_reference: Tensor,
    roots_reference: Tensor,
    *,
    mano: RotMatrixManolayer,
    mano_shape: Tensor,
    num_candidates_from_origin: int | None,
    num_candidates_from_interpolation: int,
    seed: int,
) -> ManoPoseCandidates:
    """Build view-balanced MANO pose candidates and decode their reference joints.

    Original sampling is balanced across views. Each interpolation uses two
    distinct views and one mixing coefficient for all rotations and root translation.
    Independent CPU seed streams preserve source draws across devices and batches.

    Parameters
    ----------
    pose_reference, roots_reference : Tensor
        Unit wxyz poses (...,V,H,16,4) and metre-valued roots (...,V,3) already
        expressed in one reference frame. Leading frames share view layout.
    mano : RotMatrixManolayer
        Decoder matching handedness, floating dtype and device.
    mano_shape : Tensor
        Shared shape (...,10), used for every candidate's MANO joints.
    num_candidates_from_origin : int or None
        Nonnegative view-balanced original budget; None retains all hypotheses.
    num_candidates_from_interpolation : int
        Nonnegative blind cross-view interpolation count, requiring two views
        when positive. At least one candidate is expected in total.
    seed : int
        CPU random seed for the independent original/interpolation streams.

    Returns
    -------
    ManoPoseCandidates
        Complete poses, roots and decoded natural-order joints on the input
        device. Float inputs are expected to share the decoder's dtype/device.
    """
    num_views, num_hypotheses = pose_reference.shape[-4:-2]
    flat_pose = pose_reference.flatten(-4, -3)
    flat_translation = (
        roots_reference.unsqueeze(-2)
        .expand(*pose_reference.shape[:-2], 3)
        .flatten(-3, -2)
    )
    original_indices = _sample_original_indices(
        num_views,
        num_hypotheses,
        num_candidates_from_origin,
        seed,
        pose_reference.device,
    )
    pose_parts = [flat_pose.index_select(-3, original_indices)]
    translation_parts = [flat_translation.index_select(-2, original_indices)]
    if num_candidates_from_interpolation:
        first, second, weights = _sample_cross_view_pairs(
            num_views,
            num_hypotheses,
            num_candidates_from_interpolation,
            seed,
            pose_reference.device,
            pose_reference.dtype,
        )
        pose_parts.append(
            interpolate_quaternion_pairs(
                flat_pose[..., first, :, :], flat_pose[..., second, :, :], weights
            )
        )
        translation_parts.append(
            (1 - weights[:, None]) * flat_translation[..., first, :]
            + weights[:, None] * flat_translation[..., second, :]
        )
    poses = torch.cat(pose_parts, dim=-3)
    translations = torch.cat(translation_parts, dim=-2)
    return ManoPoseCandidates(
        poses,
        translations,
        decode_mano_joints(mano, poses, translations, mano_shape),
    )


def _sample_original_indices(
    num_views: int,
    num_hypotheses: int,
    num_candidates: int | None,
    seed: int,
    device: torch.device,
) -> Tensor:
    total = num_views * num_hypotheses
    if num_candidates is None or num_candidates >= total:
        return torch.arange(total, device=device)
    count = num_candidates
    if count == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    counts = torch.full((num_views,), count // num_views, dtype=torch.long)
    remainder = count % num_views
    if remainder:
        selected_views = torch.randperm(num_views, generator=generator)[:remainder]
        counts[selected_views] += 1
    parts = []
    for view_index, view_count in enumerate(counts.tolist()):
        if view_count:
            hypotheses = torch.randperm(num_hypotheses, generator=generator)[
                :view_count
            ]
            parts.append(view_index * num_hypotheses + hypotheses)
    return torch.cat(parts).to(device=device)


def _sample_cross_view_pairs(
    num_views: int,
    num_hypotheses: int,
    count: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    first_view = torch.randint(num_views, (count,), generator=generator)
    second_offset = torch.randint(num_views - 1, (count,), generator=generator)
    second_view = second_offset + (second_offset >= first_view).to(torch.long)
    first_hypothesis = torch.randint(num_hypotheses, (count,), generator=generator)
    second_hypothesis = torch.randint(num_hypotheses, (count,), generator=generator)
    weights = torch.rand(count, generator=generator, dtype=torch.float32)
    return (
        (first_view * num_hypotheses + first_hypothesis).to(device=device),
        (second_view * num_hypotheses + second_hypothesis).to(device=device),
        weights.to(device=device, dtype=dtype),
    )
