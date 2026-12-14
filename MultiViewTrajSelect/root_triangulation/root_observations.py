"""Triangulate genuine root observations and express roots in source cameras."""

import torch
from torch import Tensor

from common.utils.geometry.camera_models import PinholeCamera, ProjectionModel
from common.utils.geometry.triangulation import triangulate_points_ransac_dlt

from ..ops.geometry import transform_points_to_cameras
from .double_sphere_rays import triangulate_points_rays

__all__ = [
    "triangulate_root_observations",
    "project_root_observations",
    "root_observation_confidence",
    "root_reprojection_error",
]


def triangulate_root_observations(
    *,
    joint2d: Tensor,
    confidence: Tensor,
    image_to_heatmap: Tensor,
    camera_parameters: Tensor,
    camera_to_reference: Tensor,
    input_valid: Tensor,
    projection_model: ProjectionModel = PinholeCamera,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return row-local reference roots, genuine validity, and observation quality.

    Triangulation and quality describe genuine observations independently of
    any caller's missing-row policy. Numerical geometry uses float64 metres.

    Parameters
    ----------
    joint2d, confidence : Tensor
        Heatmap joints (T,V,21,2) in natural MANO order and confidence (T,V,21).
    image_to_heatmap, camera_parameters : Tensor
        Image-to-observation affines (T,V,2,3) and model parameters:
        pinhole K (T,V,3,3) or DS (T,V,6).
    camera_to_reference : Tensor
        Static (V,4,4) or dynamic (T,V,4,4) column-vector camera transforms.
    input_valid : Tensor
        Authorized input views (T,V), on the observation device.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Reference points (T,3), boolean validity (T,), and quality (T,).
        Points retain the triangulator's payload; only valid rows may be
        consumed. Quality uses the joint dtype, with zero for failures and
        an 8 px scale for median root reprojection error over final RANSAC
        inliers. Outputs stay on the input device.
    """
    points_image = _heatmap_to_image(joint2d, image_to_heatmap)
    num_frames, num_views = joint2d.shape[:2]
    reference_to_camera = torch.linalg.inv(
        camera_to_reference.to(dtype=torch.float64)
    )
    reference_points: list[Tensor] = []
    valid_frames: list[Tensor] = []
    errors = joint2d.new_full((num_frames,), torch.nan, dtype=torch.float64)
    for frame_index in range(num_frames):
        frame_reference_to_camera = (
            reference_to_camera[frame_index]
            if reference_to_camera.ndim == 4
            else reference_to_camera
        )
        valid_views = torch.nonzero(
            input_valid[frame_index].to(dtype=torch.bool), as_tuple=False
        ).squeeze(-1)
        if valid_views.numel() < 2:
            reference_points.append(joint2d.new_zeros(3, dtype=torch.float64))
            valid_frames.append(
                torch.zeros((), dtype=torch.bool, device=joint2d.device)
            )
            continue
        if projection_model is PinholeCamera:
            frame_points, valid_mask, inliers = triangulate_points_ransac_dlt(
                points_2d=points_image[frame_index]
                .index_select(0, valid_views)[:, 0:1]
                .to(dtype=torch.float64),
                world_to_camera=frame_reference_to_camera.index_select(
                    0, valid_views
                ),
                intrinsics=camera_parameters[frame_index]
                .index_select(0, valid_views)
                .to(dtype=torch.float64),
                confidence=confidence[frame_index]
                .index_select(0, valid_views)[:, 0:1]
                .to(dtype=torch.float64),
                reprojection_error_threshold=20.0,
                max_iterations=128,
                min_inlier_views=2,
            )
        else:
            frame_points, valid_mask, inliers = triangulate_points_rays(
                points_image[frame_index]
                .index_select(0, valid_views)[:, 0:1]
                .double(),
                frame_reference_to_camera.index_select(0, valid_views),
                camera_parameters[frame_index].index_select(0, valid_views).double(),
                confidence[frame_index]
                .index_select(0, valid_views)[:, 0:1]
                .double(),
                projection_model=projection_model,
            )
        reference_points.append(frame_points[0])
        valid_frames.append(valid_mask[0])
        if bool(valid_mask[0]):
            quality_views = valid_views[inliers[:, 0]]
            transforms = (
                camera_to_reference[frame_index]
                if camera_to_reference.ndim == 4
                else camera_to_reference
            )
            errors[frame_index] = root_reprojection_error(
                frame_points[0],
                joint2d[frame_index, quality_views, 0].double(),
                camera_parameters[frame_index, quality_views].double(),
                image_to_heatmap[frame_index, quality_views].double(),
                transforms[quality_views].double(),
                projection_model=projection_model,
            )

    stacked_reference_points = torch.stack(reference_points)
    frame_valid = torch.stack(valid_frames)
    quality = root_observation_confidence(errors).to(joint2d.dtype)
    return stacked_reference_points, frame_valid, quality


def project_root_observations(
    reference_points: Tensor, camera_to_reference: Tensor, *, dtype: torch.dtype
) -> Tensor:
    """Project reference metres (T,3) to static/dynamic source cameras (T,V,3).

    Row filling and failure masking are caller policies, independent of this
    coordinate conversion. The inverse and homogeneous product use float64.

    Parameters
    ----------
    reference_points : Tensor
        Float64 reference-frame roots (T,3), in metres.
    camera_to_reference : Tensor
        Static (V,4,4) or dynamic (T,V,4,4) transforms on the roots' device.
    dtype : torch.dtype
        Caller observation dtype for the final camera-space roots.

    Returns
    -------
    Tensor
        Source-camera roots (T,V,3) in metres, on the input device.
    """
    reference_to_camera = torch.linalg.inv(
        camera_to_reference.to(dtype=torch.float64)
    )
    num_frames = len(reference_points)
    homogeneous = torch.cat(
        [reference_points, reference_points.new_ones(int(num_frames), 1)], dim=-1
    )
    if reference_to_camera.ndim == 4:
        camera_points = torch.einsum(
            "tvij,tj->tvi", reference_to_camera, homogeneous
        )
    else:
        camera_points = torch.einsum("vij,tj->tvi", reference_to_camera, homogeneous)
    return camera_points[..., :3].to(dtype=dtype)


def _heatmap_to_image(points: Tensor, image_to_heatmap: Tensor) -> Tensor:
    affine = points.new_zeros(*image_to_heatmap.shape[:-2], 3, 3)
    affine[..., :2, :] = image_to_heatmap.to(dtype=points.dtype)
    affine[..., 2, 2] = 1.0
    heatmap_to_image = torch.linalg.inv(affine)
    homogeneous = torch.cat([points, points.new_ones(*points.shape[:-1], 1)], dim=-1)
    return torch.einsum("tvij,tvkj->tvki", heatmap_to_image[..., :2, :], homogeneous)


def root_reprojection_error(
    root_reference: Tensor,
    joint2d: Tensor,
    camera_parameters: Tensor,
    image_to_heatmap: Tensor,
    camera_to_reference: Tensor,
    *,
    projection_model: ProjectionModel = PinholeCamera,
) -> Tensor:
    """Measure a triangulated root against the supplied views.

    Parameters
    ----------
    root_reference : Tensor
        One (3,) root in metres in a fixed reference frame.
    joint2d : Tensor
        Heatmap-space root observations, shape (V,2).
    camera_parameters, image_to_heatmap, camera_to_reference : Tensor
        Pinhole (V,3,3) or DS (V,6) calibration, (V,2,3) affines and
        (V,4,4) camera-to-reference transforms. Inputs share dtype and device.
        The root-quality caller supplies only final RANSAC inliers.

    Returns
    -------
    Tensor
        Scalar median reprojection distance in source-image pixels. The median
        interpolates even view counts, matching the experiment's numpy median.
    """
    camera_points = transform_points_to_cameras(root_reference, camera_to_reference)
    if projection_model is PinholeCamera:
        homogeneous = (camera_parameters @ camera_points.unsqueeze(-1)).squeeze(-1)
        projected = homogeneous[:, :2] / homogeneous[:, 2:3]
    else:
        pixels, valid = projection_model.project(
            camera_points[:, None], camera_parameters
        )
        projected = pixels[:, 0].masked_fill(~valid[:, 0, None], torch.inf)
    observed = torch.linalg.solve(
        image_to_heatmap[:, :2, :2],
        (joint2d - image_to_heatmap[:, :2, 2]).unsqueeze(-1),
    ).squeeze(-1)
    return torch.quantile(
        torch.linalg.vector_norm(projected - observed, dim=-1), 0.5
    )


def root_observation_confidence(
    reprojection_px: Tensor, scale_px: float = 8.0
) -> Tensor:
    """Map pixel residuals to continuous measurement quality, not probability.

    Parameters
    ----------
    reprojection_px : Tensor
        Nonnegative source-image residuals. Nonfinite entries mean no observation.
    scale_px : float
        Positive residual scale; quality is one half at this distance.

    Returns
    -------
    Tensor
        Same layout/dtype/device, in [0,1]. Failed observations have zero quality.
    """
    return torch.where(
        torch.isfinite(reprojection_px),
        1 / (1 + (reprojection_px / scale_px).square()),
        0,
    )
