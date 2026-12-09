"""Predict frame MANO rotations, shape, a weak camera, and joint heatmaps."""

import torch
from torch import Tensor, nn

from common.utils.geometry import RotationCvt

from ..HeatmapTrans._decode import EdgeDecodeMode
from ..HeatmapTrans.joint_heatmaps import JointHeatmapHead, decode_heatmap_moments
from ..feature_extractor import DinoV3FeatureExtractor
from .pose_queries import (
    CAMERA_QUERY_INDEX,
    LOCAL_FINGER_QUERY_SLICE,
    ROOT_QUERY_INDEX,
    SHAPE_QUERY_INDEX,
    ROOT_RELATIVE_FINGER_QUERY_SLICE,
    PoseQueryDecoder,
)

# Pixel scale outside this range cannot describe a hand in these camera
# setups and would overflow downstream squared pixel distances.
MIN_WEAK_SCALE_PX_PER_M = 1.0
MAX_WEAK_SCALE_PX_PER_M = 100_000.0


def rotation_matrices(features: Tensor) -> Tensor:
    """Convert (..., 6) rotation vectors to FP32 matrices of shape (..., 3, 3).

    Use the PyTorch3D-style row convention. The shared orthogonalization also
    defines a rotation for degenerate inputs such as a zero Flow state.
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        basis = RotationCvt.orthogonalize_r6d_tensor(features.float())
        return RotationCvt.r6d_2_rmt(basis)


def regression_head(width: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    """Build a parameter readout over the last dimension of role features."""
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, output_dim),
    )


def _resolve_weak_camera(
    raw_camera: Tensor, crop_size_hw: tuple[int, int], reference_length_m: float
) -> Tensor:
    """Decode (B, 3) residuals into FP32 scale (px/m) and crop offsets (px)."""
    raw_camera_fp32 = raw_camera.float()
    crop_height, crop_width = crop_size_hw
    crop_extent_px = max(crop_height, crop_width)
    scale_px_per_m = (
        raw_camera_fp32[:, :1].exp() * crop_extent_px / reference_length_m
    ).clamp(min=MIN_WEAK_SCALE_PX_PER_M, max=MAX_WEAK_SCALE_PX_PER_M)
    crop_center_px = raw_camera_fp32.new_tensor((crop_width / 2, crop_height / 2))
    translation_px = raw_camera_fp32[:, 1:] * crop_extent_px + crop_center_px
    return torch.cat((scale_px_per_m, translation_px), dim=-1)


def _compose_camera_pose(
    root_rotation_camera: Tensor, finger_rotation_root_relative: Tensor
) -> Tensor:
    """Express the independently predicted root-relative rotations in camera axes."""
    root_rotation_camera = root_rotation_camera[:, None]
    with torch.autocast(device_type=root_rotation_camera.device.type, enabled=False):
        finger_rotation_camera = root_rotation_camera @ finger_rotation_root_relative
        return torch.cat((root_rotation_camera, finger_rotation_camera), dim=1)


def project_weak_perspective(joints_m: Tensor, weak_camera: Tensor) -> Tensor:
    """Project root-aligned camera-axis joints (B, J, 3) into crop pixels.

    The camera tensor (B, 3) stores scale in px/m followed by x and y offsets
    in px. The result (B, J, 2) follows the input joint order.
    """
    return joints_m[..., :2] * weak_camera[:, None, :1] + weak_camera[:, None, 1:]


class _ShapeBasisConditionedHead(nn.Module):
    """Regress MANO betas in the requested shape basis."""

    def __init__(self, width: int, hidden_dim: int):
        super().__init__()
        self.basis_embedding = nn.Embedding(2, width)
        self.regressor = regression_head(width, hidden_dim, 10)

    def forward(self, query: Tensor, use_native_left_shapedirs: Tensor) -> Tensor:
        """Read (B, 10) betas from the shape role (B, Dq) and basis flag (B,)."""
        return self.regressor(
            query + self.basis_embedding(use_native_left_shapedirs.long())
        )


class FramePose(nn.Module):
    """Predict pose and heatmap evidence from a single image encoding.

    Separate shared finger heads regress parent-relative rotations for MANO
    and root-relative orientations for the global pose. The latter roles
    also carry visual evidence into the causal motion branch.
    """

    def __init__(
        self,
        extractor: DinoV3FeatureExtractor,
        queries: PoseQueryDecoder,
        heatmaps: JointHeatmapHead,
        width: int,
        hidden_dim: int,
        reference_length_m: float,
        *,
        heatmap_edge_mode: EdgeDecodeMode = "analytic",
    ):
        super().__init__()
        self.extractor = extractor
        self.query_decoder = queries
        self.heatmap_head = heatmaps
        self.root_head = regression_head(width, hidden_dim, 6)
        self.local_finger_head = regression_head(width, hidden_dim, 18)
        self.root_relative_finger_head = regression_head(width, hidden_dim, 18)
        self.shape_head = _ShapeBasisConditionedHead(width, hidden_dim)
        self.camera_head = regression_head(width, hidden_dim, 3)
        self.reference_length_m = reference_length_m
        self.heatmap_edge_mode: EdgeDecodeMode = heatmap_edge_mode

    def forward(
        self, crop_rgb: Tensor, use_native_left_shapedirs: Tensor
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Regress frame parameters and retain spatial features for pose sampling.

        Parameters
        ----------
        crop_rgb : Tensor
            Canonical-right RGB crops of shape (B, 3, H, W), in [0, 1].
        use_native_left_shapedirs : Tensor
            Boolean shape-basis selection of shape (B,). The flag conditions
            the shape head after all role queries have interacted.

        Returns
        -------
        frame : dict[str, Tensor]
            Role conditions, MANO and camera-frame rotations, betas, weak
            camera, heatmap responses and natural-order crop pixel means.
        deepest_patch_map : Tensor
            Deepest selected DINOv3 map of shape (B, Dv, Hp, Wp).
        """
        crop_height, crop_width = crop_rgb.shape[-2:]
        features = self.extractor(crop_rgb)
        pose_queries = self.query_decoder(features.tokens[-1], features.grid)
        root_rotation_camera = rotation_matrices(
            self.root_head(pose_queries[:, ROOT_QUERY_INDEX])
        )
        # Each finger role emits three consecutive 6D joint rotations.
        finger_parent_rotation_6d = self.local_finger_head(
            pose_queries[:, LOCAL_FINGER_QUERY_SLICE]
        )
        finger_rotation_parent_relative = rotation_matrices(
            finger_parent_rotation_6d.reshape(-1, 15, 6)
        )
        finger_root_rotation_6d = self.root_relative_finger_head(
            pose_queries[:, ROOT_RELATIVE_FINGER_QUERY_SLICE]
        )
        finger_rotation_root_relative = rotation_matrices(
            finger_root_rotation_6d.reshape(-1, 15, 6)
        )
        weak_camera = _resolve_weak_camera(
            self.camera_head(pose_queries[:, CAMERA_QUERY_INDEX]),
            (crop_height, crop_width),
            self.reference_length_m,
        )
        joint_heatmaps = self.heatmap_head(features.maps)
        global_pose = _compose_camera_pose(
            root_rotation_camera, finger_rotation_root_relative
        )
        # MANO and pose residuals use parent-relative finger rotations.
        mano_pose = torch.cat(
            (root_rotation_camera[:, None], finger_rotation_parent_relative), dim=1
        )
        return {
            "pose_queries": pose_queries,
            "root_rotation": root_rotation_camera,
            "finger_local_rotation": finger_rotation_parent_relative,
            "finger_root_relative_rotation": finger_rotation_root_relative,
            "global_pose": global_pose,
            "mano_pose": mano_pose,
            "mano_betas": self.shape_head(
                pose_queries[:, SHAPE_QUERY_INDEX], use_native_left_shapedirs
            ),
            "weak_camera": weak_camera,
            "joint_heatmaps": joint_heatmaps,
            "heatmap_uv_px": decode_heatmap_moments(
                joint_heatmaps,
                (crop_height, crop_width),
                edge_mode=self.heatmap_edge_mode,
            )["pred_hm_j2d"],
        }, features.maps[-1]
