"""Expose metric root translation from one crop and its camera intrinsics."""

from torch import Tensor, nn

from ..feature_extractor import DinoV3FeatureExtractor
from ._decode import EdgeDecodeMode
from .depth import (
    DepthCoeffHead,
    DepthQueryDecoder,
    coefficient_to_depth,
    focal_lengths_px,
)
from .joint_heatmaps import (
    HeatmapDecodeBackend,
    JointHeatmapHead,
    decode_heatmap_moments,
)
from .translation import sample_wrist_uv, unproject_wrist


_ROOT_JOINT_INDEX = 0


class HeatmapTrans(nn.Module):
    """Estimate a metric root translation from joint heatmaps and one depth.

    Both heads read the same patch levels. Root pixel uncertainty propagates
    through the crop intrinsics at the single depth predicted for the frame.

    Parameters
    ----------
    extractor : DinoV3FeatureExtractor
        Shared visual input to the heatmap and depth branches of this network.
    heatmap_head : JointHeatmapHead
        Joint response predictor supplying the root's pixel distribution.
    depth_decoder : DepthQueryDecoder
        Pools the patch features into a single root depth context.
    depth_head : DepthCoeffHead
        Regresses a dimensionless log-depth coefficient from that context.
    reference_area_m2 : float
        Reference hand area in square metres for recovering metric depth.
    log_scale : float
        Multiplier on the natural logarithm of depth relative to reference.
    heatmap_edge_mode : EdgeDecodeMode, default="analytic"
        Edge recovery strategy for the joint heatmap statistics.
    heatmap_decode_backend : HeatmapDecodeBackend, default="auto"
        Execution backend for the heatmap statistics. The attribute can be
        changed between calls on the same model.
    """

    def __init__(
        self,
        extractor: DinoV3FeatureExtractor,
        heatmap_head: JointHeatmapHead,
        depth_decoder: DepthQueryDecoder,
        depth_head: DepthCoeffHead,
        reference_area_m2: float,
        log_scale: float,
        *,
        heatmap_edge_mode: EdgeDecodeMode = "analytic",
        heatmap_decode_backend: HeatmapDecodeBackend = "auto",
    ):
        super().__init__()
        self.extractor = extractor
        self.heatmap_head = heatmap_head
        self.depth_decoder = depth_decoder
        self.depth_head = depth_head
        self.reference_area_m2 = reference_area_m2
        self.log_scale = log_scale
        self.heatmap_edge_mode: EdgeDecodeMode = heatmap_edge_mode
        self.heatmap_decode_backend: HeatmapDecodeBackend = heatmap_decode_backend

    def predict_frame(
        self, crop_rgb: Tensor, proj_K: Tensor, *, num_wrist_samples: int = 1
    ) -> dict[str, Tensor]:
        """Estimate root translation and the observations supporting it.

        Parameters
        ----------
        crop_rgb : Tensor
            Canonical-right RGB crops of shape (B, 3, H, W), in [0, 1].
        proj_K : Tensor
            Pinhole intrinsics of shape (B, 3, 3), in px, matching the crop's
            resize and mirror convention and on the crop device.
        num_wrist_samples : int, default=1
            Positive pixel sample count U. Index zero uses the root pixel mean.
            For U>1, additional positions use the PyTorch RNG on the crop device.

        Returns
        -------
        dict[str, Tensor]
            ``pred_hm`` (B, 21, Ht, Wt) contains raw joint responses.
            ``pred_hm_j2d`` (B, 21, 2) is the mean in px and may extend
            outside the crop. ``pred_hm_cov`` (B, 21, 2, 2) is the covariance
            in px squared. ``pred_hm_cfd`` (B, 21) scores the decoded peak,
            with zero for weak signals or unresolved clipping. These three
            statistics are detached FP32 tensors in natural joint order.

            ``pred_depth_coeff`` (B, 1) is the dimensionless log-depth
            coefficient; ``pred_depth`` (B, 1) is FP32 camera axial depth in m.
            ``wrist_uv_px`` (B, U, 2) contains root crop pixels. ``pred_trans``
            (B, U, 3) contains corresponding root points in canonical camera
            coordinates, in m.
            All U translations for each crop share its predicted depth.

        Notes
        -----
        Model calls through ``forward`` use this same frame contract.
        """
        crop_size_hw = (crop_rgb.shape[-2], crop_rgb.shape[-1])
        features = self.extractor(crop_rgb)
        joint_heatmaps = self.heatmap_head(features.maps)
        heatmap_moments = decode_heatmap_moments(
            joint_heatmaps,
            crop_size_hw,
            edge_mode=self.heatmap_edge_mode,
            backend=self.heatmap_decode_backend,
        )
        root_mean_px = heatmap_moments["pred_hm_j2d"][:, _ROOT_JOINT_INDEX]
        root_covariance_px2 = heatmap_moments["pred_hm_cov"][:, _ROOT_JOINT_INDEX]

        root_log_depth_coeff = self.depth_head(self.depth_decoder(features))
        root_depth_m = coefficient_to_depth(
            root_log_depth_coeff,
            focal_lengths_px(proj_K),
            crop_size_hw,
            self.reference_area_m2,
            self.log_scale,
        )
        root_uv_samples_px = sample_wrist_uv(
            root_mean_px, root_covariance_px2, num_wrist_samples
        )
        root_translation_m = unproject_wrist(
            root_uv_samples_px, root_depth_m, proj_K
        )
        return {
            "pred_hm": joint_heatmaps,
            **heatmap_moments,
            "pred_depth_coeff": root_log_depth_coeff,
            "pred_depth": root_depth_m,
            "wrist_uv_px": root_uv_samples_px,
            "pred_trans": root_translation_m,
        }

    forward = predict_frame
