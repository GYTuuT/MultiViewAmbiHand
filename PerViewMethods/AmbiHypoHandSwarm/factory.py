"""Assemble the two independently callable single-view Swarm networks."""

from common.kinematics import BilateralManoJointDecoder
from common.modules.backbones import ViTPretrainedBackboneSource
from common.modules.layers.upsample import UpsampleType
from ProjectPathManager import PROJECT_PATH_MANAGER

from .feature_extractor import BackboneType, create_feature_extractor
from .HeatmapTrans._decode import EdgeDecodeMode
from .HeatmapTrans.depth import DepthCoeffHead, DepthQueryDecoder
from .HeatmapTrans.estimator import HeatmapTrans
from .HeatmapTrans.joint_heatmaps import HeatmapDecodeBackend, JointHeatmapHead
from .PoseDynamics.estimator import PoseDynamics
from .PoseDynamics.frame_pose import FramePose
from .PoseDynamics.memory import CausalMemoryAttention
from .PoseDynamics.motion import MotionDecoder, MotionDeltaHead, MotionPairDecoder
from .PoseDynamics.pose_flow import FlowMethod, PoseResidualFlow
from .PoseDynamics.pose_queries import PoseQueryDecoder
from .PoseDynamics.pose_sampler import JointEvidenceEncoder, PoseSampler

__all__ = ["create_pose_dynamics", "create_heatmap_trans"]


def create_pose_dynamics(
    *,
    backbone_type: BackboneType = "vit_base",
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    freeze_backbone: bool = True,
    feature_layer_ids: tuple[int, ...] = (-5, -1),
    heatmap_dim: int = 64,
    heatmap_scale: int = 2,
    upsample_mode: UpsampleType = "bilinear",
    heatmap_edge_mode: EdgeDecodeMode = "analytic",
    query_dim: int = 256,
    query_heads: int = 8,
    query_layers: int = 3,
    query_ffn_dim: int = 512,
    frame_head_dim: int = 256,
    reference_length_m: float = 0.2,
    threshold_ratio: float = 0.04,
    evidence_dim: int = 256,
    evidence_heads: int = 8,
    evidence_layers: int = 2,
    evidence_ffn_dim: int = 512,
    flow_hidden_dim: int = 256,
    flow_time_dim: int = 128,
    flow_layers: int = 2,
    flow_steps: int = 10,
    flow_method: FlowMethod = "euler",
    target_rotvec_noise_std: float = 0.05,
    motion_dim: int = 256,
    motion_heads: int = 8,
    motion_ffn_dim: int = 512,
    motion_head_dim: int = 128,
    memory_capacity: int = 9,
    memory_layers: int = 2,
    pair_layers: int = 2,
) -> PoseDynamics:
    """Build the frame estimator, conditional pose flow and causal motion decoder.

    Parameters
    ----------
    backbone_type : BackboneType
        DINOv3 patch-16 backbone size.
    pretrained_backbone_source : ViTPretrainedBackboneSource or None
        Local source of backbone weights. None uses random initialization.
    freeze_backbone : bool
        Disable gradients on backbone parameters when true.
    feature_layer_ids : tuple of int
        Distinct block indices in increasing depth order, with Python indexing.
    heatmap_dim, heatmap_scale : int
        Heatmap head channel width and per-fusion upsampling factor.
    upsample_mode : UpsampleType
        Upsampling implementation for the fused heatmap features. Lateral
        maps align to the upsampled size with bilinear interpolation.
    heatmap_edge_mode : EdgeDecodeMode
        Recover clipped heatmap peaks by analytic compensation or fitting.
    query_dim, query_heads, query_layers, query_ffn_dim : int
        Frame role width, attention head count, block count, and FFN width.
    frame_head_dim : int
        Hidden width of the per-role regression heads.
    reference_length_m : float
        Reference hand length in metres for weak-camera scale.
    threshold_ratio : float
        Joint disagreement threshold relative to the longer crop side.
    evidence_dim, evidence_heads, evidence_layers, evidence_ffn_dim : int
        Joint evidence width, attention head count, block count, and FFN width.
    flow_hidden_dim, flow_time_dim, flow_layers : int
        Velocity model hidden width, time embedding width, and residual depth.
    flow_steps : int
        Number of ODE steps across the unit Flow interval.
    flow_method : FlowMethod
        ODE integrator used for pose residual sampling.
    target_rotvec_noise_std : float
        Per-component Gaussian standard deviation in radians for root and
        finger Flow target rotation vectors during training. Zero disables it.
    motion_dim, motion_heads, motion_ffn_dim, motion_head_dim : int
        Motion token width, attention head count, FFN width, and regression
        head hidden width.
    memory_capacity, memory_layers, pair_layers : int
        Historical capacity in sampling steps and attention block counts for
        the history read and pair decoder, respectively.

    Returns
    -------
    PoseDynamics
        Independent network with a shared MANO decoder and no track state.

    Notes
    -----
    MANO assets and any requested backbone weights use project-owned paths.
    """
    extractor = create_feature_extractor(
        backbone_type=backbone_type,
        pretrained_backbone_source=pretrained_backbone_source,
        feature_layer_ids=feature_layer_ids,
        freeze_backbone=freeze_backbone,
    )
    frame_pose = FramePose(
        extractor=extractor,
        queries=PoseQueryDecoder(
            image_dim=extractor.width,
            width=query_dim,
            heads=query_heads,
            layers=query_layers,
            ffn_dim=query_ffn_dim,
        ),
        heatmaps=JointHeatmapHead(
            image_dim=extractor.width,
            num_levels=len(feature_layer_ids),
            width=heatmap_dim,
            scale=heatmap_scale,
            mode=upsample_mode,
        ),
        width=query_dim,
        hidden_dim=frame_head_dim,
        reference_length_m=reference_length_m,
        heatmap_edge_mode=heatmap_edge_mode,
    )
    sampler = PoseSampler(
        encoder=JointEvidenceEncoder(
            image_dim=extractor.width,
            width=evidence_dim,
            heads=evidence_heads,
            layers=evidence_layers,
            ffn_dim=evidence_ffn_dim,
        ),
        flow=PoseResidualFlow(
            condition_dim=evidence_dim,
            hidden_dim=flow_hidden_dim,
            time_dim=flow_time_dim,
            layers=flow_layers,
            steps=flow_steps,
            method=flow_method,
        ),
        threshold_ratio=threshold_ratio,
        target_rotvec_noise_std=target_rotvec_noise_std,
    )
    motion = MotionDecoder(
        query_dim=query_dim,
        width=motion_dim,
        memory=CausalMemoryAttention(
            width=motion_dim,
            heads=motion_heads,
            layers=memory_layers,
            ffn_dim=motion_ffn_dim,
            capacity=memory_capacity,
        ),
        pair=MotionPairDecoder(
            width=motion_dim,
            heads=motion_heads,
            layers=pair_layers,
            ffn_dim=motion_ffn_dim,
        ),
        head=MotionDeltaHead(width=motion_dim, hidden_dim=motion_head_dim),
    )
    return PoseDynamics(
        frame_pose=frame_pose,
        sampler=sampler,
        motion=motion,
        mano=BilateralManoJointDecoder(PROJECT_PATH_MANAGER.mano_model_dir),
    )


def create_heatmap_trans(
    *,
    backbone_type: BackboneType = "vit_base",
    pretrained_backbone_source: ViTPretrainedBackboneSource | None = "dinov3",
    freeze_backbone: bool = True,
    feature_layer_ids: tuple[int, ...] = (-8, -4, -1),
    heatmap_dim: int = 128,
    heatmap_scale: int = 2,
    upsample_mode: UpsampleType = "bilinear",
    heatmap_edge_mode: EdgeDecodeMode = "analytic",
    heatmap_decode_backend: HeatmapDecodeBackend = "auto",
    depth_dim: int = 256,
    depth_heads: int = 8,
    depth_layers_per_level: int = 1,
    depth_ffn_expansion: int = 4,
    depth_hidden_dim: int = 128,
    reference_area_m2: float = 0.04,
    log_scale: float = 4.0,
) -> HeatmapTrans:
    """Build an independent heatmap and depth regressor.

    Parameters
    ----------
    backbone_type : BackboneType
        DINOv3 patch-16 backbone size.
    pretrained_backbone_source : ViTPretrainedBackboneSource or None
        Local source of backbone weights, resolved through the project paths.
        None uses random initialization.
    freeze_backbone : bool
        Disable gradients on backbone parameters when true.
    feature_layer_ids : tuple of int
        Distinct block indices in increasing depth order, with Python indexing.
    heatmap_dim, heatmap_scale : int
        Heatmap head channel width and per-fusion upsampling factor.
    upsample_mode : UpsampleType
        Upsampling implementation for the fused heatmap features.
    heatmap_edge_mode : EdgeDecodeMode
        Recover clipped heatmap peaks by analytic compensation or fitting.
    heatmap_decode_backend : HeatmapDecodeBackend
        Prefer native decoding (``auto``), use PyTorch (``python``), or
        require the native kernel for the input device (``native``).
    depth_dim, depth_heads, depth_layers_per_level : int
        Depth query width, attention head count, and number of attention
        blocks per selected feature level.
    depth_ffn_expansion, depth_hidden_dim : int
        FFN expansion factor in depth attention and hidden width of the
        depth coefficient regressor, respectively.
    reference_area_m2 : float
        Reference hand area in square metres for computing the depth scale.
    log_scale : float
        Multiplier on the natural logarithm of depth relative to reference.

    Returns
    -------
    HeatmapTrans
        Independent metric root estimator with a single depth per crop.
    """
    extractor = create_feature_extractor(
        backbone_type=backbone_type,
        pretrained_backbone_source=pretrained_backbone_source,
        feature_layer_ids=feature_layer_ids,
        freeze_backbone=freeze_backbone,
    )
    num_feature_levels = len(feature_layer_ids)
    return HeatmapTrans(
        extractor=extractor,
        heatmap_head=JointHeatmapHead(
            image_dim=extractor.width,
            num_levels=num_feature_levels,
            width=heatmap_dim,
            scale=heatmap_scale,
            mode=upsample_mode,
        ),
        depth_decoder=DepthQueryDecoder(
            image_dim=extractor.width,
            width=depth_dim,
            levels=num_feature_levels,
            layers_per_level=depth_layers_per_level,
            heads=depth_heads,
            ffn_expansion=depth_ffn_expansion,
        ),
        depth_head=DepthCoeffHead(width=depth_dim, hidden_dim=depth_hidden_dim),
        reference_area_m2=reference_area_m2,
        log_scale=log_scale,
        heatmap_edge_mode=heatmap_edge_mode,
        heatmap_decode_backend=heatmap_decode_backend,
    )
