"""Expose single-frame Swarm pose prediction and caller-owned causal tracking."""

from typing import Literal, Self

from torch import Tensor, nn

from common.kinematics import BilateralManoJointDecoder

from .frame_pose import FramePose, project_weak_perspective
from .memory import MotionMemory
from .motion import MotionDecoder
from .pose_sampler import PoseSampler

PoseTrainingStage = Literal["stage1", "pose_sampler", "motion"]


class PoseDynamics(nn.Module):
    """Estimate MANO pose and causal motion from canonical-right hand crops.

    The frame encoder supplies geometry for pose sampling and visual roles
    for motion, so both branches can reuse a single image encoding. The
    caller owns each track's streaming state.

    Parameters
    ----------
    frame_pose : FramePose
        Frame estimator supplying pose, weak camera, and visual evidence.
    sampler : PoseSampler
        Conditional residual sampler for same-frame hypotheses.
    motion : MotionDecoder
        Causal decoder for adjacent-step rotation edges.
    mano : BilateralManoJointDecoder
        Shared decoder for the frame pose and sampled poses, using the
        shape basis selected for each crop.
    """

    def __init__(
        self,
        frame_pose: FramePose,
        sampler: PoseSampler,
        motion: MotionDecoder,
        mano: BilateralManoJointDecoder,
    ):
        super().__init__()
        self.frame_pose = frame_pose
        self.sampler = sampler
        self.motion = motion
        self.mano = mano
        self._training_stage: PoseTrainingStage | None = None

    def set_training_stage(
        self, stage: PoseTrainingStage, *, freeze_backbone: bool = True
    ) -> None:
        """Select the active subtree before constructing DDP and the optimizer.

        Stage 1 can train its DINOv3 features when ``freeze_backbone`` is
        false. Both downstream stages use frozen Stage 1 conditions. Their
        sibling remains outside the optimization and in evaluation mode.
        """
        self._training_stage = stage
        self.frame_pose.requires_grad_(stage == "stage1")
        self.frame_pose.extractor.set_backbone_trainable(
            stage == "stage1" and not freeze_backbone
        )
        self.sampler.requires_grad_(stage == "pose_sampler")
        self.motion.requires_grad_(stage == "motion")
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        """Set the model mode while keeping inactive training subtrees in eval."""
        super().train(mode)
        if mode and self._training_stage is not None:
            self.frame_pose.train(self._training_stage == "stage1")
            self.sampler.train(self._training_stage == "pose_sampler")
            self.motion.train(self._training_stage == "motion")
            if not self.frame_pose.extractor.backbone.cls_token.requires_grad:
                self.frame_pose.extractor.backbone.eval()
        return self

    def predict_frame(
        self,
        crop_rgb: Tensor,
        use_native_left_shapedirs: Tensor,
        *,
        num_pose_samples: int = 0,
    ) -> dict[str, Tensor]:
        """Decode a batch of canonical-right hand crops.

        Parameters
        ----------
        crop_rgb : Tensor
            Canonical-right RGB crops of shape (B, 3, H, W), in [0, 1].
        use_native_left_shapedirs : Tensor
            Boolean tensor of shape (B,), on the crop device. True conditions
            the shape head on the native left basis and selects the left MANO
            asset. Geometry is still returned in canonical-right coordinates.
        num_pose_samples : int, default=0
            Zero requests the frame baseline only. Positive S integrates
            the prior-mean trajectory first and S-1 random prior draws per
            role using the PyTorch RNG on the prior's device.

        Returns
        -------
        dict[str, Tensor]
            ``pose_queries`` (B, 13, Dq) contains root, five parent-relative
            finger roles, five root-relative finger roles, shape and camera.
            ``root_rotation`` (B, 3, 3) is the root orientation in camera axes.
            ``finger_local_rotation`` (B, 15, 3, 3) is parent-relative and
            ``finger_root_relative_rotation`` (B, 15, 3, 3) is root-relative.
            ``mano_pose`` and ``global_pose`` both have shape (B, 16, 3, 3).
            The former pairs the root with parent-relative finger rotations.
            The latter pairs it with camera-axis finger orientations, obtained
            by composing the root and independently estimated root-relative
            orientations. Rotation outputs use FP32 and MANO rotation order
            (root when present, then index, middle, pinky, ring, thumb).

            ``mano_betas`` (B, 10) contains MANO shape coefficients.
            ``weak_camera`` (B, 3) stores scale in px/m and x/y offsets in px.
            ``mano_joints_m`` (B, 21, 3) is root-aligned in camera axes, in m.
            ``mano_uv_px`` and ``heatmap_uv_px`` (B, 21, 2) are weak-projected
            MANO joints and detached heatmap means in crop pixels, respectively.
            ``joint_heatmaps`` (B, 21, Ht, Wt) contains raw heatmap responses.
            All 21-point fields follow natural joint order (root, thumb,
            index, middle, ring, pinky).

            For S>0 the result also includes ``joint_disagreement_px`` and
            ``joint_ambiguous`` (B, 21). Disagreement measures the crop-pixel
            distance. Ambiguity combines its threshold with MANO projections
            outside the crop. ``pose_samples`` (B, S, 16, 3, 3) uses MANO pose
            layout, and ``joint_samples_m`` (B, S, 21, 3) uses the frame joints'
            order and coordinates with an added S axis.

        Notes
        -----
        The shape flag affects the shape head and MANO geometry. Projected
        MANO joints can in turn change the evidence and pose samples. Model
        calls through ``forward`` use this same frame contract.
        """
        return self._predict_frame(
            crop_rgb, use_native_left_shapedirs, num_pose_samples
        )

    def _predict_frame(
        self,
        crop_rgb: Tensor,
        use_native_left_shapedirs: Tensor,
        num_pose_samples: int,
        target_multi_pose: Tensor | None = None,
    ) -> dict[str, Tensor]:
        frame, deepest_patch_map = self.frame_pose(
            crop_rgb, use_native_left_shapedirs
        )
        use_right_mano_asset = ~use_native_left_shapedirs.bool()
        mano_joints_m = self.mano(
            frame["mano_pose"], frame["mano_betas"], use_right_mano_asset
        )
        frame["mano_joints_m"] = mano_joints_m
        frame["mano_uv_px"] = project_weak_perspective(
            mano_joints_m, frame["weak_camera"]
        )
        if num_pose_samples:
            crop_size_hw = (crop_rgb.shape[-2], crop_rgb.shape[-1])
            frame.update(
                self.sampler(
                    deepest_patch_map,
                    frame["heatmap_uv_px"],
                    frame["mano_uv_px"],
                    frame["mano_pose"],
                    crop_size_hw,
                    num_pose_samples,
                    target_multi_pose=target_multi_pose,
                )
            )
            pose_samples = frame["pose_samples"]
            # Flatten (B, S) for MANO and broadcast the frame's shape data over S.
            frame["joint_samples_m"] = self.mano(
                pose_samples.flatten(0, 1),
                frame["mano_betas"].repeat_interleave(num_pose_samples, dim=0),
                use_right_mano_asset.repeat_interleave(num_pose_samples),
            ).unflatten(0, pose_samples.shape[:2])
        return frame

    def forward(
        self,
        crop_rgb: Tensor,
        use_native_left_shapedirs: Tensor,
        *,
        num_pose_samples: int = 0,
        target_multi_pose: Tensor | None = None,
        step_valid: Tensor | None = None,
        observation_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run a frame prediction or a Motion window from empty memory.

        Single-frame calls follow ``predict_frame``. Pose sampler training
        adds ``target_multi_pose`` (B, N, 16, 3, 3) and requests samples in
        the same pass. Motion uses windows (B, T, 3, H, W) with both masks
        (B, T) and returns frames and edges in one dictionary for training
        and evaluation. Use ``forward_chunk`` for Motion with pose samples.

        Raises
        ------
        ValueError
            If only one Motion mask is supplied, or both masks are supplied
            with a nonzero sample count or a pose training target.
        """
        if (step_valid is None) != (observation_valid is None):
            raise ValueError(
                "step_valid and observation_valid must be provided together."
            )
        if step_valid is not None and observation_valid is not None:
            if num_pose_samples != 0 or target_multi_pose is not None:
                raise ValueError(
                    "Motion forward requires num_pose_samples=0 and target_multi_pose=None. "
                    "Use forward_chunk(..., num_pose_samples=...) to sample poses with motion edges."
                )
            frames, edges, _ = self.forward_chunk(
                crop_rgb, use_native_left_shapedirs, step_valid, observation_valid
            )
            return frames | edges
        return self._predict_frame(
            crop_rgb, use_native_left_shapedirs, num_pose_samples, target_multi_pose
        )

    def forward_chunk(
        self,
        crop_rgb: Tensor,
        use_native_left_shapedirs: Tensor,
        step_valid: Tensor,
        observation_valid: Tensor,
        *,
        state: MotionMemory | None = None,
        continuity: Tensor | None = None,
        num_pose_samples: int = 0,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], MotionMemory]:
        """Predict frame observations and incoming motion edges for ordered tracks.

        Parameters
        ----------
        crop_rgb : Tensor
            Canonical-right RGB crops (B, T, 3, H, W), in [0, 1]. Each
            batch row follows one sequence, view, and hand track over time.
        use_native_left_shapedirs : Tensor
            Boolean shape-basis flags, per track (B,) or per step (B, T).
        step_valid : Tensor
            Boolean mask (B, T). True advances the row's sampling timeline;
            false marks padding and preserves the entire state row.
        observation_valid : Tensor
            Boolean mask (B, T). A real step without an observation
            advances the history with an invalid slot and breaks both
            adjacent edges involving that step.
        state : MotionMemory or None, optional
            Prior state for these batch rows, on the model input device.
            Use None for an empty history when starting new tracks.
        continuity : Tensor or None, optional
            Boolean mask (B, T). False suppresses the incoming edge at that
            step. State advances according to the step and observation masks.
            None applies no additional edge restriction.
        num_pose_samples : int, default=0
            Optional same-frame pose sample count, as in ``predict_frame``.

        Returns
        -------
        frames : dict[str, Tensor]
            ``predict_frame`` fields with leading axes (B, T). Frame
            prediction runs for all positions supplied in the chunk.
        edges : dict[str, Tensor]
            ``root_delta`` (B, T, 3, 3) is the camera-axis root increment.
            ``finger_root_relative_delta`` (B, T, 15, 3, 3) is the root-frame
            finger increment. ``global_delta`` (B, T, 16, 3, 3) contains root
            and finger increments in camera axes, in MANO rotation order.
            ``root_delta_scale_rad`` (B, T) and ``finger_global_delta_scale_rad``
            (B, T, 5) give positive angular scales in radians. Use the Boolean
            ``pair_valid`` (B, T) to select usable values from these fields.
        next_state : MotionMemory
            History and direct predecessor to pass into the next chunk of
            the same ordered tracks.

        Notes
        -----
        Flags and masks are on the crop device. An incoming edge uses the
        previous real sampling step, which may be in an earlier chunk.
        """
        batch_size, num_steps = crop_rgb.shape[:2]
        if use_native_left_shapedirs.ndim == 1:
            use_native_left_shapedirs = use_native_left_shapedirs[:, None].expand(
                -1, num_steps
            )
        flat_frames = self.predict_frame(
            crop_rgb.flatten(0, 1),
            use_native_left_shapedirs.flatten(0, 1),
            num_pose_samples=num_pose_samples,
        )
        frames = {
            name: value.unflatten(0, (batch_size, num_steps))
            for name, value in flat_frames.items()
        }
        edges, next_state = self.motion(
            frames["pose_queries"],
            frames["root_rotation"],
            step_valid,
            observation_valid,
            continuity,
            state,
        )
        return frames, edges, next_state
