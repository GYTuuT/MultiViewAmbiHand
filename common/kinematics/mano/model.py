"""Decode MANO mesh and joint geometry from rotation matrices."""

import os.path as osp
import pickle
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from .topology import resolve_fingertip_vertices

__all__ = ["ManoBasic"]


class ManoBasic(torch.nn.Module):
    """Base MANO layer implementing LBS with natural joint ordering.

    Uses a root-centred coordinate system so that, when ``set_root_as_origin``
    is ``True`` (default), mesh vertices and joints are expressed relative to the
    wrist.  The identity ``Rg @ layer(Rr, Rf) + Tg == layer(Rg @ Rr, Rf, Tg)``
    holds under this convention.

    Parameters
    ----------
    model_path : str
        Directory containing ``MANO_RIGHT.pkl`` and ``MANO_LEFT.pkl``.
    hand_type : str
        ``'right'`` or ``'left'``.
    set_root_as_origin : bool
        Centre the coordinate system at the wrist root.
    fix_left_shapedirs : bool
        Negate the x-component of left-hand shape directions to fix a known
        sign bug in the official MANO release.
    finger_tips_mode : str | tuple[int, int, int, int, int]
        Fingertip vertex selection strategy:

        - ``'manopth'`` — official side-specific vertices (middle: right 444, left 445).
        - ``'smplx'`` — single vertices from the official SMPL-X convention.
        - ``'center'`` — mean of 8 nearby vertices for smoother tips.
        - A five-tuple of zero-based vertex indices in thumb, index, middle,
          ring, pinky order.

    backend : {"torch", "native"}, default="torch"
        Use the optional C++/CUDA operators for eager FP32/FP64 inference with
        gradient tracking and autocast disabled. Other modes use Torch. The
        first native call loads or builds the library for the buffer device.

    Raises
    ------
    FileNotFoundError
        If the MANO ``.pkl`` for the requested ``hand_type`` is missing.

    Attributes
    ----------
    faces : Tensor
        Triangle face indices. Shape ``(1538, 3)``.
    J_regressor : Tensor
        Dense joint-regression matrix. Shape ``(16, 778)``.
    kintree_table : Tensor
        Parent index for each skeleton joint. Shape ``(16,)``.
    lbs_weights : Tensor
        Per-vertex LBS skinning weights. Shape ``(778, 16)``.
    fingertip_vertex_idx : Tensor
        Indices (or index groups) for the five fingertips.

    Notes
    -----
    All model tensors are registered as non-trainable buffers.  Derived
    joints-only buffers (e.g. ``joint_template``) are non-persistent and are
    automatically recomputed when the state dict is loaded.

    Examples
    --------
    >>> layer = ManoBasic(model_path='checkpoints/mano_models/', hand_type='right')
    >>> verts, joints = layer(global_rmt, finger_rmt, shape)
    """

    # Type annotations for registered buffers
    faces: Tensor
    J_regressor: Tensor
    kintree_table: Tensor
    lbs_weights: Tensor
    verts_template: Tensor
    posedirs: Tensor
    shapedirs: Tensor
    fingertip_vertex_idx: Tensor
    joint_reorder_idx: Tensor
    joint_template: Tensor
    joint_shapedirs: Tensor
    fingertip_template: Tensor
    fingertip_shapedirs: Tensor
    fingertip_posedirs: Tensor
    fingertip_lbs_weights: Tensor

    def __init__(
        self,
        model_path: str = "mano",
        hand_type: str = "right",
        set_root_as_origin: bool = True,
        fix_left_shapedirs: bool = False,
        finger_tips_mode: str | tuple[int, int, int, int, int] = "manopth",
        backend: Literal["torch", "native"] = "torch",
        **kwargs,
    ) -> None:
        # See class docstring for parameter descriptions.
        super().__init__()

        assert hand_type in ["right", "left"], f"Invalid hand_type: {hand_type}"
        if backend not in ("torch", "native"):
            raise ValueError(f"Unknown MANO backend: {backend!r}")
        self.backend = backend
        self.hand_type = hand_type
        self.set_root_as_origin = set_root_as_origin

        model_name = "MANO_LEFT.pkl" if hand_type == "left" else "MANO_RIGHT.pkl"
        model_path_full = osp.join(model_path, model_name)

        if not osp.exists(model_path_full):
            raise FileNotFoundError(f"MANO model not found at: {model_path_full}")

        with open(model_path_full, "rb") as f:
            model_data = pickle.load(f)

        self._register_model_buffers(model_data, fix_left_shapedirs, hand_type)
        self._setup_fingertips(finger_tips_mode)
        self._setup_joint_forward_buffers()

        # fmt: off
        # SMPL-X order → natural order
        self.register_buffer('joint_reorder_idx', torch.tensor([
            0, # wrist
            13, 14, 15, 16, # thumb
             1,  2,  3, 17, # index
             4,  5,  6, 18, # middle
            10, 11, 12, 19, # ring
             7,  8,  9, 20  # pinky
        ], dtype=torch.long))
        # fmt: on

    def _register_model_buffers(
        self, model_data: dict, fix_left_shapedirs: bool, hand_type: str
    ) -> None:
        """Register raw MANO model tensors as non-trainable buffers."""
        self.register_buffer("faces", model_data["faces"].long())
        self.register_buffer(
            "J_regressor", model_data["J_regressor"].float().contiguous()
        )
        self.register_buffer("kintree_table", model_data["kintree_table"].long())
        self.register_buffer("lbs_weights", model_data["lbs_weights"].float())
        self.register_buffer("verts_template", model_data["verts_template"].float())
        self.register_buffer("posedirs", model_data["posedirs"].float().contiguous())

        shapedirs = model_data["shapedirs"].float()
        if fix_left_shapedirs and hand_type == "left":
            shapedirs = shapedirs.clone()
            shapedirs[:, 0, :] = shapedirs[:, 0, :] * -1
        self.register_buffer("shapedirs", shapedirs)

    def _setup_fingertips(
        self, finger_tips_mode: str | tuple[int, int, int, int, int]
    ) -> None:
        """Select fingertip vertex indices according to *finger_tips_mode*.

        For ``'center'`` each fingertip is represented by 8 nearby vertices;
        other modes use a single vertex per finger.
        """
        tip_vertices = resolve_fingertip_vertices(finger_tips_mode, self.hand_type)
        self.register_buffer(
            "fingertip_vertex_idx", torch.tensor(tip_vertices, dtype=torch.long)
        )

    def _setup_joint_forward_buffers(self) -> None:
        """Precompute and cache buffers used by the joints-only forward path."""
        joint_forward_buffers = self._derive_joint_forward_buffers()
        for name, buffer in joint_forward_buffers.items():
            self.register_buffer(name, buffer, persistent=False)

    def _derive_joint_forward_buffers(self) -> dict[str, Tensor]:
        """Derive joints-only LBS bases from the persistent MANO model buffers.

        Returns shapes used by :meth:`forward_joints` so that full mesh skinning
        can be skipped when only joint positions are needed.
        """
        fingertip_indices = self.fingertip_vertex_idx.reshape(-1)
        joint_template = torch.einsum(
            "vk,jv->jk", self.verts_template, self.J_regressor
        )
        joint_shapedirs = torch.einsum(
            "vkl,jv->jkl", self.shapedirs, self.J_regressor
        )
        fingertip_posedirs = self.posedirs.reshape(self.posedirs.shape[0], -1, 3)[
            :, fingertip_indices, :
        ].reshape(self.posedirs.shape[0], -1)

        return {
            "joint_template": joint_template,
            "joint_shapedirs": joint_shapedirs,
            "fingertip_template": self.verts_template[fingertip_indices],
            "fingertip_shapedirs": self.shapedirs[fingertip_indices],
            "fingertip_posedirs": fingertip_posedirs,
            "fingertip_lbs_weights": self.lbs_weights[fingertip_indices],
        }

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Reload persistent buffers and refresh derived joints-only bases."""
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for name, buffer in self._derive_joint_forward_buffers().items():
            getattr(self, name).copy_(buffer)

    def name(self) -> str:
        """Return the human-readable layer name used in logging / registries."""
        return "ManoBasic"

    def forward(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run full MANO forward pass.

        Pipeline: shape blending → joint regression → root centring → pose
        blending → forward kinematics → LBS → fingertip append → natural-order
        reindex.

        Parameters
        ----------
        global_rmt : Tensor
            Global wrist rotation matrix. Shape ``(B, 1, 3, 3)``.
        finger_rmt : Tensor
            Per-finger-joint rotation matrices. Shape ``(B, 15, 3, 3)``.
        shape : Tensor
            Shape parameters (betas). Shape ``(B, 10)``.
        trans : Tensor or None
            Global translation applied after LBS. Shape ``(B, 3)``.
            Defaults to zero when ``None``.

        Returns
        -------
        verts : Tensor
            Mesh vertices. Shape ``(B, 778, 3)``.
        joints : Tensor
            Joint positions in natural finger order (21 joints).
            Shape ``(B, 21, 3)``.

        Raises
        ------
        ValueError
            If any input tensor has an unexpected shape.
        ValueError
            If any input tensor contains NaN or Inf.
        """
        pose_matrices, shape, trans = self._prepare_forward_inputs(
            global_rmt, finger_rmt, shape, trans
        )

        vertices, joints = self._decode_geometry(
            pose_matrices, shape, joints_only=False
        )

        vertices = vertices + trans.reshape(-1, 1, 3)
        joints = joints + trans.reshape(-1, 1, 3)

        # Append fingertip joints and reorder SMPL-X → natural finger order
        fingertip_joints = vertices[
            :, self.fingertip_vertex_idx, :
        ]  # (B, 5, 3) or (B, 5, 8, 3)
        if self.fingertip_vertex_idx.ndim == 2:
            # 'center' mode: average the 8 vertices per fingertip
            fingertip_joints = fingertip_joints.mean(dim=-2)  # (B, 5, 3)
        joints_with_tips = torch.cat([joints, fingertip_joints], dim=1)  # (B, 21, 3)
        joints_reordered = joints_with_tips[:, self.joint_reorder_idx, :]

        return vertices, joints_reordered

    def forward_joints(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Compute MANO joints without skinning the full hand mesh.

        The 16 MANO skeleton joints are obtained from pre-regressed shape bases
        and forward kinematics.  Only the fingertip vertices required by the
        configured ``finger_tips_mode`` undergo pose blending and LBS, making
        this path significantly cheaper than :meth:`forward`.

        Parameters
        ----------
        global_rmt : Tensor
            Global wrist rotation matrix. Shape ``(B, 1, 3, 3)``.
        finger_rmt : Tensor
            Per-finger-joint rotation matrices. Shape ``(B, 15, 3, 3)``.
        shape : Tensor
            Shape parameters (betas). Shape ``(B, 10)``.
        trans : Tensor or None
            Global translation applied after FK. Shape ``(B, 3)``.
            Defaults to zero when ``None``.

        Returns
        -------
        Tensor
            Joint positions in natural finger order (21 joints).
            Shape ``(B, 21, 3)``.

        Raises
        ------
        ValueError
            If any input tensor has an unexpected shape.
        ValueError
            If any input tensor contains NaN or Inf.
        """
        pose_matrices, shape, trans = self._prepare_forward_inputs(
            global_rmt, finger_rmt, shape, trans
        )
        batch_size = max(pose_matrices.shape[0], shape.shape[0])
        fingertip_joints, joints = self._decode_geometry(
            pose_matrices, shape, joints_only=True
        )

        fingertip_joints = fingertip_joints + trans.reshape(-1, 1, 3)
        joints = joints + trans.reshape(-1, 1, 3)

        if self.fingertip_vertex_idx.ndim == 2:
            fingertip_joints = fingertip_joints.reshape(batch_size, 5, -1, 3).mean(
                dim=-2
            )

        joints_with_tips = torch.cat([joints, fingertip_joints], dim=1)
        return joints_with_tips[:, self.joint_reorder_idx, :]

    def _decode_geometry(
        self, pose: Tensor, shape: Tensor, *, joints_only: bool
    ) -> tuple[Tensor, Tensor]:
        if self.backend == "native" and self._use_native(pose, shape):
            from .native import load_backend

            load_backend(pose.device.type)
            if joints_only:
                return torch.ops.mano_lbs.joints(
                    pose,
                    shape,
                    self.joint_template,
                    self.joint_shapedirs,
                    self.fingertip_template,
                    self.fingertip_shapedirs,
                    self.fingertip_posedirs,
                    self.fingertip_lbs_weights,
                    self.kintree_table,
                    self.set_root_as_origin,
                )
            return torch.ops.mano_lbs.full(
                pose,
                shape,
                self.verts_template,
                self.shapedirs,
                self.J_regressor,
                self.posedirs,
                self.lbs_weights,
                self.kintree_table,
                self.set_root_as_origin,
            )
        if joints_only:
            return self._skin_fingertips(pose, shape)
        return self._linear_blend_skinning(pose, shape)

    @staticmethod
    def _use_native(pose: Tensor, shape: Tensor) -> bool:
        device_type = pose.device.type
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active()
            or device_type not in ("cpu", "cuda")
            or torch.is_autocast_enabled(device_type)
            or pose.size(0) == 0
            or pose.size(0) != shape.size(0)
        ):
            return False
        if pose.dtype == torch.float64:
            return True
        if pose.dtype != torch.float32:
            return False
        matmul = (
            torch.backends.cuda.matmul
            if device_type == "cuda"
            else torch.backends.mkldnn.matmul  # pyright: ignore[reportAttributeAccessIssue]
        )
        return matmul.fp32_precision in ("ieee", "none")

    def _skin_fingertips(
        self, pose_matrices: Tensor, shape: Tensor
    ) -> tuple[Tensor, Tensor]:
        batch_size = max(pose_matrices.shape[0], shape.shape[0])
        identity = torch.eye(3, dtype=shape.dtype, device=shape.device).reshape(
            1, 1, 3, 3
        )

        joints = self.joint_template.unsqueeze(0) + torch.einsum(
            "bl,jkl->bjk", shape, self.joint_shapedirs
        )
        fingertip_vertices = self.fingertip_template.unsqueeze(0) + torch.einsum(
            "bl,vkl->bvk", shape, self.fingertip_shapedirs
        )

        if self.set_root_as_origin:
            root_joint = joints[:, :1, :]
            joints = joints - root_joint
            fingertip_vertices = fingertip_vertices - root_joint

        pose_feature = (pose_matrices[:, 1:, ...] - identity).reshape(batch_size, -1)
        fingertip_vertices = fingertip_vertices + torch.matmul(
            pose_feature, self.fingertip_posedirs
        ).reshape(batch_size, -1, 3)

        joints_relative = self._compute_relative_joints(joints)
        transformation_matrices = self._compute_transformation_chain(
            pose_matrices, joints_relative
        )
        fingertip_joints = self._apply_lbs_weights(
            fingertip_vertices,
            transformation_matrices,
            joints,
            self.fingertip_lbs_weights,
        )
        joints = transformation_matrices[:, :, :3, 3]
        return fingertip_joints, joints

    def _prepare_forward_inputs(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Validate inputs, allocate default translation, and move to buffer device."""
        batch_size = max(global_rmt.shape[0], finger_rmt.shape[0], shape.shape[0])

        if global_rmt.shape[1:] != (1, 3, 3):
            raise ValueError(
                f"Expected global_rmt shape (B, 1, 3, 3), got {global_rmt.shape}"
            )
        if finger_rmt.shape[1:] != (15, 3, 3):
            raise ValueError(
                f"Expected finger_rmt shape (B, 15, 3, 3), got {finger_rmt.shape}"
            )
        if shape.shape[1:] != (10,):
            raise ValueError(f"Expected shape (B, 10), got {shape.shape}")
        if trans is not None and trans.shape[1:] != (3,):
            raise ValueError(f"Expected trans shape (B, 3), got {trans.shape}")

        # CUDA eager validation normally synchronizes twice per tensor. Check the
        # common valid batch once, then retain field-specific errors on failure.
        inputs = (
            (global_rmt, finger_rmt, shape)
            if trans is None
            else (global_rmt, finger_rmt, shape, trans)
        )
        check_together = (
            self.backend == "native"
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and global_rmt.is_cuda
            and all(
                t.device == global_rmt.device and t.dtype == global_rmt.dtype
                for t in inputs
            )
            and global_rmt.dtype in (torch.float32, torch.float64)
        )
        if (
            not check_together
            or not torch.isfinite(torch.cat([t.reshape(-1) for t in inputs])).all()
        ):
            self._validate_tensor_values(global_rmt, "global_rmt")
            self._validate_tensor_values(finger_rmt, "finger_rmt")
            self._validate_tensor_values(shape, "shape")

            if trans is not None:
                self._validate_tensor_values(trans, "trans")

        device = self.verts_template.device
        dtype = self.verts_template.dtype
        global_rmt = global_rmt.to(device=device, dtype=dtype)
        finger_rmt = finger_rmt.to(device=device, dtype=dtype)
        shape = shape.to(device=device, dtype=dtype)

        if trans is None:
            trans = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        else:
            trans = trans.to(device=device, dtype=dtype)

        pose_matrices = torch.cat([global_rmt, finger_rmt], dim=1)  # (B, 16, 3, 3)
        return pose_matrices, shape, trans

    def _linear_blend_skinning(
        self, pose: Tensor, shape: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Full LBS pipeline: shape blend → joint regression → root centring → pose blend → FK → LBS.

        Parameters
        ----------
        pose : Tensor
            Per-joint rotation matrices (root + 15 finger joints).
            Shape ``(B, 16, 3, 3)``.
        shape : Tensor
            Beta parameters. Shape ``(B, 10)``.

        Returns
        -------
        vertices : Tensor
            Skinned mesh vertices. Shape ``(B, 778, 3)``.
        joints : Tensor
            Transformed joint positions before fingertip append.
            Shape ``(B, 16, 3)``.
        """
        batch_size = max(shape.shape[0], pose.shape[0])
        num_verts, num_joints = 778, 16
        device, dtype = shape.device, shape.dtype

        identity = torch.eye(3, dtype=dtype, device=device).reshape(1, 1, 3, 3)

        # 1. Shape deformation
        vertices = self.verts_template.unsqueeze(0) + torch.einsum(
            "bl,vkl->bvk", shape, self.shapedirs
        )

        # 2. Joint regression
        joints = torch.einsum("bvk,jv->bjk", vertices, self.J_regressor)

        # 3. Root centring (preserves gradient flow)
        if self.set_root_as_origin:
            root_joint = joints[:, :1, :]
            vertices = vertices - root_joint
            joints = joints - root_joint

        # 4. Pose-dependent deformation
        finger_rotations = pose[:, 1:, ...]
        pose_feature = (finger_rotations - identity).reshape(batch_size, -1)
        vertices = vertices + torch.matmul(pose_feature, self.posedirs).reshape(
            batch_size, -1, 3
        )

        # 5. Forward kinematics
        joints_relative = self._compute_relative_joints(joints)
        transformation_matrices = self._compute_transformation_chain(
            pose, joints_relative
        )

        # 6. LBS weight blending
        vertices_transformed = self._apply_lbs_weights(
            vertices, transformation_matrices, joints
        )
        joints_transformed = transformation_matrices[:, :, :3, 3]

        return vertices_transformed, joints_transformed

    def _compute_relative_joints(self, joints: Tensor) -> Tensor:
        """Subtract parent positions so each joint is expressed relative to its parent in the kinematic tree."""
        joints_rel = joints.clone()
        joints_rel[:, 1:] = joints_rel[:, 1:] - joints[:, self.kintree_table[1:]]
        return joints_rel

    def _compute_transformation_chain(
        self, pose: Tensor, joints_rel: Tensor
    ) -> Tensor:
        """Build 4×4 rigid transforms and chain them root → MCP → PIP → DIP per finger.

        Returns
        -------
        Tensor
            Accumulated homogeneous transforms. Shape ``(B, 16, 4, 4)``.
        """
        batch_size, num_joints = pose.shape[0], pose.shape[1]

        transform_matrices = self._create_transform_matrices(
            pose.reshape(-1, 3, 3), joints_rel.reshape(-1, 3, 1)
        ).reshape(-1, num_joints, 4, 4)

        root_transform = transform_matrices[:, :1]
        finger_transforms = transform_matrices[:, 1:].reshape(-1, 5, 3, 4, 4)

        # Accumulate along each finger: root → MCP → PIP → DIP
        finger_level_0 = torch.matmul(
            root_transform.repeat(1, 5, 1, 1), finger_transforms[:, :, 0]
        )
        finger_level_1 = torch.matmul(finger_level_0, finger_transforms[:, :, 1])
        finger_level_2 = torch.matmul(finger_level_1, finger_transforms[:, :, 2])

        finger_transforms_combined = torch.stack(
            [finger_level_0, finger_level_1, finger_level_2], dim=2
        )
        final_transforms = torch.cat(
            [root_transform, finger_transforms_combined.reshape(-1, 15, 4, 4)], dim=1
        )

        return final_transforms

    def _apply_lbs_weights(
        self,
        vertices: Tensor,
        transforms: Tensor,
        joints: Tensor,
        vertex_lbs_weights: Tensor | None = None,
    ) -> Tensor:
        """Blend per-joint transforms by LBS skinning weights and apply to vertices."""
        batch_size, num_verts = vertices.shape[0], vertices.shape[1]

        # Re-anchor transforms relative to rest-pose joint positions
        joint_offset = torch.matmul(transforms[..., :3, :3], joints.unsqueeze(-1))

        transforms_rotations = transforms[..., :3, :3]
        transforms_translations = transforms[..., :3, 3:] - joint_offset
        transforms_bottom = transforms[..., 3:, :]

        transforms_top = torch.cat(
            [transforms_rotations, transforms_translations], dim=-1
        )
        transforms_copy = torch.cat([transforms_top, transforms_bottom], dim=-2)

        if vertex_lbs_weights is None:
            vertex_lbs_weights = self.lbs_weights
        lbs_weights = vertex_lbs_weights.unsqueeze(0).repeat(batch_size, 1, 1)
        blended_transforms = torch.matmul(
            lbs_weights, transforms_copy.reshape(batch_size, -1, 16)
        )
        blended_transforms = blended_transforms.reshape(batch_size, num_verts, 4, 4)

        vertices_homogeneous = torch.cat(
            [
                vertices,
                torch.ones(
                    batch_size,
                    num_verts,
                    1,
                    device=vertices.device,
                    dtype=vertices.dtype,
                ),
            ],
            dim=-1,
        )
        vertices_transformed = torch.matmul(
            blended_transforms, vertices_homogeneous.unsqueeze(-1)
        )

        return vertices_transformed[..., :3, 0]

    def _create_transform_matrices(
        self, rotation: Tensor, translation: Tensor
    ) -> Tensor:
        """Construct 4×4 homogeneous transforms from rotation matrices and translation vectors."""
        rotation_padded = F.pad(rotation, [0, 0, 0, 1])
        translation_padded = F.pad(translation, [0, 0, 0, 1], value=1)

        return torch.cat([rotation_padded, translation_padded], dim=2)

    @staticmethod
    def _validate_tensor_values(tensor: Tensor, tensor_name: str) -> None:
        """Check for NaN / Inf; uses ``torch._assert_async`` under ``torch.compile``."""
        if torch.compiler.is_compiling():
            torch._assert_async(
                ~torch.isnan(tensor).any(), f"{tensor_name} contains NaN values"
            )
            torch._assert_async(
                ~torch.isinf(tensor).any(), f"{tensor_name} contains infinite values"
            )
            return

        if torch.isnan(tensor).any():
            raise ValueError(f"{tensor_name} contains NaN values")
        if torch.isinf(tensor).any():
            raise ValueError(f"{tensor_name} contains infinite values")
