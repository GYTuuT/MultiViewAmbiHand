"""MANO hand model layers implementing Linear Blend Skinning (LBS).

Public symbols
--------------
- :class:`ManoBasic` — core LBS layer accepting rotation-matrix inputs ``(B, J, 3, 3)``.
- :class:`RotMatrixManolayer` — accepts rotation matrices directly.
- :class:`RotVectorManolayer` — converts axis-angle vectors to matrices internally.
- :class:`RotQuaternionManolayer` — converts quaternions ``(w, x, y, z)`` to matrices internally.
- :class:`ManoPcaLayer` — PCA compression / reconstruction for 45D finger poses.
- :func:`convert_finger_order` — reorder axes between SMPL-X canonical and natural finger order.
- :func:`flip_mano_pose` — mirror a hand pose across the YZ-plane (left ↔ right).
"""

__all__ = [
    "RotMatrixManolayer",
    "RotVectorManolayer",
    "RotQuaternionManolayer",
    "ManoPcaLayer",
    "convert_finger_order",
    "flip_mano_pose",
]

import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from numpy import ndarray
from torch import Tensor

# fmt: off
# MANO pose-mean rotation vectors for the right hand (48D, 16 joints × 3).
Mano_Rotvec_Mean_Right = [
    0.        ,  0.        ,  0.        ,  0.11167871, -0.04289218,  0.41644183,
    0.10881133,  0.06598568,  0.75622000, -0.09639297,  0.09091566,  0.18845929,
   -0.11809504, -0.05094385,  0.52958450, -0.14369841, -0.05524170,  0.70485710,
   -0.01918292,  0.09233685,  0.33791350, -0.45703298,  0.19628395,  0.62545750,
   -0.21465237,  0.06599829,  0.50689423, -0.36972436,  0.06034463,  0.07949023,
   -0.14186970,  0.08585263,  0.63552827, -0.30334160,  0.05788098,  0.63138920,
   -0.17612089,  0.13209307,  0.37335458,  0.85096430, -0.27692273,  0.09154807,
   -0.49983943, -0.02655647, -0.05288088,  0.53555920, -0.04596104,  0.27735803,
]
# Left-hand mean: same magnitudes as right but with y,z signs flipped (see flip_mano_pose).
Mano_Rotvec_Mean_Left = [
    0.        ,  0.        ,  0.        ,  0.11167871,  0.04289218, -0.41644183,
    0.10881133, -0.06598568, -0.75622000, -0.09639297, -0.09091566, -0.18845929,
   -0.11809504,  0.05094385, -0.52958450, -0.14369841,  0.05524170, -0.70485710,
   -0.01918292, -0.09233685, -0.33791350, -0.45703298, -0.19628395, -0.62545750,
   -0.21465237, -0.06599829, -0.50689423, -0.36972436, -0.06034463, -0.07949023,
   -0.14186970, -0.08585263, -0.63552827, -0.30334160, -0.05788098, -0.63138920,
   -0.17612089, -0.13209307, -0.37335458,  0.85096430,  0.27692273, -0.09154807,
   -0.49983943,  0.02655647,  0.05288088,  0.53555920,  0.04596104, -0.27735803,
]

# Joint order mapping: official SMPL-X canonical order vs custom natural order


# Offical MANO Joints Order ('smplx')     |         Custom (Nature) Joints Order
#      ------------------------------     |        ------------------------------
#             19    18                    |                16    12
# TIP     20   |    |    17               |           20    |    |    8
#         |    |    |    |                |            |    |    |    |
# DIP     9   12    6    3   16           |           19   15    11   7    4
#         |    |    |    |    |           |            |    |    |    |    |
# PIP     8   11    5    2   15           |           18   14    10   6    3
#         |    |    |    |    |           |            |    |    |    |    |
# MCP     7   10    4    1   14           |           17   13    9    5   2
#          \   |    |   /   /             |             \   |    |   /   /
#            \  \   /  /  13              |               \  \   /  /   1
#              \   /                      |                 \   /
# Root           0                        |                   0
#   -------------------------------       |        ------------------------------
# fmt: on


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
    finger_tips_mode : str
        Fingertip vertex selection strategy:

        - ``'manopth'`` — single vertices from the *manopth* convention.
        - ``'smplx'`` — single vertices from the official SMPL-X convention.
        - ``'center'`` — mean of 8 nearby vertices for smoother tips.

    Raises
    ------
    FileNotFoundError
        If the MANO ``.pkl`` for the requested ``hand_type`` is missing.

    Attributes
    ----------
    faces : Tensor
        Triangle face indices. Shape ``(1538, 3)``.
    J_regressor : Tensor
        Sparse joint-regression matrix. Shape ``(16, 778)``.
    kintree_table : Tensor
        Parent-child kinematic tree. Shape ``(2, 16)``.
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
        finger_tips_mode: str = "manopth",
        **kwargs,
    ) -> None:
        # See class docstring for parameter descriptions.
        super().__init__()

        assert hand_type in ["right", "left"], f"Invalid hand_type: {hand_type}"
        assert finger_tips_mode in ["manopth", "smplx", "center"], (
            f"Invalid finger_tips_mode: {finger_tips_mode}"
        )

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
        self.register_buffer("J_regressor", model_data["J_regressor"].float())
        self.register_buffer("kintree_table", model_data["kintree_table"].long())
        self.register_buffer("lbs_weights", model_data["lbs_weights"].float())
        self.register_buffer("verts_template", model_data["verts_template"].float())
        self.register_buffer("posedirs", model_data["posedirs"].float())

        shapedirs = model_data["shapedirs"].float()
        if fix_left_shapedirs and hand_type == "left":
            shapedirs = shapedirs.clone()
            shapedirs[:, 0, :] = shapedirs[:, 0, :] * -1
        self.register_buffer("shapedirs", shapedirs)

    def _setup_fingertips(self, finger_tips_mode: str) -> None:
        """Select fingertip vertex indices according to *finger_tips_mode*.

        For ``'center'`` each fingertip is represented by 8 nearby vertices;
        for ``'manopth'`` / ``'smplx'`` a single vertex per finger is used.
        """
        if finger_tips_mode == "manopth":
            # Following: https://github.com/hassony2/manopth/blob/master/manopth/manolayer.py
            tip_vertices = {
                "thumb": 745,
                "index": 317,
                "middle": 444,
                "ring": 556,
                "pinky": 673,
            }
        elif finger_tips_mode == "smplx":  # smplx
            # Following official smplx package vertex_joint_selector.py
            tip_vertices = {
                "thumb": 744,
                "index": 320,
                "middle": 443,
                "ring": 554,
                "pinky": 671,
            }
        elif finger_tips_mode == "center":
            # Use the mean of several vertices near fingertips, better for pixel sampling
            # fmt: off
            tip_vertices = {
                'thumb':  [722, 725, 728, 735, 737, 752, 762, 765],
                'index':  [307, 312, 318, 324, 329, 339, 349, 352],
                'middle': [418, 424, 428, 437, 439, 451, 461, 466],
                'ring':   [529, 535, 539, 545, 550, 562, 572, 575],
                'pinky':  [646, 652, 656, 662, 667, 679, 689, 692],
            }
            # fmt: on

        else:
            raise ValueError(f"Invalid finger_tips_mode: {finger_tips_mode}")

        self.register_buffer(
            "fingertip_vertex_idx",
            torch.tensor(list(tip_vertices.values()), dtype=torch.long),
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

        vertices, joints = self._linear_blend_skinning(pose_matrices, shape)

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

        fingertip_joints = fingertip_joints + trans.reshape(-1, 1, 3)
        joints = joints + trans.reshape(-1, 1, 3)

        if self.fingertip_vertex_idx.ndim == 2:
            fingertip_joints = fingertip_joints.reshape(batch_size, 5, -1, 3).mean(
                dim=-2
            )

        joints_with_tips = torch.cat([joints, fingertip_joints], dim=1)
        return joints_with_tips[:, self.joint_reorder_idx, :]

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


class RotMatrixManolayer(ManoBasic):
    """MANO layer that accepts rotation matrices directly.

    Delegates to :class:`ManoBasic.forward` without any format conversion.
    Optionally validates rotation-matrix orthogonality via
    :meth:`_validate_rotation_matrix`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotMatrixManolayer"

    def forward(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with rotation-matrix inputs. See :meth:`ManoBasic.forward`."""
        return super().forward(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def _validate_rotation_matrix(
        rotation_matrix: Tensor, tensor_name: str, tolerance: float = 1e-4
    ) -> None:
        """Verify that matrices are valid rotations: ``R @ Rᵀ = I`` and ``det(R) = 1``.

        Parameters
        ----------
        rotation_matrix : Tensor
            Rotation matrices of any leading batch shape with trailing ``(3, 3)``.
        tensor_name : str
            Name used in error messages.
        tolerance : float
            Maximum allowed absolute deviation from identity / unit determinant.

        Raises
        ------
        ValueError
            If orthogonality or determinant constraints are violated.
        """
        R = rotation_matrix.reshape(-1, 3, 3)

        should_be_identity = torch.bmm(R, R.transpose(-2, -1))
        identity = (
            torch.eye(3, device=R.device, dtype=R.dtype)
            .unsqueeze(0)
            .expand_as(should_be_identity)
        )

        orthogonality_error = torch.abs(should_be_identity - identity).max()
        if orthogonality_error > tolerance:
            raise ValueError(
                f"{tensor_name} matrices are not orthogonal. "
                f"Max error: {orthogonality_error:.6f}, tolerance: {tolerance}"
            )

        det = torch.det(R)
        det_error = torch.abs(det - 1.0).max()
        if det_error > tolerance:
            raise ValueError(
                f"{tensor_name} matrices have invalid determinants. "
                f"Max error: {det_error:.6f}, tolerance: {tolerance}"
            )


class RotVectorManolayer(ManoBasic):
    """MANO layer that accepts axis-angle rotation vectors.

    Internally converts rotation vectors to matrices via Rodrigues' formula
    before calling :class:`ManoBasic.forward`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotVectorManolayer"

    def forward(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with axis-angle inputs. See :meth:`ManoBasic.forward`."""
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )

        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_rvc: Tensor,
        finger_rvc: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Joints-only forward with axis-angle inputs. See :meth:`ManoBasic.forward_joints`."""
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )

        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def batch_rodrigues(rotation_vector: Tensor) -> Tensor:
        """Convert axis-angle vectors to rotation matrices via Rodrigues' formula.

        Implements ``R = I + sin(θ) K + (1 − cos(θ)) K²`` where ``K`` is the
        skew-symmetric matrix of the unit rotation axis.

        Parameters
        ----------
        rotation_vector : Tensor
            Axis-angle vectors. Shape ``(N, 3)``.

        Returns
        -------
        Tensor
            Rotation matrices. Shape ``(N, 3, 3)``.
        """
        batch_size = rotation_vector.shape[0]
        device, dtype = rotation_vector.device, rotation_vector.dtype

        angle = torch.norm(rotation_vector + 1e-8, dim=1, keepdim=True)
        axis = rotation_vector / (angle + 1e-8)

        cos_angle = torch.cos(angle).unsqueeze(-1)
        sin_angle = torch.sin(angle).unsqueeze(-1)

        rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
        zeros = torch.zeros_like(rx)

        K = torch.stack(
            [
                torch.stack([zeros, -rz, ry], dim=1),
                torch.stack([rz, zeros, -rx], dim=1),
                torch.stack([-ry, rx, zeros], dim=1),
            ],
            dim=1,
        )

        identity = (
            torch.eye(3, dtype=dtype, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        rotation_matrix = (
            identity + sin_angle * K + (1 - cos_angle) * torch.bmm(K, K)
        )

        return rotation_matrix


class RotQuaternionManolayer(ManoBasic):
    """MANO layer that accepts quaternion inputs ``(w, x, y, z)``.

    Converts quaternions to rotation matrices before calling
    :class:`ManoBasic.forward`.

    See Also
    --------
    ManoBasic : for full parameter documentation and forward-pass details.
    """

    def __init__(self, model_path: str, hand_type: str, **kwargs) -> None:
        super().__init__(model_path, hand_type, **kwargs)

    def name(self) -> str:
        return "RotQuaternionManolayer"

    def forward(  # type: ignore[override]
        self,
        global_quat: Tensor,
        finger_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass with quaternion inputs. See :meth:`ManoBasic.forward`."""
        global_rmt = self.quat2rmt(global_quat.reshape(-1, 4)).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat.reshape(-1, 4)).reshape(-1, 15, 3, 3)

        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_quat: Tensor,
        finger_quat: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> Tensor:
        """Joints-only forward with quaternion inputs. See :meth:`ManoBasic.forward_joints`."""
        global_rmt = self.quat2rmt(global_quat.reshape(-1, 4)).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat.reshape(-1, 4)).reshape(-1, 15, 3, 3)

        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def quat2rmt(quat: Tensor) -> Tensor:
        """Convert quaternions ``(w, x, y, z)`` to rotation matrices.

        Parameters
        ----------
        quat : Tensor
            Quaternions with leading batch dimensions. Trailing shape ``(4,)``.

        Returns
        -------
        Tensor
            Rotation matrices. Trailing shape ``(3, 3)``.
        """
        r, i, j, k = torch.unbind(quat, -1)
        two_s = 2.0 / (quat * quat).sum(-1)

        o = torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
                two_s * (i * j + k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1 - two_s * (i * i + j * j),
            ),
            -1,
        )
        return o.reshape(quat.shape[:-1] + (3, 3))


class ManoPcaLayer(torch.nn.Module):
    """PCA compression / reconstruction for MANO 45D finger pose vectors.

    Provides bidirectional mapping between full 45D rotation vectors
    (15 finger joints × 3, excluding the root joint) and truncated PCA
    coefficient vectors.

    Parameters
    ----------
    model_path : str
        Directory containing ``MANO_RIGHT.pkl`` and ``MANO_LEFT.pkl``.

    Raises
    ------
    FileNotFoundError
        If either MANO ``.pkl`` file is missing.

    Attributes
    ----------
    r_pca_mat : Tensor
        Right-hand PCA components. Shape ``(45, 45)``.
    l_pca_mat : Tensor
        Left-hand PCA components. Shape ``(45, 45)``.

    Examples
    --------
    >>> pca = ManoPcaLayer(model_path='checkpoints/mano_models/')
    >>> coeffs = pca.rotvec2pca(rotvec_45d, 'right', n_components=6)
    >>> recon = pca.pca2rotvec(coeffs, 'right')
    """

    r_pca_mat: Tensor
    l_pca_mat: Tensor
    r_pca_mat_proj: Tensor
    l_pca_mat_proj: Tensor

    def __init__(self, model_path: str = "mano", **kwargs) -> None:
        """Load PCA components from both MANO ``.pkl`` files.

        Raises
        ------
        FileNotFoundError
            If ``MANO_RIGHT.pkl`` or ``MANO_LEFT.pkl`` is missing.
        """
        super().__init__()

        right_model_path = osp.join(model_path, "MANO_RIGHT.pkl")
        left_model_path = osp.join(model_path, "MANO_LEFT.pkl")

        if not osp.exists(right_model_path) or not osp.exists(left_model_path):
            raise FileNotFoundError(f"MANO model files not found in: {model_path}")

        with open(right_model_path, "rb") as f:
            r_model = pickle.load(f)
        with open(left_model_path, "rb") as f:
            l_model = pickle.load(f)

        r_pca_components = r_model["hands_pca_components"].float()
        l_pca_components = l_model["hands_pca_components"].float()

        self.register_buffer("r_pca_mat", r_pca_components)
        self.register_buffer("l_pca_mat", l_pca_components)
        self.register_buffer("r_pca_mat_proj", r_pca_components.inverse())
        self.register_buffer("l_pca_mat_proj", l_pca_components.inverse())

    def rotvec2pca(
        self, rotation_vector: Tensor, hand_type: str, n_components: int
    ) -> Tensor:
        """Project 45D rotation vectors to truncated PCA coefficients.

        Parameters
        ----------
        rotation_vector : Tensor
            Full finger rotation vectors. Shape ``(N, 45)``.
        hand_type : str
            ``'right'`` or ``'left'``.
        n_components : int
            Number of PCA components to keep (1–45).

        Returns
        -------
        Tensor
            Truncated PCA coefficients. Shape ``(N, n_components)``.

        Raises
        ------
        ValueError
            If ``n_components`` exceeds 45, ``hand_type`` is invalid, or the
            input does not have 45 features.
        """
        if n_components > 45:
            raise ValueError(f"n_components ({n_components}) cannot exceed 45")
        if hand_type not in ["right", "left"]:
            raise ValueError(f"Invalid hand_type: {hand_type}")
        if rotation_vector.shape[1] != 45:
            raise ValueError(
                f"Expected rotation_vector shape [N, 45], got {rotation_vector.shape}"
            )

        pca_proj_matrix = (
            self.r_pca_mat_proj[:, :n_components]
            if hand_type == "right"
            else self.l_pca_mat_proj[:, :n_components]
        )

        return torch.matmul(rotation_vector, pca_proj_matrix)

    def pca2rotvec(self, pca_coefficients: Tensor, hand_type: str) -> Tensor:
        """Reconstruct 45D rotation vectors from PCA coefficients.

        Parameters
        ----------
        pca_coefficients : Tensor
            Truncated PCA coefficients. Shape ``(N, n_components)`` where
            ``1 ≤ n_components ≤ 45``.
        hand_type : str
            ``'right'`` or ``'left'``.

        Returns
        -------
        Tensor
            Reconstructed rotation vectors. Shape ``(N, 45)``.

        Raises
        ------
        ValueError
            If ``n_components`` exceeds 45 or ``hand_type`` is invalid.
        """
        if hand_type not in ["right", "left"]:
            raise ValueError(f"Invalid hand_type: {hand_type}")

        n_components = pca_coefficients.shape[1]
        if n_components > 45:
            raise ValueError(f"n_components ({n_components}) cannot exceed 45")

        pca_matrix = (
            self.r_pca_mat[:n_components, :]
            if hand_type == "right"
            else self.l_pca_mat[:n_components, :]
        )

        return torch.matmul(pca_coefficients, pca_matrix)


def convert_finger_order(
    inputs: ndarray | Tensor, conversion_type: str, dim: int = 1
) -> ndarray | Tensor:
    """Reorder a finger dimension between SMPL-X canonical and natural ordering.

    SMPL-X canonical: ``[index, middle, pinky, ring, thumb]``
    Natural order:    ``[thumb, index, middle, ring, pinky]``

    Parameters
    ----------
    inputs : ndarray or Tensor
        Array / tensor with a finger dimension of size 5.
    conversion_type : str
        ``'mano2nature'`` or ``'nature2mano'``.
    dim : int
        Axis along which to reorder (default 1).

    Returns
    -------
    ndarray or Tensor
        Same type and shape as *inputs*, with the finger axis reordered.

    Raises
    ------
    ValueError
        If ``conversion_type`` is invalid or the target dimension is not size 5.
    """
    if conversion_type not in ["mano2nature", "nature2mano"]:
        raise ValueError(
            f"Invalid conversion_type: {conversion_type}. Must be 'mano2nature' or 'nature2mano'"
        )

    if dim < 0:
        dim = len(inputs.shape) + dim

    if inputs.shape[dim] != 5:
        raise ValueError(
            f"Expected 5 fingers in dimension {dim}, got {inputs.shape[dim]}"
        )

    if conversion_type == "mano2nature":
        reorder_indices = [4, 0, 1, 3, 2]
    else:
        reorder_indices = [1, 2, 4, 3, 0]

    indexing: list = [slice(None)] * len(inputs.shape)
    indexing[dim] = reorder_indices

    return inputs[tuple(indexing)]


def flip_mano_pose(pose: Tensor | ndarray, representation: str) -> Tensor | ndarray:
    """Mirror a hand pose across the YZ-plane to convert between left and right.

    Applies the conjugate transformation ``R' = S @ R @ S`` where
    ``S = diag(1, −1, −1)``.  The operation is an involution: applying it
    twice recovers the original pose.

    Parameters
    ----------
    pose : Tensor or ndarray
        Hand pose in the specified representation.
    representation : str
        ``'rvc'`` (axis-angle), ``'rmt'`` (rotation matrix), or
        ``'quat'`` (quaternion).

    Returns
    -------
    Tensor or ndarray
        Flipped pose; same type, dtype, device, and shape as input.

    Raises
    ------
    ValueError
        If ``representation`` is unsupported or the trailing shape does not
        match the expected dimension for the chosen representation.
    TypeError
        If *pose* is neither a :class:`torch.Tensor` nor a :class:`numpy.ndarray`.

    Notes
    -----
    Per-element flip rules:

    - **rvc**: ``[rx, ry, rz] → [rx, −ry, −rz]``
    - **rmt**: ``R → S @ R @ S``
    - **quat**: ``[w, x, y, z] → [w, x, −y, −z]``
    """
    if representation not in {"rvc", "rmt", "quat"}:
        raise ValueError(
            f"Invalid representation: '{representation}'. "
            "Expected one of ['rvc', 'rmt', 'quat']"
        )

    is_torch = isinstance(pose, Tensor)
    is_numpy = isinstance(pose, np.ndarray)

    if not (is_torch or is_numpy):
        raise TypeError(
            f"Expected torch.Tensor or numpy.ndarray, got {type(pose).__name__}"
        )

    if representation == "rvc":
        if pose.shape[-1] != 3:
            raise ValueError(
                f"Axis-angle representation requires shape [..., 3], got {pose.shape}"
            )
        if is_torch:
            flip_mask = pose.new_tensor([1.0, -1.0, -1.0])
        else:
            flip_mask = np.array([1.0, -1.0, -1.0], dtype=pose.dtype)
        return pose * flip_mask

    elif representation == "rmt":
        if pose.shape[-2:] != (3, 3):
            raise ValueError(
                f"Rotation matrix requires shape [..., 3, 3], got {pose.shape}"
            )
        if is_torch:
            reflection = torch.diag(pose.new_tensor([1.0, -1.0, -1.0]))
        else:
            reflection = np.diag(np.array([1.0, -1.0, -1.0], dtype=pose.dtype))
        return reflection @ pose @ reflection

    else:  # quat
        if pose.shape[-1] != 4:
            raise ValueError(
                f"Quaternion representation requires shape [..., 4], got {pose.shape}"
            )
        if is_torch:
            flip_mask = pose.new_tensor([1.0, 1.0, -1.0, -1.0])
        else:
            flip_mask = np.array([1.0, 1.0, -1.0, -1.0], dtype=pose.dtype)
        return pose * flip_mask
