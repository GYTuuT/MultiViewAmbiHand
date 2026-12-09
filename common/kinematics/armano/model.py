"""Decode the arm-extended right MANO mesh and joints from rotation matrices.

The ARMANO asset appends 144 vertices and four forearm joints to the MANO
hand. The first 778 vertices retain the MANO template indices.
"""

import os.path as osp
import pickle

import torch
import torch.nn.functional as F
from torch import Tensor

from ..mano.topology import resolve_fingertip_vertices
from .subdivision import subdivide_mesh, subdivide_uv

__all__ = ["ArmanoBasic"]


class ArmanoBasic(torch.nn.Module):
    """Base ARMANO layer implementing LBS with the natural 25-joint output.

    The kinematic tree is the official MANO order (root wrist, chains
    ``index 1-3``, ``middle 4-6``, ``pinky 7-9``, ``ring 10-12``,
    ``thumb 13-15``) extended with the forearm chain ``0 -> 16 -> 17 -> 18 -> 19``.
    Arm joints carry no pose blend shapes; their rotations are rigid forward
    kinematics only.  Output joints are re-indexed to the natural order
    ``wrist, thumb, index, middle, ring, pinky`` (identical semantics to
    :class:`common.kinematics.mano.ManoBasic` for joints 0-20) followed by the
    four arm joints 21-24 from wrist toward the elbow.

    Fingertips are fixed to the ``manopth`` right-hand vertices; the five arm
    joints never receive fingertip regression.

    When ``set_root_as_origin`` is ``True`` (default), vertices and joints are
    expressed relative to the wrist root, preserving the composition identity
    ``Rg @ layer(Rr, Rl) + Tg == layer(Rg @ Rr, Rl, Tg)``.

    Parameters
    ----------
    model_path : str
        Directory containing ``ARMANO_RIGHT.pkl`` and ``ARMANO_UV.pkl``.
    mesh_interp_times : int
        Number of edge-midpoint subdivisions applied to the mesh template and
        the UV atlas.  Each pass splits every triangle into four; interpolated
        ``shapedirs`` / ``posedirs`` / ``lbs_weights`` rows stay linear and the
        mesh template additionally undergoes Taubin smoothing, so subdivided
        geometry deviates slightly from the un-subdivided model.
    set_root_as_origin : bool
        Centre the coordinate system at the wrist root joint.

    Raises
    ------
    FileNotFoundError
        If ``ARMANO_RIGHT.pkl`` or ``ARMANO_UV.pkl`` is missing.

    Attributes
    ----------
    faces : Tensor
        Triangle face indices. Shape ``(1840, 3)`` before subdivision.
    verts_template : Tensor
        Rest-pose mesh template. Shape ``(922, 3)`` before subdivision.
    shapedirs : Tensor
        Shape blend basis. Shape ``(922, 3, 10)``.
    posedirs : Tensor
        Pose blend basis covering the 19 non-root joints. Shape ``(171, 2766)``.
    J_regressor : Tensor
        Joint regression restricted to the original template vertices.
        Shape ``(20, 922)``.
    parent_idx : Tensor
        Parent joint index per joint. Shape ``(20,)``.
    lbs_weights : Tensor
        Per-vertex LBS skinning weights. Shape ``(922, 20)``.
    verts_uv : Tensor
        UV atlas vertex coordinates. Shape ``(1105, 2)`` before subdivision.
    faces_uv : Tensor
        UV atlas face indices, one row per mesh face. Shape ``(1840, 3)``.
    fingertip_vertex_idx : Tensor
        ``manopth`` right-hand fingertip vertices in thumb-to-pinky order.
    joint_reorder_idx : Tensor
        Kintree-to-natural joint permutation for the 25 output joints.
    arm_node_count : int
        Number of forearm joints sharing the wrist twist (4).

    Examples
    --------
    >>> layer = ArmanoBasic(model_path=str(PATH_MNG.armano_model_dir))
    >>> verts, joints = layer(global_rmt, limb_rmt, shape)
    """

    # Type annotations for registered buffers
    faces: Tensor
    verts_template: Tensor
    shapedirs: Tensor
    posedirs: Tensor
    J_regressor: Tensor
    parent_idx: Tensor
    lbs_weights: Tensor
    verts_uv: Tensor
    faces_uv: Tensor
    fingertip_vertex_idx: Tensor
    joint_reorder_idx: Tensor

    def __init__(
        self,
        model_path: str = "checkpoints/armano_models",
        mesh_interp_times: int = 0,
        set_root_as_origin: bool = True,
        **kwargs,
    ) -> None:
        # See class docstring for parameter descriptions.
        super().__init__()

        self.set_root_as_origin = set_root_as_origin

        model_path_full = osp.join(model_path, "ARMANO_RIGHT.pkl")
        if not osp.exists(model_path_full):
            raise FileNotFoundError(f"ARMANO model not found at: {model_path_full}")
        with open(model_path_full, "rb") as f:
            model_data = pickle.load(f)

        self._register_model_buffers(model_data)
        self._register_uv_buffers(model_path)
        self._setup_fingertips()
        self._setup_joint_reorder()

        self.arm_node_count = self.J_regressor.shape[0] - 16
        # Joint regression stays restricted to the pre-subdivision template
        # vertices; subdivision appends rows to every per-vertex buffer except
        # J_regressor.
        self.template_vert_count = self.verts_template.shape[0]

        for _ in range(mesh_interp_times):
            self._subdivide_mesh_by_edge_midpoints()
            self._subdivide_uv_by_edge_midpoints()

    def _register_model_buffers(self, model_data: dict) -> None:
        """Register raw ARMANO model tensors as non-trainable buffers."""
        self.register_buffer(
            "verts_template", model_data["armano_verts_template"].float()
        )
        self.register_buffer("faces", model_data["armano_faces"].long())
        self.register_buffer("shapedirs", model_data["armano_shapedirs"].float())
        self.register_buffer("posedirs", model_data["armano_posedirs"].float())
        self.register_buffer(
            "J_regressor", model_data["armano_J_regressor"].float().contiguous()
        )
        self.register_buffer("parent_idx", model_data["armano_kintree"].long())
        self.register_buffer("lbs_weights", model_data["armano_lbs_weights"].float())

    def _register_uv_buffers(self, model_path: str) -> None:
        """Register the texture UV atlas from ``ARMANO_UV.pkl``."""
        uv_path = osp.join(model_path, "ARMANO_UV.pkl")
        if not osp.exists(uv_path):
            raise FileNotFoundError(f"ARMANO UV atlas not found at: {uv_path}")
        with open(uv_path, "rb") as f:
            armano_uvs = pickle.load(f)

        self.register_buffer("verts_uv", armano_uvs["verts_uv"].float())
        self.register_buffer("faces_uv", armano_uvs["faces_uv"].long())

    def _setup_fingertips(self) -> None:
        """Register the fixed ``manopth`` right-hand fingertip vertices."""
        tip_vertices = resolve_fingertip_vertices("manopth", "right")
        self.register_buffer(
            "fingertip_vertex_idx", torch.tensor(tip_vertices, dtype=torch.long)
        )

    def _setup_joint_reorder(self) -> None:
        """Register the kintree-to-natural permutation for 25 output joints."""
        # fmt: off
        self.register_buffer('joint_reorder_idx', torch.tensor([
            0,                                   # wrist
            13, 14, 15, 20,                      # thumb
             1,  2,  3, 21,                      # index
             4,  5,  6, 22,                      # middle
            10, 11, 12, 23,                      # ring
             7,  8,  9, 24,                      # pinky
            16, 17, 18, 19                       # forearm chain, wrist -> elbow
        ], dtype=torch.long))
        # fmt: on
        # Parent order for the FK accumulation; kintree entries always
        # reference a lower joint index, so the plain list avoids per-step
        # device synchronisation.
        self._parents = self.parent_idx.tolist()

    def name(self) -> str:
        """Return the human-readable layer name used in logging / registries."""
        return "ArmanoBasic"

    def forward(
        self,
        global_rmt: Tensor,
        limb_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run the full ARMANO forward pass.

        Pipeline: shape blending → joint regression → root centring → pose
        blending → forward kinematics → LBS → fingertip append → natural-order
        reindex.

        Parameters
        ----------
        global_rmt : Tensor
            Global wrist rotation matrix. Shape ``(B, 1, 3, 3)``.
        limb_rmt : Tensor
            Rotation matrices for the 15 finger joints followed by the 4 arm
            joints, in kintree order. Shape ``(B, 19, 3, 3)``.
        shape : Tensor
            Shape parameters (betas). Shape ``(B, 10)``.
        trans : Tensor or None
            Global translation applied after LBS. Shape ``(B, 3)``.
            Defaults to zero when ``None``.

        Returns
        -------
        verts : Tensor
            Mesh vertices. Shape ``(B, V, 3)`` with ``V = 922`` plus
            subdivision rows.
        joints : Tensor
            Joint positions in the natural 25-joint order. Shape ``(B, 25, 3)``.

        Raises
        ------
        ValueError
            If any input tensor has an unexpected shape or contains NaN/Inf.
        """
        pose_matrices, shape, trans = self._prepare_forward_inputs(
            global_rmt, limb_rmt, shape, trans
        )

        vertices, joints = self._linear_blend_skinning(pose_matrices, shape)

        vertices = vertices + trans.reshape(-1, 1, 3)
        joints = joints + trans.reshape(-1, 1, 3)

        # Append fingertip joints and reorder kintree → natural order.
        fingertip_joints = vertices[:, self.fingertip_vertex_idx, :]  # (B, 5, 3)
        joints_with_tips = torch.cat([joints, fingertip_joints], dim=1)  # (B, 25, 3)
        joints_reordered = joints_with_tips[:, self.joint_reorder_idx, :]

        return vertices, joints_reordered

    def _prepare_forward_inputs(
        self,
        global_rmt: Tensor,
        limb_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Validate inputs, allocate default translation, and move to buffer device."""
        batch_size = max(global_rmt.shape[0], limb_rmt.shape[0], shape.shape[0])

        if global_rmt.shape[1:] != (1, 3, 3):
            raise ValueError(
                f"Expected global_rmt shape (B, 1, 3, 3), got {global_rmt.shape}"
            )
        if limb_rmt.shape[1:] != (19, 3, 3):
            raise ValueError(
                f"Expected limb_rmt shape (B, 19, 3, 3), got {limb_rmt.shape}"
            )
        if shape.shape[1:] != (10,):
            raise ValueError(f"Expected shape (B, 10), got {shape.shape}")
        if trans is not None and trans.shape[1:] != (3,):
            raise ValueError(f"Expected trans shape (B, 3), got {trans.shape}")

        self._validate_tensor_values(global_rmt, "global_rmt")
        self._validate_tensor_values(limb_rmt, "limb_rmt")
        self._validate_tensor_values(shape, "shape")
        if trans is not None:
            self._validate_tensor_values(trans, "trans")

        device = self.verts_template.device
        dtype = self.verts_template.dtype
        global_rmt = global_rmt.to(device=device, dtype=dtype)
        limb_rmt = limb_rmt.to(device=device, dtype=dtype)
        shape = shape.to(device=device, dtype=dtype)

        if trans is None:
            trans = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        else:
            trans = trans.to(device=device, dtype=dtype)

        pose_matrices = torch.cat([global_rmt, limb_rmt], dim=1)  # (B, 20, 3, 3)
        return pose_matrices, shape, trans

    def _linear_blend_skinning(
        self, pose: Tensor, shape: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Full LBS pipeline: shape blend → joint regression → root centring → pose blend → FK → LBS.

        Parameters
        ----------
        pose : Tensor
            Per-joint rotation matrices (root + 19 limb joints).
            Shape ``(B, 20, 3, 3)``.
        shape : Tensor
            Beta parameters. Shape ``(B, 10)``.

        Returns
        -------
        vertices : Tensor
            Skinned mesh vertices. Shape ``(B, V, 3)``.
        joints : Tensor
            Transformed joint positions before fingertip append.
            Shape ``(B, 20, 3)``.
        """
        batch_size = max(shape.shape[0], pose.shape[0])
        device, dtype = shape.device, shape.dtype

        identity = torch.eye(3, dtype=dtype, device=device).reshape(1, 1, 3, 3)

        # 1. Shape deformation
        vertices = self.verts_template.unsqueeze(0) + torch.einsum(
            "bl,vkl->bvk", shape, self.shapedirs
        )

        # 2. Joint regression (template vertices only; subdivision rows are
        #    excluded because J_regressor is not extended).
        joints = torch.einsum(
            "jv,bvk->bjk", self.J_regressor, vertices[:, : self.template_vert_count]
        )

        # 3. Root centring (preserves gradient flow)
        if self.set_root_as_origin:
            root_joint = joints[:, :1, :]
            vertices = vertices - root_joint
            joints = joints - root_joint

        # 4. Pose-dependent deformation (19 non-root joints; arm rows are zero)
        limb_rotations = pose[:, 1:, ...]
        pose_feature = (limb_rotations - identity).reshape(batch_size, -1)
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
        joints_rel[:, 1:] = joints_rel[:, 1:] - joints[:, self.parent_idx[1:]]
        return joints_rel

    def _compute_transformation_chain(
        self, pose: Tensor, joints_rel: Tensor
    ) -> Tensor:
        """Build 4×4 rigid transforms and chain them along the kinematic tree.

        The ARMANO tree mixes five three-joint finger chains with one
        four-joint forearm chain, so the accumulation walks the general
        parent order instead of a fixed finger level plan.

        Returns
        -------
        Tensor
            Accumulated homogeneous transforms. Shape ``(B, 20, 4, 4)``;
            translation columns hold the posed joint positions.
        """
        batch_size, num_joints = pose.shape[0], pose.shape[1]

        transform_matrices = self._create_transform_matrices(
            pose.reshape(-1, 3, 3), joints_rel.reshape(-1, 3, 1)
        ).reshape(-1, num_joints, 4, 4)

        global_transforms = [transform_matrices[:, 0]]
        for joint in range(1, num_joints):
            parent_tf = global_transforms[self._parents[joint]]
            global_transforms.append(parent_tf @ transform_matrices[:, joint])

        return torch.stack(global_transforms, dim=1)

    def _apply_lbs_weights(
        self, vertices: Tensor, transforms: Tensor, joints: Tensor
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

        lbs_weights = self.lbs_weights.unsqueeze(0).repeat(batch_size, 1, 1)
        blended_transforms = torch.matmul(
            lbs_weights, transforms_copy.reshape(batch_size, transforms.shape[1], 16)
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

    def _subdivide_mesh_by_edge_midpoints(self) -> None:
        verts_template, faces, shapedirs, posedirs, lbs_weights = subdivide_mesh(
            self.verts_template,
            self.faces,
            self.shapedirs,
            self.posedirs,
            self.lbs_weights,
        )
        self.register_buffer("verts_template", verts_template)
        self.register_buffer("faces", faces)
        self.register_buffer("shapedirs", shapedirs)
        self.register_buffer("posedirs", posedirs)
        self.register_buffer("lbs_weights", lbs_weights)

    def _subdivide_uv_by_edge_midpoints(self) -> None:
        verts_uv, faces_uv = subdivide_uv(self.verts_uv, self.faces_uv)
        self.register_buffer("verts_uv", verts_uv)
        self.register_buffer("faces_uv", faces_uv)

    @staticmethod
    def _create_transform_matrices(rotation: Tensor, translation: Tensor) -> Tensor:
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
