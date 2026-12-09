"""Decode the 24-joint SMPL body model from rotation matrices."""

import os.path as osp
import pickle
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["SmplBasic"]


class SmplBasic(torch.nn.Module):
    """Base SMPL layer implementing Linear Blend Skinning for 24-joint body model.

    Supports general kinematic tree traversal, gradient-friendly forward pass,
    optional LSP 14-joint regressor, and root scale factor. SMPL topology:
    6890 vertices and 24 joints (23 non-root for pose-corrective blend shapes).

    Attributes
    ----------
    faces : Tensor
        Mesh face indices, shape=(13776, 3)
    J_regressor : Tensor
        Joint regressor from vertices to 24 joints, shape=(24, 6890)
    joint_regressor_lsp : Tensor
        Optional LSP 14-joint regressor, shape=(14, 6890) or (0, 6890)
    kintree_table : Tensor
        Kinematic tree parent/child ids, shape=(2, 24)
    lbs_weights : Tensor
        Linear blend skinning weights, shape=(6890, 24)
    parent_idx : Tensor
        Parent joint index for each joint, shape=(24,)
    verts_template : Tensor
        Template mesh vertices in T-pose, shape=(6890, 3)
    posedirs : Tensor
        Pose-dependent blend shapes (flattened for matmul), shape=(207, 20670)
    shapedirs : Tensor
        Shape blend shapes, shape=(6890, 3, 10)
    """

    # Type annotations for registered buffers
    faces: Tensor
    J_regressor: Tensor
    joint_regressor_lsp: Tensor
    kintree_table: Tensor
    lbs_weights: Tensor
    parent_idx: Tensor
    verts_template: Tensor
    posedirs: Tensor
    shapedirs: Tensor

    def __init__(
        self,
        model_path: str = "smpl",
        model_name: str = "SMPL_NEUTRAL.pkl",
        **kwargs,
    ) -> None:
        """Initialize SmplBasic from a pickled SMPL model file.

        Parameters
        ----------
        model_path : str
            Directory containing SMPL model files. Default: 'smpl'.
        model_name : str, optional
            SMPL model filename within model_path. Default: 'SMPL_NEUTRAL.pkl'.

        Raises
        ------
        FileNotFoundError
            If the model file at ``model_path / model_name`` does not exist.
        """
        super().__init__()

        warnings.warn("SmplBasic has not been tested.")

        # Load SMPL model data
        model_path_full = osp.join(model_path, model_name)

        if not osp.exists(model_path_full):
            raise FileNotFoundError(f"SMPL model not found at: {model_path_full}")

        with open(model_path_full, "rb") as f:
            model_data = pickle.load(f, encoding="latin1")

        # Register model parameters as buffers (non-trainable)
        self._register_model_buffers(model_data)

        # Setup LSP joint regressor (loaded if available)
        self._setup_lsp_regressor(model_path)

        # Build parent-index mapping from kinematic tree
        self._setup_parent_indices()

    def _register_model_buffers(self, model_data: dict) -> None:
        """Register SMPL model parameters as non-trainable buffers."""
        # Joint regressor: sparse matrix to dense
        j_regressor = model_data["J_regressor"]
        if hasattr(j_regressor, "todense"):
            j_regressor = np.array(j_regressor.todense(), dtype=np.float32)
        else:
            j_regressor = np.array(j_regressor, dtype=np.float32)

        self.register_buffer("J_regressor", torch.from_numpy(j_regressor).float())
        self.register_buffer(
            "kintree_table",
            torch.from_numpy(np.array(model_data["kintree_table"])).long(),
        )
        self.register_buffer(
            "lbs_weights", torch.from_numpy(np.array(model_data["weights"])).float()
        )
        self.register_buffer(
            "verts_template",
            torch.from_numpy(np.array(model_data["v_template"])).float(),
        )
        self.register_buffer(
            "shapedirs", torch.from_numpy(np.array(model_data["shapedirs"])).float()
        )
        self.register_buffer(
            "faces",
            torch.from_numpy(np.array(model_data["f"], dtype=np.int64)).long(),
        )

        # posedirs may be stored as (V,3,P) or (V*3,P); normalize to (P, V*3)
        posedirs = torch.from_numpy(np.array(model_data["posedirs"])).float()
        posedirs = self._normalize_posedirs(posedirs)
        self.register_buffer("posedirs", posedirs)

    def _normalize_posedirs(self, posedirs: Tensor) -> Tensor:
        """Flatten posedirs to (P, V*3) for efficient single matmul."""
        num_verts = self.verts_template.shape[0]

        if posedirs.ndim == 2:
            posedirs = posedirs.reshape(num_verts, 3, -1)  # (V*3, P) -> (V, 3, P)
        elif posedirs.ndim != 3:
            raise ValueError(
                f"Invalid posedirs ndim: {posedirs.ndim}, expected 2 or 3"
            )

        if posedirs.shape[:2] != self.verts_template.shape:
            raise ValueError(
                f"posedirs shape mismatch. Expected ({num_verts}, 3, P), "
                f"got {tuple(posedirs.shape)}"
            )

        # (V, 3, P) -> (V*3, P) -> (P, V*3)
        return posedirs.reshape(-1, posedirs.shape[-1]).transpose(0, 1).contiguous()

    def _setup_lsp_regressor(self, model_path: str) -> None:
        """Load optional LSP 14-joint regressor from npy file."""
        lsp_path = osp.join(model_path, "J_regressor_lsp.npy")

        if osp.exists(lsp_path):
            regressor = torch.from_numpy(np.load(lsp_path)).float()
            if regressor.ndim != 2:
                raise ValueError(
                    f"Invalid LSP regressor shape: {tuple(regressor.shape)}"
                )
        else:
            # Placeholder for consistent device/dtype handling when LSP file is absent
            regressor = torch.empty(
                0, self.verts_template.shape[0], dtype=self.verts_template.dtype
            )

        self.register_buffer("joint_regressor_lsp", regressor)

    def _setup_parent_indices(self) -> None:
        """Build parent-index mapping from kinematic tree table."""
        kintree = self.kintree_table
        if kintree.shape[0] != 2:
            raise ValueError(f"Invalid kintree_table shape: {tuple(kintree.shape)}")

        id_to_col = {int(kintree[1, i].item()): i for i in range(kintree.shape[1])}

        parent_idx: list[int] = [0]
        for i in range(1, kintree.shape[1]):
            parent_id = int(kintree[0, i].item())
            if parent_id not in id_to_col:
                raise ValueError(
                    f"Parent joint id {parent_id} not found in kintree_table"
                )
            parent_idx.append(id_to_col[parent_id])

        self.register_buffer(
            "parent_idx", torch.tensor(parent_idx, dtype=torch.long)
        )

    def name(self) -> str:
        """Return the layer name identifier.

        Returns
        -------
        str
            Layer name string.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return "SmplBasic"

    def forward(
        self,
        global_rmt: Tensor,
        body_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
        scale: Tensor | None = None,
        return_lsp: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Apply SMPL forward pass to produce skinned mesh vertices and joints.

        Parameters
        ----------
        global_rmt : Tensor
            Global rotation matrix. Shape: (B, 1, 3, 3).
        body_rmt : Tensor
            Body joint rotation matrices. Shape: (B, 23, 3, 3).
        shape : Tensor
            Shape parameters (beta). Shape: (B, 10).
        trans : Tensor, optional
            Global translation. Shape: (B, 3). Default: None (zeros).
        scale : Tensor, optional
            Root scale factor. Shape: (B,) or (B, 1). Default: None (ones).
        return_lsp : bool
            If True, return 14 LSP joints instead of 24. Default: False.

        Returns
        -------
        verts : Tensor
            Skinned mesh vertices. Shape: (B, 6890, 3).
        joints : Tensor
            Joint positions. Shape: (B, 24, 3) or (B, 14, 3) if return_lsp.

        Raises
        ------
        ValueError
            If input tensor shapes are incorrect or contain NaN/Inf values.
        """
        # Input validation - Shape checks
        batch_size = max(global_rmt.shape[0], body_rmt.shape[0], shape.shape[0])

        if global_rmt.shape[1:] != (1, 3, 3):
            raise ValueError(
                f"Expected global_rmt shape (B, 1, 3, 3), got {global_rmt.shape}"
            )
        if body_rmt.shape[1:] != (23, 3, 3):
            raise ValueError(
                f"Expected body_rmt shape (B, 23, 3, 3), got {body_rmt.shape}"
            )
        if shape.shape[1:] != (10,):
            raise ValueError(f"Expected shape (B, 10), got {shape.shape}")
        if trans is not None and trans.shape[1:] != (3,):
            raise ValueError(f"Expected trans shape (B, 3), got {trans.shape}")

        # Input validation - Numerical checks
        self._validate_tensor_values(global_rmt, "global_rmt")
        self._validate_tensor_values(body_rmt, "body_rmt")
        self._validate_tensor_values(shape, "shape")

        # Validate optional inputs
        if trans is not None:
            self._validate_tensor_values(trans, "trans")
        if scale is not None:
            self._validate_tensor_values(scale, "scale")

        # Ensure consistent device and dtype
        device = self.verts_template.device
        dtype = self.verts_template.dtype
        global_rmt = global_rmt.to(device=device, dtype=dtype)
        body_rmt = body_rmt.to(device=device, dtype=dtype)
        shape = shape.to(device=device, dtype=dtype)

        # Handle translation
        if trans is None:
            trans = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        else:
            trans = trans.to(device=device, dtype=dtype)

        # Handle root scale
        if scale is None:
            root_scale = torch.ones(batch_size, device=device, dtype=dtype)
        else:
            root_scale = scale.to(device=device, dtype=dtype).reshape(batch_size)

        pose_matrices = torch.cat(
            [global_rmt, body_rmt], dim=1
        )  # (B,1,3,3)+(B,23,3,3) -> (B,24,3,3)

        # Apply Linear Blend Skinning
        vertices, joints_24 = self._linear_blend_skinning(
            pose_matrices, shape, root_scale
        )

        vertices = vertices + trans.reshape(
            -1, 1, 3
        )  # (B, V, 3) + (B, 1, 3) -> (B, V, 3)

        # Select joint output format
        if return_lsp and self.joint_regressor_lsp.shape[0] > 0:
            joints = torch.einsum("jv,bvk->bjk", self.joint_regressor_lsp, vertices)
        else:
            joints = joints_24 + trans.reshape(-1, 1, 3)

        return vertices, joints

    def _linear_blend_skinning(
        self, pose: Tensor, shape: Tensor, root_scale: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute mesh vertices and joints via Linear Blend Skinning."""
        batch_size = max(shape.shape[0], pose.shape[0])
        num_verts = self.verts_template.shape[0]
        num_joints = self.J_regressor.shape[0]
        device, dtype = shape.device, shape.dtype

        # Identity matrix for pose feature computation
        identity = torch.eye(3, dtype=dtype, device=device).reshape(1, 1, 3, 3)

        # 1. Apply shape deformation to template vertices
        vertices = self.verts_template.unsqueeze(0) + torch.einsum(
            "bl,vkl->bvk", shape, self.shapedirs
        )
        # (V, 3) + (B, 10)@(V, 3, 10) -> (B, V, 3)

        # 2. Compute joints from deformed vertices
        joints = torch.einsum("jv,bvk->bjk", self.J_regressor, vertices)
        # (J, V)@(B, V, 3) -> (B, J, 3)

        # 3. Apply pose-dependent deformation (23 non-root joints)
        body_rotations = pose[:, 1:, :, :]  # (B, 24, 3, 3) -> (B, 23, 3, 3)
        pose_feature = (body_rotations - identity).reshape(
            batch_size, -1
        )  # (B, 23*9) = (B, 207)
        vertices = vertices + torch.matmul(pose_feature, self.posedirs).reshape(
            batch_size, num_verts, 3
        )
        # (B, 207)@(207, V*3) -> (B, V*3) -> (B, V, 3)

        # 4. Compute transformation matrices for kinematic chain
        joints_relative = self._compute_relative_joints(joints)
        transformation_matrices = self._compute_transformation_chain(
            pose, joints_relative, joints, root_scale
        )

        # 5. Apply LBS weights to transform vertices
        vertices_transformed = self._apply_lbs_weights(
            vertices, transformation_matrices
        )
        joints_transformed = transformation_matrices[
            :, :, :3, 3
        ]  # (B, 24, 4, 4) -> (B, 24, 3)

        return vertices_transformed, joints_transformed

    def _compute_relative_joints(self, joints: Tensor) -> Tensor:
        """Subtract parent joint positions to get relative offsets."""
        joints_rel = joints.clone()
        joints_rel[:, 1:] = joints[:, 1:] - joints[:, self.parent_idx[1:]]
        return joints_rel

    def _compute_transformation_chain(
        self,
        pose: Tensor,
        joints_rel: Tensor,
        joints_abs: Tensor,
        root_scale: Tensor,
    ) -> Tensor:
        """Compute 4x4 transformation matrices along the kinematic tree."""
        batch_size, num_joints = pose.shape[:2]

        # Apply root scale to global rotation
        local_pose = pose.clone()
        local_pose[:, 0] = local_pose[:, 0] * root_scale.reshape(batch_size, 1, 1)

        # Build local transformation matrices
        local_transforms = self._create_transform_matrices(
            local_pose.reshape(-1, 3, 3), joints_rel.reshape(-1, 3, 1)
        ).reshape(batch_size, num_joints, 4, 4)  # (B*J, 4, 4) -> (B, J, 4, 4)

        # Forward kinematics through kinematic tree
        global_transforms: list[Tensor] = [local_transforms[:, 0]]
        for i in range(1, num_joints):
            parent_tf = global_transforms[int(self.parent_idx[i].item())]
            current_tf = torch.matmul(parent_tf, local_transforms[:, i])
            global_transforms.append(current_tf)

        stacked = torch.stack(
            global_transforms, dim=1
        )  # list of (B, 4, 4) -> (B, J, 4, 4)

        # Convert to relative transforms (subtract rest-pose joint offsets)
        joints_homo = torch.cat(
            [joints_abs, joints_abs.new_zeros(batch_size, num_joints, 1)], dim=-1
        ).reshape(batch_size, num_joints, 4, 1)  # (B, J, 3) -> (B, J, 4, 1)

        transformed_joints = torch.matmul(
            stacked, joints_homo
        )  # (B, J, 4, 4) @ (B, J, 4, 1) -> (B, J, 4, 1)
        return stacked - self._pack(transformed_joints)

    def _apply_lbs_weights(self, vertices: Tensor, transforms: Tensor) -> Tensor:
        """Blend per-joint transforms by skinning weights and apply to vertices."""
        batch_size, num_verts = vertices.shape[0], vertices.shape[1]

        # Blend transforms: T[b, v, :, :] = sum_j w[v, j] * G[b, j, :, :]
        blended_transforms = torch.einsum(
            "vj,bjmn->bvmn", self.lbs_weights, transforms
        )
        # (V, J) @ (B, J, 4, 4) -> (B, V, 4, 4)
        blended_transforms = blended_transforms.reshape(batch_size, num_verts, 4, 4)

        # Apply blended transformation to vertices (homogeneous coordinates)
        vertices_homo = torch.cat(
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
        ).unsqueeze(-1)  # (B, V, 3) -> (B, V, 4, 1)

        vertices_transformed = torch.matmul(
            blended_transforms, vertices_homo
        )  # (B, V, 4, 4) @ (B, V, 4, 1) -> (B, V, 4, 1)
        return vertices_transformed[..., :3, 0]  # (B, V, 4, 1) -> (B, V, 3)

    @staticmethod
    def _create_transform_matrices(rotation: Tensor, translation: Tensor) -> Tensor:
        """Build 4x4 rigid-body transform from rotation and translation."""
        # Use F.pad for more efficient padding operations
        rotation_padded = F.pad(rotation, [0, 0, 0, 1])  # (N, 3, 3) -> (N, 4, 3)
        translation_padded = F.pad(
            translation, [0, 0, 0, 1], value=1
        )  # (N, 3, 1) -> (N, 4, 1)

        return torch.cat(
            [rotation_padded, translation_padded], dim=2
        )  # (N, 4, 3)+(N, 4, 1) -> (N, 4, 4)

    @staticmethod
    def _pack(x: Tensor) -> Tensor:
        """Expand (B, J, 4, 1) column vectors to (B, J, 4, 4) with zero-padded first 3 columns."""
        zeros = torch.zeros(
            x.shape[0], x.shape[1], 4, 3, dtype=x.dtype, device=x.device
        )
        return torch.cat(
            [zeros, x], dim=3
        )  # (B, J, 4, 3) + (B, J, 4, 1) -> (B, J, 4, 4)

    @staticmethod
    def _validate_tensor_values(tensor: Tensor, tensor_name: str) -> None:
        """Check tensor for NaN/Inf values with torch.compile compatibility."""
        # Data-dependent Python control flow breaks torch.compile graph;
        # use in-graph async asserts when compiling to stay compatible.
        if torch.compiler.is_compiling():
            torch._assert_async(
                ~torch.isnan(tensor).any(), f"{tensor_name} contains NaN values"
            )
            torch._assert_async(
                ~torch.isinf(tensor).any(), f"{tensor_name} contains infinite values"
            )
            return

        # Eager-mode checks with explicit exception type
        if torch.isnan(tensor).any():
            raise ValueError(f"{tensor_name} contains NaN values")
        if torch.isinf(tensor).any():
            raise ValueError(f"{tensor_name} contains infinite values")
