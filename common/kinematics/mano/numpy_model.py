"""Decode MANO meshes and joints with NumPy and prepared NPZ assets."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .topology import resolve_fingertip_vertices

__all__ = ["Mano_Rotvec_Mean_Left", "Mano_Rotvec_Mean_Right", "NumpyManoBasic"]


FloatArray = NDArray[np.float32]

# fmt: off
# MANO pose-mean rotation vectors for the right hand (48D, 16 joints × 3).
Mano_Rotvec_Mean_Right = np.array(
    [
    0.        ,  0.        ,  0.        ,  0.11167871, -0.04289218,  0.41644183,
    0.10881133,  0.06598568,  0.75622000, -0.09639297,  0.09091566,  0.18845929,
   -0.11809504, -0.05094385,  0.52958450, -0.14369841, -0.05524170,  0.70485710,
   -0.01918292,  0.09233685,  0.33791350, -0.45703298,  0.19628395,  0.62545750,
   -0.21465237,  0.06599829,  0.50689423, -0.36972436,  0.06034463,  0.07949023,
   -0.14186970,  0.08585263,  0.63552827, -0.30334160,  0.05788098,  0.63138920,
   -0.17612089,  0.13209307,  0.37335458,  0.85096430, -0.27692273,  0.09154807,
   -0.49983943, -0.02655647, -0.05288088,  0.53555920, -0.04596104,  0.27735803,
    ],
    dtype=np.float32,
)

Mano_Rotvec_Mean_Left = np.array(
    [
    0.        ,  0.        ,  0.        ,  0.11167871,  0.04289218, -0.41644183,
    0.10881133, -0.06598568, -0.75622000, -0.09639297, -0.09091566, -0.18845929,
   -0.11809504,  0.05094385, -0.52958450, -0.14369841,  0.05524170, -0.70485710,
   -0.01918292, -0.09233685, -0.33791350, -0.45703298, -0.19628395, -0.62545750,
   -0.21465237, -0.06599829, -0.50689423, -0.36972436, -0.06034463, -0.07949023,
   -0.14186970, -0.08585263, -0.63552827, -0.30334160, -0.05788098, -0.63138920,
   -0.17612089, -0.13209307, -0.37335458,  0.85096430,  0.27692273, -0.09154807,
   -0.49983943,  0.02655647,  0.05288088,  0.53555920,  0.04596104, -0.27735803,
    ],
    dtype=np.float32,
)
# fmt: on


class NumpyManoBasic:
    """Decode MANO rotation matrices and shape parameters with NumPy.

    Parameters
    ----------
    model_path : str | pathlib.Path
        Directory containing ``MANO_RIGHT.npz`` and ``MANO_LEFT.npz``.
    hand_type : {"right", "left"}
        Hand model to load.
    set_root_as_origin : bool, default=True
        Express vertices and joints relative to the wrist before translation.
    fix_left_shapedirs : bool, default=False
        Negate the x component of left-hand shape directions.
    finger_tips_mode : str | tuple[int, int, int, int, int], default="manopth"
        ``manopth`` uses official side-specific vertices (middle: right 444,
        left 445); ``smplx`` uses SMPL-X vertices; ``center`` averages eight
        vertices per tip. A five-tuple specifies zero-based vertex indices in
        thumb, index, middle, ring, pinky order.

    Attributes
    ----------
    faces : numpy.ndarray
        Triangle indices. Shape: (1538, 3). Dtype: int64.
    J_regressor : numpy.ndarray
        Joint regressor. Shape: (16, 778). Dtype: float32.
    lbs_weights : numpy.ndarray
        Per-vertex skinning weights. Shape: (778, 16). Dtype: float32.

    Notes
    -----
    Inputs are converted to the float32 dtype of the model assets. The class
    provides no automatic differentiation or device-transfer interface.
    """

    def __init__(
        self,
        model_path: str | Path = "mano",
        hand_type: str = "right",
        set_root_as_origin: bool = True,
        fix_left_shapedirs: bool = False,
        finger_tips_mode: str | tuple[int, int, int, int, int] = "manopth",
    ) -> None:
        if hand_type not in {"right", "left"}:
            raise ValueError(f"Invalid hand_type: {hand_type}")
        self.hand_type = hand_type
        self.set_root_as_origin = set_root_as_origin
        model_name = "MANO_LEFT.npz" if hand_type == "left" else "MANO_RIGHT.npz"
        model_path_full = Path(model_path) / model_name
        if not model_path_full.exists():
            raise FileNotFoundError(
                f"NumPy MANO model not found at: {model_path_full}"
            )

        with np.load(model_path_full, allow_pickle=False) as model_data:
            self.faces = np.asarray(model_data["faces"], dtype=np.int64)
            self.J_regressor = np.asarray(
                model_data["J_regressor"], dtype=np.float32
            )
            self.kintree_table = np.asarray(
                model_data["kintree_table"], dtype=np.int64
            )
            self.lbs_weights = np.asarray(
                model_data["lbs_weights"], dtype=np.float32
            )
            self.verts_template = np.asarray(
                model_data["verts_template"], dtype=np.float32
            )
            self.posedirs = np.asarray(model_data["posedirs"], dtype=np.float32)
            shapedirs = np.asarray(model_data["shapedirs"], dtype=np.float32).copy()

        if fix_left_shapedirs and hand_type == "left":
            shapedirs[:, 0, :] *= -1.0
        self.shapedirs = shapedirs

        self._setup_fingertips(finger_tips_mode)
        self._setup_joint_forward_arrays()

        # fmt: off
        self.joint_reorder_idx = np.array(
            [
                0, # wrist
                13, 14, 15, 16, # thumb
                1,  2,  3, 17, # index
                4,  5,  6, 18, # middle
                10, 11, 12, 19, # ring
                7,  8,  9, 20  # pinky
            ],
            dtype=np.int64,
        )
        # fmt: on

    def __call__(
        self,
        global_rmt: FloatArray,
        finger_rmt: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Call :meth:`forward` with rotation-matrix inputs."""
        return self.forward(global_rmt, finger_rmt, shape, trans)

    def name(self) -> str:
        """Return the layer name used in logs and registries."""
        return "NumpyManoBasic"

    def forward(
        self,
        global_rmt: FloatArray,
        finger_rmt: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Decode rotation matrices and shape into vertices and joints.

        Parameters
        ----------
        global_rmt : numpy.ndarray
            Wrist rotation matrices. Shape: (B, 1, 3, 3).
        finger_rmt : numpy.ndarray
            Finger-joint rotation matrices. Shape: (B, 15, 3, 3).
        shape : numpy.ndarray
            MANO shape coefficients. Shape: (B, 10).
        trans : numpy.ndarray | None, default=None
            Translation applied after skinning. Shape: (B, 3).

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Float32 vertices with shape (B, 778, 3) and natural-order joints
            with shape (B, 21, 3).
        """
        pose_matrices, shape, trans = self._prepare_forward_inputs(
            global_rmt, finger_rmt, shape, trans
        )
        vertices, joints = self._linear_blend_skinning(pose_matrices, shape)
        vertices = vertices + trans[:, None, :]
        joints = joints + trans[:, None, :]

        fingertip_joints = vertices[:, self.fingertip_vertex_idx, :]
        if self.fingertip_vertex_idx.ndim == 2:
            fingertip_joints = fingertip_joints.mean(axis=-2)
        joints_with_tips = np.concatenate([joints, fingertip_joints], axis=1)
        return vertices, joints_with_tips[:, self.joint_reorder_idx, :]

    def forward_joints(
        self,
        global_rmt: FloatArray,
        finger_rmt: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> FloatArray:
        """Decode MANO joints without skinning the complete mesh.

        Only the vertices needed for the configured fingertips undergo pose
        blending and skinning.

        Parameters
        ----------
        global_rmt : numpy.ndarray
            Wrist rotation matrices. Shape: (B, 1, 3, 3).
        finger_rmt : numpy.ndarray
            Finger-joint rotation matrices. Shape: (B, 15, 3, 3).
        shape : numpy.ndarray
            MANO shape coefficients. Shape: (B, 10).
        trans : numpy.ndarray | None, default=None
            Translation applied after forward kinematics. Shape: (B, 3).

        Returns
        -------
        numpy.ndarray
            Float32 natural-order joints. Shape: (B, 21, 3).
        """
        pose_matrices, shape, trans = self._prepare_forward_inputs(
            global_rmt, finger_rmt, shape, trans
        )
        batch_size = pose_matrices.shape[0]
        identity = np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3)

        joints = self.joint_template[None] + np.einsum(
            "bl,jkl->bjk", shape, self.joint_shapedirs
        )
        fingertip_vertices = self.fingertip_template[None] + np.einsum(
            "bl,vkl->bvk", shape, self.fingertip_shapedirs
        )

        if self.set_root_as_origin:
            root_joint = joints[:, :1, :].copy()
            joints = joints - root_joint
            fingertip_vertices = fingertip_vertices - root_joint

        pose_feature = (pose_matrices[:, 1:] - identity).reshape(batch_size, -1)
        fingertip_vertices = fingertip_vertices + (
            pose_feature @ self.fingertip_posedirs
        ).reshape(batch_size, -1, 3)

        joints_relative = self._compute_relative_joints(joints)
        transformations = self._compute_transformation_chain(
            pose_matrices, joints_relative
        )
        fingertip_joints = self._apply_lbs_weights(
            fingertip_vertices, transformations, joints, self.fingertip_lbs_weights
        )
        joints = transformations[:, :, :3, 3]
        fingertip_joints = fingertip_joints + trans[:, None, :]
        joints = joints + trans[:, None, :]

        if self.fingertip_vertex_idx.ndim == 2:
            fingertip_joints = fingertip_joints.reshape(batch_size, 5, -1, 3).mean(
                axis=-2
            )

        joints_with_tips = np.concatenate([joints, fingertip_joints], axis=1)
        return joints_with_tips[:, self.joint_reorder_idx, :]

    def _setup_fingertips(
        self, finger_tips_mode: str | tuple[int, int, int, int, int]
    ) -> None:
        tip_vertices = resolve_fingertip_vertices(finger_tips_mode, self.hand_type)
        self.fingertip_vertex_idx = np.asarray(tip_vertices, dtype=np.int64)

    def _setup_joint_forward_arrays(self) -> None:
        fingertip_indices = self.fingertip_vertex_idx.reshape(-1)
        self.joint_template = np.einsum(
            "vk,jv->jk", self.verts_template, self.J_regressor
        )
        self.joint_shapedirs = np.einsum(
            "vkl,jv->jkl", self.shapedirs, self.J_regressor
        )
        self.fingertip_template = self.verts_template[fingertip_indices]
        self.fingertip_shapedirs = self.shapedirs[fingertip_indices]
        self.fingertip_posedirs = self.posedirs.reshape(
            self.posedirs.shape[0], -1, 3
        )[:, fingertip_indices, :].reshape(self.posedirs.shape[0], -1)
        self.fingertip_lbs_weights = self.lbs_weights[fingertip_indices]

    def _prepare_forward_inputs(
        self,
        global_rmt: FloatArray,
        finger_rmt: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        global_rmt = np.asarray(global_rmt, dtype=np.float32)
        finger_rmt = np.asarray(finger_rmt, dtype=np.float32)
        shape = np.asarray(shape, dtype=np.float32)

        if global_rmt.ndim != 4 or global_rmt.shape[1:] != (1, 3, 3):
            raise ValueError(
                f"Expected global_rmt shape (B, 1, 3, 3), got {global_rmt.shape}"
            )
        if finger_rmt.ndim != 4 or finger_rmt.shape[1:] != (15, 3, 3):
            raise ValueError(
                f"Expected finger_rmt shape (B, 15, 3, 3), got {finger_rmt.shape}"
            )
        if shape.ndim != 2 or shape.shape[1:] != (10,):
            raise ValueError(f"Expected shape (B, 10), got {shape.shape}")

        batch_size = global_rmt.shape[0]
        if finger_rmt.shape[0] != batch_size or shape.shape[0] != batch_size:
            raise ValueError(
                "global_rmt, finger_rmt, and shape must have equal batch sizes"
            )

        if trans is None:
            trans = np.zeros((batch_size, 3), dtype=np.float32)
        else:
            trans = np.asarray(trans, dtype=np.float32)
            if trans.shape != (batch_size, 3):
                raise ValueError(
                    f"Expected trans shape ({batch_size}, 3), got {trans.shape}"
                )

        self._validate_array_values(global_rmt, "global_rmt")
        self._validate_array_values(finger_rmt, "finger_rmt")
        self._validate_array_values(shape, "shape")
        self._validate_array_values(trans, "trans")
        pose_matrices = np.concatenate([global_rmt, finger_rmt], axis=1)
        return pose_matrices, shape, trans

    def _linear_blend_skinning(
        self, pose: FloatArray, shape: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        batch_size = pose.shape[0]
        identity = np.eye(3, dtype=np.float32).reshape(1, 1, 3, 3)

        vertices = self.verts_template[None] + np.einsum(
            "bl,vkl->bvk", shape, self.shapedirs
        )
        joints = np.einsum("bvk,jv->bjk", vertices, self.J_regressor)

        if self.set_root_as_origin:
            root_joint = joints[:, :1, :].copy()
            vertices = vertices - root_joint
            joints = joints - root_joint

        pose_feature = (pose[:, 1:] - identity).reshape(batch_size, -1)
        vertices = vertices + (pose_feature @ self.posedirs).reshape(
            batch_size, -1, 3
        )
        joints_relative = self._compute_relative_joints(joints)
        transformations = self._compute_transformation_chain(pose, joints_relative)
        vertices_transformed = self._apply_lbs_weights(
            vertices, transformations, joints, self.lbs_weights
        )
        joints_transformed = transformations[:, :, :3, 3]
        return vertices_transformed, joints_transformed

    def _compute_relative_joints(self, joints: FloatArray) -> FloatArray:
        joints_relative = joints.copy()
        joints_relative[:, 1:] -= joints[:, self.kintree_table[1:]]
        return joints_relative

    def _compute_transformation_chain(
        self, pose: FloatArray, joints_relative: FloatArray
    ) -> FloatArray:
        batch_size, num_joints = pose.shape[:2]
        transformations = self._create_transform_matrices(
            pose.reshape(-1, 3, 3), joints_relative.reshape(-1, 3, 1)
        ).reshape(batch_size, num_joints, 4, 4)

        root_transform = transformations[:, :1]
        finger_transforms = transformations[:, 1:].reshape(batch_size, 5, 3, 4, 4)
        finger_level_0 = np.matmul(
            np.repeat(root_transform, 5, axis=1), finger_transforms[:, :, 0]
        )
        finger_level_1 = np.matmul(finger_level_0, finger_transforms[:, :, 1])
        finger_level_2 = np.matmul(finger_level_1, finger_transforms[:, :, 2])
        finger_chain = np.stack(
            [finger_level_0, finger_level_1, finger_level_2], axis=2
        )
        return np.concatenate(
            [root_transform, finger_chain.reshape(batch_size, 15, 4, 4)], axis=1
        )

    def _apply_lbs_weights(
        self,
        vertices: FloatArray,
        transformations: FloatArray,
        joints: FloatArray,
        vertex_lbs_weights: FloatArray,
    ) -> FloatArray:
        batch_size, num_vertices = vertices.shape[:2]
        joint_offset = np.matmul(transformations[..., :3, :3], joints[..., None])
        anchored_transforms = transformations.copy()
        anchored_transforms[..., :3, 3:] -= joint_offset

        lbs_weights = np.broadcast_to(
            vertex_lbs_weights[None],
            (batch_size, num_vertices, vertex_lbs_weights.shape[1]),
        )
        blended_transforms = np.matmul(
            lbs_weights, anchored_transforms.reshape(batch_size, 16, 16)
        ).reshape(batch_size, num_vertices, 4, 4)
        vertices_homogeneous = np.concatenate(
            [vertices, np.ones((batch_size, num_vertices, 1), dtype=np.float32)],
            axis=-1,
        )
        vertices_transformed = np.matmul(
            blended_transforms, vertices_homogeneous[..., None]
        )
        return vertices_transformed[..., :3, 0]

    @staticmethod
    def _create_transform_matrices(
        rotation: FloatArray, translation: FloatArray
    ) -> FloatArray:
        transformations = np.zeros((rotation.shape[0], 4, 4), dtype=rotation.dtype)
        transformations[:, :3, :3] = rotation
        transformations[:, :3, 3:] = translation
        transformations[:, 3, 3] = 1.0
        return transformations

    @staticmethod
    def _validate_array_values(array: FloatArray, array_name: str) -> None:
        if not np.isfinite(array).all():
            raise ValueError(f"{array_name} contains NaN or infinite values")
