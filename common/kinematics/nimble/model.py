"""Decode the three NIMBLE tissues and anatomical joints from rotation matrices.

The 20 bone rotations drive 25 skeleton nodes with identity rotations at
the five terminal nodes. Outputs use metres and column-vector rotations.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["NimbleBasic", "NimbleOutput"]


# PIANO/NIMBLE order: carpal, thumb chain, then index through little finger.
_PARENTS = (
    -1,
    0,
    1,
    2,
    3,
    0,
    5,
    6,
    7,
    8,
    0,
    10,
    11,
    12,
    13,
    0,
    15,
    16,
    17,
    18,
    0,
    20,
    21,
    22,
    23,
)
_ROTATION_NODES = (
    0,
    1,
    2,
    3,
    5,
    6,
    7,
    8,
    10,
    11,
    12,
    13,
    15,
    16,
    17,
    18,
    20,
    21,
    22,
    23,
)
_NATURAL_JOINTS = (
    0,
    1,
    2,
    3,
    4,
    6,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    21,
    22,
    23,
    24,
)


@dataclass
class NimbleOutput:
    """Decoded tissue geometry and anatomical joints in a common frame.

    Vertices retain all upstream nodes, including interior muscle/skin nodes.
    Floating tensors follow the layer's dtype and device and retain gradients.

    Attributes
    ----------
    skin_vertices : Tensor
        Skin nodes in metres. Shape: (B, 5990, 3).
    muscle_vertices : Tensor
        Muscle nodes in metres. Shape: (B, 5635, 3).
    bone_vertices : Tensor
        Bone vertices in metres. Shape: (B, 3345, 3).
    joints : Tensor
        Natural wrist/thumb/index/middle/ring/little order. Shape: (B, 21, 3).
        These anatomical nodes differ from MANO's surface fingertip definition.
    bone_joints : Tensor
        All native NIMBLE skeleton nodes in metres. Shape: (B, 25, 3).
    """

    skin_vertices: Tensor
    muscle_vertices: Tensor
    bone_vertices: Tensor
    joints: Tensor
    bone_joints: Tensor


class NimbleBasic(nn.Module):
    """Decode right-hand NIMBLE rotations and normalized shape coefficients.

    Shape and pose correctives act on the concatenated three-tissue template.
    Joints are regressed from shaped bones before wrist centering; the regressor
    is preserved without row normalization. FK supplies 25 transforms to LBS.

    Parameters
    ----------
    model_path : str or Path
        Directory containing the prepared ``NIMBLE_GEOMETRY.pkl``.
    shape_ncomps : int, default=20
        Number of shape coefficients, from 1 through 20.
    set_root_as_origin : bool, default=True
        Subtract the shaped wrist before FK. With this setting, ``trans`` is
        the wrist position; otherwise it is an additive displacement.

    Notes
    -----
    Inputs share one batch size. Floating inputs are converted to the buffers'
    dtype/device without detaching. Rotations use ``p_out = R @ p``. Identity
    local rotations denote the rest pose, not the learned PCA mean pose.
    Skin/muscle intersections may remain; collision correction is separate.
    """

    verts_template: Tensor
    shapedirs: Tensor
    shape_coeff_mean: Tensor
    shape_coeff_std: Tensor
    posedirs: Tensor
    J_regressor: Tensor
    lbs_weights: Tensor
    bone_faces: Tensor
    muscle_faces: Tensor
    skin_faces: Tensor
    rotation_nodes: Tensor
    natural_joint_indices: Tensor

    def __init__(
        self,
        model_path: str | Path,
        shape_ncomps: int = 20,
        set_root_as_origin: bool = True,
    ) -> None:
        super().__init__()
        with (Path(model_path) / "NIMBLE_GEOMETRY.pkl").open("rb") as stream:
            model = pickle.load(stream)
        # Slicing could silently accept an excessive component count.
        if not 1 <= shape_ncomps <= model["shape_coeff_std"].size:
            raise ValueError(f"Unsupported shape_ncomps: {shape_ncomps}")
        self.shape_ncomps = shape_ncomps
        self.set_root_as_origin = set_root_as_origin
        self.bone_vertex_count = model["bone_vertex_count"]
        self.skin_vertex_start = model["skin_vertex_start"]
        for name in (
            "verts_template",
            "shapedirs",
            "shape_coeff_mean",
            "shape_coeff_std",
            "posedirs",
            "J_regressor",
            "lbs_weights",
            "bone_faces",
            "muscle_faces",
            "skin_faces",
        ):
            self.register_buffer(name, torch.from_numpy(model[name]))
        self.register_buffer("rotation_nodes", torch.tensor(_ROTATION_NODES))
        self.register_buffer("natural_joint_indices", torch.tensor(_NATURAL_JOINTS))

    def forward(
        self,
        global_rmt: Tensor,
        finger_rmt: Tensor,
        shape: Tensor,
        trans: Tensor | None = None,
    ) -> NimbleOutput:
        """Generate tissue vertices and joint positions with differentiable LBS.

        Parameters
        ----------
        global_rmt : Tensor
            Global carpal rotation. Shape: (B, 1, 3, 3).
        finger_rmt : Tensor
            Parent-relative rotations in native non-root bone order, including
            metacarpals. Shape: (B, 19, 3, 3).
        shape : Tensor
            Normalized PCA coefficients. Shape: (B, shape_ncomps).
        trans : Tensor or None, default=None
            Additive displacement in metres after FK/LBS. Shape: (B, 3).

        Returns
        -------
        NimbleOutput
            Three tissue geometries and anatomical joints in the same frame.
        """
        device, dtype = self.verts_template.device, self.verts_template.dtype
        rotations = torch.cat(
            (
                global_rmt.to(device=device, dtype=dtype),
                finger_rmt.to(device=device, dtype=dtype),
            ),
            dim=1,
        )
        if shape.shape[-1] != self.shape_ncomps:
            raise ValueError(
                f"Expected {self.shape_ncomps} shape coefficients, got {shape.shape[-1]}"
            )
        shape = shape.to(device=device, dtype=dtype)
        coefficients = (
            shape * self.shape_coeff_std[: self.shape_ncomps]
            + self.shape_coeff_mean[: self.shape_ncomps]
        )
        vertices = self.verts_template + torch.einsum(
            "bc,vkc->bvk", coefficients, self.shapedirs[..., : self.shape_ncomps]
        )
        joints = self.J_regressor @ vertices[:, : self.bone_vertex_count]
        if self.set_root_as_origin:
            root = joints[:, :1]
            vertices = vertices - root
            joints = joints - root

        identity = torch.eye(3, device=device, dtype=dtype)
        pose_feature = (rotations[:, 1:] - identity).flatten(1)
        vertices = vertices + (pose_feature @ self.posedirs).reshape(vertices.shape)
        node_rotations = identity.expand(rotations.shape[0], 25, 3, 3)
        node_rotations = node_rotations.index_copy(1, self.rotation_nodes, rotations)
        global_transforms: list[Tensor] = []
        for node, parent in enumerate(_PARENTS):
            offset = (
                joints[:, node]
                if parent < 0
                else joints[:, node] - joints[:, parent]
            )
            top = torch.cat((node_rotations[:, node], offset.unsqueeze(-1)), dim=-1)
            local = F.pad(top, (0, 0, 0, 1))
            local[:, 3, 3] = 1
            global_transforms.append(
                local if parent < 0 else global_transforms[parent] @ local
            )
        transforms = torch.stack(global_transforms, dim=1)
        bone_joints = transforms[:, :, :3, 3]
        reanchored = torch.cat(
            (
                transforms[:, :, :3, :3],
                transforms[:, :, :3, 3:]
                - transforms[:, :, :3, :3] @ joints.unsqueeze(-1),
            ),
            dim=-1,
        )
        blended = torch.einsum("vj,bjkl->bvkl", self.lbs_weights, reanchored)
        vertices = (blended @ F.pad(vertices, (0, 1), value=1).unsqueeze(-1))[..., 0]
        if trans is not None:
            translation = trans.to(device=device, dtype=dtype).unsqueeze(1)
            vertices = vertices + translation
            bone_joints = bone_joints + translation
        return NimbleOutput(
            skin_vertices=vertices[:, self.skin_vertex_start :],
            muscle_vertices=vertices[
                :, self.bone_vertex_count : self.skin_vertex_start
            ],
            bone_vertices=vertices[:, : self.bone_vertex_count],
            joints=bone_joints[:, self.natural_joint_indices],
            bone_joints=bone_joints,
        )
