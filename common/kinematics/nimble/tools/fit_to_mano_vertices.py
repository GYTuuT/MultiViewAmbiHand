"""Recover NIMBLE geometry from corresponding right-hand MANO vertices.

Surface transfer solves for smooth displacements of a fixed reference skin.
Parameter fitting instead constrains all tissues to the NIMBLE model family.
Both are offline reconstruction tools, separate from differentiable decoding.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
from torch import Tensor, nn

from ..layers import RotVectorNimbleLayer
from ..model import NimbleOutput
from ..pca import NimblePcaLayer
from .map_to_mano_topology import NimbleToManoTopology

__all__ = [
    "ManoToNimbleSurfaceTransfer",
    "NimbleManoVertexFitter",
    "NimbleFitResult",
]


def _align_rigidly(source: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Return a proper Kabsch rotation and translation, without scale fitting."""
    source_center = source.mean(-2, keepdim=True)
    target_center = target.mean(-2, keepdim=True)
    covariance = (source - source_center).transpose(-1, -2) @ (
        target - target_center
    )
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.ones_like(u[..., 0])
    correction[..., -1] = torch.linalg.det(
        vh.transpose(-1, -2) @ u.transpose(-1, -2)
    )
    rotation = (vh.transpose(-1, -2) * correction.unsqueeze(-2)) @ u.transpose(
        -1, -2
    )
    translation = target_center - source_center @ rotation.transpose(-1, -2)
    return rotation, translation.squeeze(-2)


def _sampling_matrix(mapping: NimbleToManoTopology, vertex_count: int):
    indices = mapping.vertex_indices.cpu().numpy()
    weights = mapping.barycentric_weights.double().cpu().numpy()
    rows = np.broadcast_to(np.arange(indices.shape[1])[None, :, None], indices.shape)
    return sparse.coo_matrix(
        (weights.ravel() / indices.shape[0], (rows.ravel(), indices.ravel())),
        shape=(indices.shape[1], vertex_count),
    ).tocsr()


class ManoToNimbleSurfaceTransfer:
    """Lift MANO displacements onto a fixed NIMBLE reference surface.

    After rigid alignment, solve ``||A D - residual||² + smoothness ||L D||²``
    for surface displacements. A is the existing averaged barycentric mapping;
    L is the uniform random-walk mesh Laplacian. Penalizing displacement
    variation preserves reference detail but cannot reproduce arbitrary large
    articulations as faithfully as a kinematic model.

    Parameters
    ----------
    model_path : str or Path
        Prepared NIMBLE asset directory.
    reference_skin_vertices : Tensor
        One reference skin, including interior nodes. Shape: (5990, 3), metres.
        The reference defines the shape and pose prior; it is copied to CPU
        float64. Its corresponding MANO reference is computed with A.
    smoothness : float, default=0.01
        Positive weight on the squared Laplacian of displacements, using
        unnormalized sums for both terms. Expected to be positive.

    Attributes
    ----------
    surface_vertex_indices : Tensor
        CPU indices of the 4994 skin nodes referenced by native triangles.

    Notes
    -----
    Sparse factorization is performed once on CPU. The remaining 996 interior
    skin nodes undergo only the estimated global rigid transform. They are
    carried reference nodes, not recovered anatomy. No muscles, bones, model
    parameters, collision correction, or input gradients are produced.
    """

    def __init__(
        self,
        model_path: str | Path,
        reference_skin_vertices: Tensor,
        smoothness: float = 0.01,
    ) -> None:
        self.reference_skin = reference_skin_vertices.detach().cpu().double().clone()
        mapping = NimbleToManoTopology(model_path).double()
        self.reference_mano = mapping(self.reference_skin.unsqueeze(0))
        model = RotVectorNimbleLayer(model_path)
        faces = model.skin_faces.numpy()
        surface_indices, local_faces = np.unique(faces, return_inverse=True)
        local_faces = local_faces.reshape(faces.shape)
        self.surface_vertex_indices = torch.from_numpy(surface_indices)
        edges = local_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        edges = np.unique(np.concatenate((edges, edges[:, ::-1])), axis=0)
        vertex_count = len(surface_indices)
        adjacency = sparse.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(vertex_count, vertex_count),
        ).tocsr()
        laplacian = (
            sparse.eye(vertex_count)
            - sparse.diags(1.0 / np.asarray(adjacency.sum(axis=1)).ravel())
            @ adjacency
        )
        self._sampling = _sampling_matrix(mapping, len(self.reference_skin))
        self._surface_sampling = self._sampling[:, surface_indices]
        normal_matrix = (
            self._surface_sampling.T @ self._surface_sampling
            + smoothness * (laplacian.T @ laplacian)
        )
        self._factor = splu(normal_matrix.tocsc())

    @torch.no_grad()
    def __call__(self, mano_vertices: Tensor) -> Tensor:
        """Transfer a batch of corresponding MANO surfaces to the reference.

        Parameters
        ----------
        mano_vertices : Tensor
            Right-hand vertices in MANO's native order. Shape: (B, 778, 3).
            Metres, in the desired output frame. Reference and target must
            describe the same handedness and physical scale.

        Returns
        -------
        Tensor
            Shape: (B, 5990, 3), in the input frame, dtype, and device, detached.
            Only ``surface_vertex_indices`` receive nonrigid displacements.
        """
        target = mano_vertices.detach().cpu().double()
        rotation, translation = _align_rigidly(self.reference_mano, target)
        aligned = (
            self.reference_skin @ rotation.transpose(-1, -2) + translation[:, None]
        )
        result = aligned.numpy().copy()
        for sample, vertices in enumerate(result):
            residual = target[sample].numpy() - self._sampling @ vertices
            displacements = self._factor.solve(self._surface_sampling.T @ residual)
            vertices[self.surface_vertex_indices.numpy()] += displacements
        return torch.from_numpy(result).to(mano_vertices)


@dataclass
class NimbleFitResult:
    """Fitted parameters and decoded tissues from one optimization.

    Attributes
    ----------
    output : NimbleOutput
        All three tissues and joints in metres in the target frame.
    pose_code : Tensor
        Normalized pose PCA coefficients. Shape: (B, pose_ncomps).
    shape : Tensor
        Normalized shape coefficients. Shape: (B, shape_ncomps).
    global_rotvec : Tensor
        Root axis angle in radians. Shape: (B, 1, 3).
    translation : Tensor
        Wrist position in metres. Shape: (B, 3).
    mano_vertices : Tensor
        Fitted skin sampled back through A. Shape: (B, 778, 3).
    data_rmse_mm : Tensor
        Root mean squared Euclidean vertex distance, millimetres. Shape: (B,).
    iterations : int
        Number of L-BFGS iterations across the joint batch objective.
    function_evaluations : int
        Number of optimizer closure evaluations, including line searches.

    Notes
    -----
    All returned tensors are detached and follow the fitter's device/dtype.
    Parameter recovery is constrained by the model; it is not a unique inverse.
    """

    output: NimbleOutput
    pose_code: Tensor
    shape: Tensor
    global_rotvec: Tensor
    translation: Tensor
    mano_vertices: Tensor
    data_rmse_mm: Tensor
    iterations: int
    function_evaluations: int


class NimbleManoVertexFitter(nn.Module):
    """Fit NIMBLE parameters to a corresponding 778-vertex MANO surface.

    Zero normalized pose/shape codes provide a fixed initialization. Kabsch
    alignment initializes root orientation; translation is eliminated exactly
    by weighted least squares at every objective evaluation. L-BFGS then
    minimizes mean squared Euclidean error in millimetres plus Gaussian code
    priors. This recovers a model-consistent three-tissue prediction.

    Parameters
    ----------
    model_path : str or Path
        Prepared NIMBLE asset directory.
    pose_ncomps : int, default=30
        Number of optimized normalized pose PCA coefficients, from 1 to 57.
    shape_ncomps : int, default=20
        Number of optimized normalized shape coefficients, from 1 to 20.

    Notes
    -----
    Use ``.double()`` for tight round-trip tolerances and ``.to(device)`` for
    CUDA. Batch members have independent parameters; the optimizer minimizes
    their mean objective jointly. There is no shared identity across frames.
    Fitting is detached from the input and does not differentiate through the
    optimizer. The differentiable decoder remains available separately.
    """

    def __init__(
        self, model_path: str | Path, pose_ncomps: int = 30, shape_ncomps: int = 20
    ) -> None:
        super().__init__()
        self.layer = RotVectorNimbleLayer(model_path, shape_ncomps)
        self.pca = NimblePcaLayer(model_path, pose_ncomps)
        self.mapping = NimbleToManoTopology(model_path)

    @torch.enable_grad()
    def fit(
        self,
        mano_vertices: Tensor,
        max_iter: int = 300,
        pose_prior_weight: float = 1e-4,
        shape_prior_weight: float = 1e-4,
    ) -> NimbleFitResult:
        """Optimize pose, shape, and root orientation from the reference hand.

        Parameters
        ----------
        mano_vertices : Tensor
            Right-hand native MANO order, metres. Shape: (B, 778, 3).
            Converted to the fitter's floating dtype/device and detached.
            Inputs must have the same scale and handedness as NIMBLE.
        max_iter : int, default=300
            L-BFGS iteration limit with a strong-Wolfe line search.
        pose_prior_weight, shape_prior_weight : float, default=1e-4
            Weights in squared millimetres multiplying the mean squared
            normalized code. Zero disables the respective prior for a
            noise-free round-trip experiment.

        Returns
        -------
        NimbleFitResult
            Detached codes, decoded tissues, and actual optimization residual.
            A low MANO residual alone does not prove internal anatomy recovery.

        Notes
        -----
        This is a local optimization with fixed reference initialization, not
        a convergence guarantee. Collision correction is not applied.
        """
        # Keep rotation utilities behind the same lazy boundary as the decoder.
        from common.utils.geometry.rotation_conversions import matrix_to_axis_angle

        target = mano_vertices.detach().to(self.layer.verts_template)
        batch_size = target.shape[0]
        pose_code = target.new_zeros(batch_size, self.pca.pose_ncomps)
        shape = target.new_zeros(batch_size, self.layer.shape_ncomps)
        with torch.no_grad():
            reference = self.layer(
                target.new_zeros(batch_size, 1, 3), self.pca(pose_code), shape
            )
            rotation, _ = _align_rigidly(
                self.mapping(reference.skin_vertices), target
            )
            root = matrix_to_axis_angle(rotation).unsqueeze(1)
        pose_code.requires_grad_()
        shape.requires_grad_()
        root.requires_grad_()
        parameters = [pose_code, shape, root]
        optimizer = torch.optim.LBFGS(
            parameters,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-8,
            tolerance_change=1e-12,
        )
        # Retain the stored barycentric row sums, including their roundoff.
        translation_weights = self.mapping.barycentric_weights.sum(-1).mean(0)[
            None, :, None
        ]
        translation_denominator = translation_weights.square().sum(1)

        def closure():
            optimizer.zero_grad()
            decoded = self.layer(root, self.pca(pose_code), shape)
            sampled = self.mapping(decoded.skin_vertices)
            translation = (translation_weights * (target - sampled)).sum(
                1
            ) / translation_denominator
            residual_mm = (
                sampled + translation_weights * translation[:, None] - target
            ) * 1000
            loss = (
                residual_mm.square().sum(-1).mean()
                + pose_prior_weight * pose_code.square().mean()
                + shape_prior_weight * shape.square().mean()
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            decoded = self.layer(root, self.pca(pose_code), shape)
            sampled = self.mapping(decoded.skin_vertices)
            translation = (translation_weights * (target - sampled)).sum(
                1
            ) / translation_denominator
            output = self.layer(root, self.pca(pose_code), shape, translation)
            sampled = self.mapping(output.skin_vertices)
            rmse_mm = (sampled - target).square().sum(-1).mean(-1).sqrt() * 1000
        state = optimizer.state[pose_code]
        return NimbleFitResult(
            output=output,
            pose_code=pose_code.detach(),
            shape=shape.detach(),
            global_rotvec=root.detach(),
            translation=translation,
            mano_vertices=sampled,
            data_rmse_mm=rmse_mm,
            iterations=state["n_iter"],
            function_evaluations=state["func_evals"],
        )
