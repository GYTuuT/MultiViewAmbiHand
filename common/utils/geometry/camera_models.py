"""Stateless pinhole and Double Sphere pixel/ray geometry for Torch and NumPy.

Points use (..., N, 3/2); calibration batch axes broadcast against the leading
point batches. A single calibration also supports arbitrary point-grid axes.
Inputs are expected to share a floating dtype (float32 or float64), and Torch
inputs share a device. Computation follows the input precision and Torch
autocast; no depth epsilon or fixed-precision conversion is applied.

Projection masks describe the camera-model domain, independently of image
bounds. Unprojection returns unit optical rays, without a distance or Z depth.
Double Sphere follows Usenko et al., equations 40--47:
https://arxiv.org/abs/1807.08957.
"""

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor

__all__ = [
    "PinholeCamera",
    "DoubleSphereCamera",
    "PinholeCameraNumpy",
    "DoubleSphereCameraNumpy",
    "ProjectionModel",
]


class PinholeCamera:
    """Torch pinhole projection and unit-ray recovery using full pixel K.

    Notes
    -----
    Stateless methods separate optical geometry from frame transforms, crops,
    and observation scoring. Positive camera Z defines the projection domain.
    """

    @staticmethod
    def project(points_camera: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor]:
        """Project optical points into pixels with a positive-depth mask.

        Parameters
        ----------
        points_camera : Tensor
            Camera-space points, shape (..., N, 3), in any common length unit.
        parameters : Tensor
            Pixel K, shape (..., 3, 3), with last row [0, 0, 1]. Calibration
            batches broadcast with point batches; dtype and device match points.

        Returns
        -------
        pixels : Tensor
            Pixel coordinates, shape (..., N, 2), on the input device.
        valid : Tensor
            Boolean positive-Z mask, shape (..., N). Nonpositive Z uses unit
            depth to keep masked sampling finite; those pixels must be excluded.
        """
        valid = points_camera[..., 2] > 0
        depth = torch.where(valid, points_camera[..., 2], 1.0)
        normalized = torch.cat(
            (
                points_camera[..., :2] / depth[..., None],
                torch.ones_like(points_camera[..., :1]),
            ),
            dim=-1,
        )
        pixels = normalized @ parameters.transpose(-1, -2)
        return pixels[..., :2], valid.expand(pixels.shape[:-1])

    @staticmethod
    def unproject(pixels: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor]:
        """Recover unit optical rays using the inverse of the full K matrix.

        Parameters
        ----------
        pixels : Tensor
            Source-image pixels, shape (..., N, 2).
        parameters : Tensor
            Invertible pixel K, shape (..., 3, 3), broadcasting with pixel
            batches and sharing their floating dtype and device.

        Returns
        -------
        rays : Tensor
            Unit camera-space directions, shape (..., N, 3).
        valid : Tensor
            Boolean finite-ray mask, shape (..., N).
        """
        homogeneous = torch.cat((pixels, torch.ones_like(pixels[..., :1])), -1)
        rays = homogeneous @ torch.linalg.inv(parameters).transpose(-1, -2)
        rays = torch.nn.functional.normalize(rays, dim=-1)
        return rays, torch.isfinite(rays).all(-1)


class DoubleSphereCamera:
    """Torch Double Sphere projection and analytic unit-ray recovery.

    Notes
    -----
    Calibration is [fx, fy, cx, cy, xi, alpha], supplied by the calibration
    producer. The model domain may include negative camera Z. Invalid outputs
    are zero and must be excluded using the returned mask. Safe substitution
    keeps invalid points from introducing singular derivatives into sampling.
    """

    @staticmethod
    def project(points_camera: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor]:
        """Project optical points into native DS pixels and test the model domain.

        Parameters
        ----------
        points_camera : Tensor
            Camera-space points, shape (..., N, 3), in any common length unit.
        parameters : Tensor
            Native [fx, fy, cx, cy, xi, alpha], shape (..., 6). Batch axes
            broadcast with points; floating dtype and device match points.

        Returns
        -------
        pixels : Tensor
            Native pixels, shape (..., N, 2); invalid entries are zero.
        valid : Tensor
            Boolean finite-point and open-model-domain mask, shape (..., N).
        """
        fx, fy, cx, cy, xi, alpha = parameters[..., None, :].unbind(-1)
        finite = torch.isfinite(points_camera).all(-1)
        points = torch.where(finite[..., None], points_camera, 0)
        d1 = torch.linalg.vector_norm(points, dim=-1)
        w1 = torch.minimum(alpha, 1 - alpha) / torch.maximum(alpha, 1 - alpha)
        w2 = (w1 + xi) / torch.sqrt(2 * w1 * xi + xi.square() + 1)
        valid = finite & (points[..., 2] > -w2 * d1)
        safe = torch.where(valid[..., None], points, points.new_tensor([0, 0, 1]))
        x, y, z = safe.unbind(-1)
        shifted_z = xi * torch.linalg.vector_norm(safe, dim=-1) + z
        d2 = torch.sqrt(x.square() + y.square() + shifted_z.square())
        denominator = alpha * d2 + (1 - alpha) * shifted_z
        pixels = torch.stack(
            (fx * x / denominator + cx, fy * y / denominator + cy), -1
        )
        return torch.where(valid[..., None], pixels, 0), valid

    @staticmethod
    def unproject(pixels: Tensor, parameters: Tensor) -> tuple[Tensor, Tensor]:
        """Recover unit rays inside the open DS inverse-projection domain.

        Parameters
        ----------
        pixels : Tensor
            Native source pixels, shape (..., N, 2).
        parameters : Tensor
            Native [fx, fy, cx, cy, xi, alpha], shape (..., 6), broadcasting
            with pixel batches and sharing their floating dtype and device.

        Returns
        -------
        rays : Tensor
            Unit optical rays, shape (..., N, 3); invalid entries are zero.
        valid : Tensor
            Boolean finite-pixel and inverse-domain mask, shape (..., N).

        Notes
        -----
        The circular boundary for alpha > 0.5 has singular derivatives and
        maps to the excluded boundary of the forward projection domain.
        """
        fx, fy, cx, cy, xi, alpha = parameters[..., None, :].unbind(-1)
        mx = (pixels[..., 0] - cx) / fx
        my = (pixels[..., 1] - cy) / fy
        r2 = mx.square() + my.square()
        radicand = 1 - (2 * alpha - 1) * r2
        valid = torch.isfinite(pixels).all(-1) & (radicand > 0)
        mx, my = torch.where(valid, mx, 0), torch.where(valid, my, 0)
        r2 = mx.square() + my.square()
        mz = (1 - alpha.square() * r2) / (
            alpha * torch.sqrt(1 - (2 * alpha - 1) * r2) + 1 - alpha
        )
        inner = mz.square() + (1 - xi.square()) * r2
        valid = valid & (inner > 0)
        scale = (mz * xi + torch.sqrt(torch.where(valid, inner, 1))) / (
            mz.square() + r2
        )
        rays = torch.stack((scale * mx, scale * my, scale * mz - xi), -1)
        return torch.where(valid[..., None], rays, 0), valid


class PinholeCameraNumpy:
    """NumPy pinhole geometry with the same pixel and mask contract as Torch.

    Notes
    -----
    Inputs share a floating dtype. Array operations retain input precision;
    the model uses full K and returns unit directions rather than depth points.
    """

    @staticmethod
    def project(
        points_camera: ndarray, parameters: ndarray
    ) -> tuple[ndarray, ndarray]:
        """Project optical points with a positive-Z domain mask.

        Parameters
        ----------
        points_camera : ndarray
            Optical points, shape (..., N, 3), in any common length unit.
        parameters : ndarray
            Pixel K, shape (..., 3, 3), broadcasting with point batches and
            sharing their floating dtype. Last row is [0, 0, 1].

        Returns
        -------
        pixels : ndarray
            Source pixels, shape (..., N, 2). Nonpositive Z uses unit depth.
        valid : ndarray
            Boolean positive-depth mask, shape (..., N).
        """
        valid = points_camera[..., 2] > 0
        depth = np.where(valid, points_camera[..., 2], 1.0)
        normalized = np.concatenate(
            (
                points_camera[..., :2] / depth[..., None],
                np.ones_like(points_camera[..., :1]),
            ),
            axis=-1,
        )
        pixels = normalized @ parameters.swapaxes(-1, -2)
        return pixels[..., :2], np.broadcast_to(valid, pixels.shape[:-1])

    @staticmethod
    def unproject(pixels: ndarray, parameters: ndarray) -> tuple[ndarray, ndarray]:
        """Recover unit optical rays using full inverse pixel K.

        Parameters
        ----------
        pixels : ndarray
            Source pixels, shape (..., N, 2).
        parameters : ndarray
            Invertible pixel K, shape (..., 3, 3), broadcasting with pixel
            batches and sharing their floating dtype.

        Returns
        -------
        rays : ndarray
            Unit optical directions, shape (..., N, 3).
        valid : ndarray
            Boolean finite-ray mask, shape (..., N).
        """
        homogeneous = np.concatenate((pixels, np.ones_like(pixels[..., :1])), -1)
        rays = homogeneous @ np.linalg.inv(parameters).swapaxes(-1, -2)
        rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        return rays, np.isfinite(rays).all(-1)


class DoubleSphereCameraNumpy:
    """NumPy native DS geometry with the same domains and zero masks as Torch.

    Notes
    -----
    Calibration is [fx, fy, cx, cy, xi, alpha]. Inputs share a floating dtype;
    projection and analytic unit-ray recovery retain that precision.
    """

    @staticmethod
    def project(
        points_camera: ndarray, parameters: ndarray
    ) -> tuple[ndarray, ndarray]:
        """Project optical points into native pixels inside the DS model domain.

        Parameters
        ----------
        points_camera : ndarray
            Optical points, shape (..., N, 3), in any common length unit.
        parameters : ndarray
            Native calibration, shape (..., 6), broadcasting with point batches
            and sharing their floating dtype.

        Returns
        -------
        pixels : ndarray
            Native pixels, shape (..., N, 2); invalid entries are zero.
        valid : ndarray
            Boolean finite-point and open-domain mask, shape (..., N).
        """
        fx, fy, cx, cy, xi, alpha = np.moveaxis(parameters[..., None, :], -1, 0)
        finite = np.isfinite(points_camera).all(-1)
        points = np.where(finite[..., None], points_camera, 0)
        d1 = np.linalg.norm(points, axis=-1)
        # Evaluate only the selected ratio, including alpha = 0 or 1.
        lower = np.minimum(alpha, 1 - alpha)
        w1 = lower / np.maximum(alpha, 1 - alpha)
        w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi**2 + 1)
        valid = finite & (points[..., 2] > -w2 * d1)
        safe = np.where(
            valid[..., None], points, np.array([0, 0, 1], dtype=points.dtype)
        )
        x, y, z = np.moveaxis(safe, -1, 0)
        shifted_z = xi * np.linalg.norm(safe, axis=-1) + z
        d2 = np.sqrt(x**2 + y**2 + shifted_z**2)
        denominator = alpha * d2 + (1 - alpha) * shifted_z
        pixels = np.stack((fx * x / denominator + cx, fy * y / denominator + cy), -1)
        return np.where(valid[..., None], pixels, 0), valid

    @staticmethod
    def unproject(pixels: ndarray, parameters: ndarray) -> tuple[ndarray, ndarray]:
        """Recover unit optical rays inside the open DS inverse domain.

        Parameters
        ----------
        pixels : ndarray
            Native source pixels, shape (..., N, 2).
        parameters : ndarray
            Native calibration, shape (..., 6), broadcasting with pixel batches
            and sharing their floating dtype.

        Returns
        -------
        rays : ndarray
            Unit optical directions, shape (..., N, 3); invalid entries are zero.
        valid : ndarray
            Boolean finite-pixel and inverse-domain mask, shape (..., N).
            Circular boundary pixels are excluded, matching the Torch model.
        """
        fx, fy, cx, cy, xi, alpha = np.moveaxis(parameters[..., None, :], -1, 0)
        mx = (pixels[..., 0] - cx) / fx
        my = (pixels[..., 1] - cy) / fy
        r2 = mx**2 + my**2
        radicand = 1 - (2 * alpha - 1) * r2
        valid = np.isfinite(pixels).all(-1) & (radicand > 0)
        mx, my = np.where(valid, mx, 0), np.where(valid, my, 0)
        r2 = mx**2 + my**2
        mz = (1 - alpha**2 * r2) / (
            alpha * np.sqrt(1 - (2 * alpha - 1) * r2) + 1 - alpha
        )
        inner = mz**2 + (1 - xi**2) * r2
        valid = valid & (inner > 0)
        scale = (mz * xi + np.sqrt(np.where(valid, inner, 1))) / (mz**2 + r2)
        rays = np.stack((scale * mx, scale * my, scale * mz - xi), -1)
        return np.where(valid[..., None], rays, 0), valid


ProjectionModel = type[PinholeCamera] | type[DoubleSphereCamera]
