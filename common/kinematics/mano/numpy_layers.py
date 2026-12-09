"""Adapt MANO matrix, axis-angle, and quaternion inputs to the NumPy model."""

import numpy as np

from .numpy_model import FloatArray, NumpyManoBasic

__all__ = [
    "NumpyRotMatrixManolayer",
    "NumpyRotQuaternionManolayer",
    "NumpyRotVectorManolayer",
]


class NumpyRotMatrixManolayer(NumpyManoBasic):
    """NumPy MANO layer accepting rotation matrices directly."""

    def name(self) -> str:
        """Return the layer name used in logs and registries."""
        return "NumpyRotMatrixManolayer"

    @staticmethod
    def _validate_rotation_matrix(
        rotation_matrix: FloatArray, array_name: str, tolerance: float = 1e-4
    ) -> None:
        """Verify orthogonality and unit determinant of rotation matrices."""
        rotations = np.asarray(rotation_matrix).reshape(-1, 3, 3)
        identity = np.eye(3, dtype=rotations.dtype)
        orthogonality_error = np.max(
            np.abs(rotations @ rotations.transpose(0, 2, 1) - identity)
        )
        if orthogonality_error > tolerance:
            raise ValueError(
                f"{array_name} matrices are not orthogonal. "
                f"Max error: {orthogonality_error:.6f}, "
                f"tolerance: {tolerance}"
            )
        determinant_error = np.max(np.abs(np.linalg.det(rotations) - 1.0))
        if determinant_error > tolerance:
            raise ValueError(
                f"{array_name} matrices have invalid determinants. "
                f"Max error: {determinant_error:.6f}, tolerance: {tolerance}"
            )


class NumpyRotVectorManolayer(NumpyManoBasic):
    """NumPy MANO layer accepting axis-angle rotation vectors in radians."""

    def __call__(
        self,
        global_rvc: FloatArray,
        finger_rvc: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Call :meth:`forward` with axis-angle inputs."""
        return self.forward(global_rvc, finger_rvc, shape, trans)

    def name(self) -> str:
        """Return the layer name used in logs and registries."""
        return "NumpyRotVectorManolayer"

    def forward(  # type: ignore[override]
        self,
        global_rvc: FloatArray,
        finger_rvc: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Convert axis-angle inputs and run the MANO forward path."""
        global_rvc = np.asarray(global_rvc, dtype=np.float32)
        finger_rvc = np.asarray(finger_rvc, dtype=np.float32)
        if global_rvc.ndim != 3 or global_rvc.shape[1:] != (1, 3):
            raise ValueError(
                f"Expected global_rvc shape (B, 1, 3), got {global_rvc.shape}"
            )
        if finger_rvc.ndim != 3 or finger_rvc.shape[1:] != (15, 3):
            raise ValueError(
                f"Expected finger_rvc shape (B, 15, 3), got {finger_rvc.shape}"
            )
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )
        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_rvc: FloatArray,
        finger_rvc: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> FloatArray:
        """Convert axis-angle inputs and run the joints-only path."""
        global_rvc = np.asarray(global_rvc, dtype=np.float32)
        finger_rvc = np.asarray(finger_rvc, dtype=np.float32)
        if global_rvc.ndim != 3 or global_rvc.shape[1:] != (1, 3):
            raise ValueError(
                f"Expected global_rvc shape (B, 1, 3), got {global_rvc.shape}"
            )
        if finger_rvc.ndim != 3 or finger_rvc.shape[1:] != (15, 3):
            raise ValueError(
                f"Expected finger_rvc shape (B, 15, 3), got {finger_rvc.shape}"
            )
        global_rmt = self.batch_rodrigues(global_rvc.reshape(-1, 3)).reshape(
            -1, 1, 3, 3
        )
        finger_rmt = self.batch_rodrigues(finger_rvc.reshape(-1, 3)).reshape(
            -1, 15, 3, 3
        )
        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def batch_rodrigues(rotation_vector: FloatArray) -> FloatArray:
        """Convert batched axis-angle vectors to rotation matrices."""
        rotation_vector = np.asarray(rotation_vector, dtype=np.float32)
        angle = np.linalg.norm(
            rotation_vector + np.float32(1e-8), axis=1, keepdims=True
        )
        axis = rotation_vector / (angle + np.float32(1e-8))
        cos_angle = np.cos(angle)[..., None]
        sin_angle = np.sin(angle)[..., None]
        rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
        zeros = np.zeros_like(rx)
        skew = np.stack(
            [
                np.stack([zeros, -rz, ry], axis=1),
                np.stack([rz, zeros, -rx], axis=1),
                np.stack([-ry, rx, zeros], axis=1),
            ],
            axis=1,
        )
        identity = np.broadcast_to(
            np.eye(3, dtype=np.float32), (rotation_vector.shape[0], 3, 3)
        )
        return (
            identity
            + sin_angle * skew
            + (np.float32(1.0) - cos_angle) * (skew @ skew)
        ).astype(np.float32, copy=False)


class NumpyRotQuaternionManolayer(NumpyManoBasic):
    """NumPy MANO layer accepting quaternions in ``(w, x, y, z)`` order."""

    def __call__(
        self,
        global_quat: FloatArray,
        finger_quat: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Call :meth:`forward` with quaternion inputs."""
        return self.forward(global_quat, finger_quat, shape, trans)

    def name(self) -> str:
        """Return the layer name used in logs and registries."""
        return "NumpyRotQuaternionManolayer"

    def forward(  # type: ignore[override]
        self,
        global_quat: FloatArray,
        finger_quat: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Convert quaternion inputs and run the MANO forward path."""
        global_quat = np.asarray(global_quat, dtype=np.float32)
        finger_quat = np.asarray(finger_quat, dtype=np.float32)
        if global_quat.ndim != 3 or global_quat.shape[1:] != (1, 4):
            raise ValueError(
                f"Expected global_quat shape (B, 1, 4), got {global_quat.shape}"
            )
        if finger_quat.ndim != 3 or finger_quat.shape[1:] != (15, 4):
            raise ValueError(
                f"Expected finger_quat shape (B, 15, 4), got {finger_quat.shape}"
            )
        global_rmt = self.quat2rmt(global_quat).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat).reshape(-1, 15, 3, 3)
        return super().forward(global_rmt, finger_rmt, shape, trans)

    def forward_joints(  # type: ignore[override]
        self,
        global_quat: FloatArray,
        finger_quat: FloatArray,
        shape: FloatArray,
        trans: FloatArray | None = None,
    ) -> FloatArray:
        """Convert quaternion inputs and run the joints-only path."""
        global_quat = np.asarray(global_quat, dtype=np.float32)
        finger_quat = np.asarray(finger_quat, dtype=np.float32)
        if global_quat.ndim != 3 or global_quat.shape[1:] != (1, 4):
            raise ValueError(
                f"Expected global_quat shape (B, 1, 4), got {global_quat.shape}"
            )
        if finger_quat.ndim != 3 or finger_quat.shape[1:] != (15, 4):
            raise ValueError(
                f"Expected finger_quat shape (B, 15, 4), got {finger_quat.shape}"
            )
        global_rmt = self.quat2rmt(global_quat).reshape(-1, 1, 3, 3)
        finger_rmt = self.quat2rmt(finger_quat).reshape(-1, 15, 3, 3)
        return super().forward_joints(global_rmt, finger_rmt, shape, trans)

    @staticmethod
    def quat2rmt(quaternion: FloatArray) -> FloatArray:
        """Convert quaternions in ``(w, x, y, z)`` order to matrices."""
        quaternion = np.asarray(quaternion, dtype=np.float32)
        real, i, j, k = np.moveaxis(quaternion, -1, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            two_s = 2.0 / np.sum(quaternion * quaternion, axis=-1)
            matrix = np.stack(
                [
                    1 - two_s * (j * j + k * k),
                    two_s * (i * j - k * real),
                    two_s * (i * k + j * real),
                    two_s * (i * j + k * real),
                    1 - two_s * (i * i + k * k),
                    two_s * (j * k - i * real),
                    two_s * (i * k - j * real),
                    two_s * (j * k + i * real),
                    1 - two_s * (i * i + j * j),
                ],
                axis=-1,
            )
        return matrix.reshape(quaternion.shape[:-1] + (3, 3))
