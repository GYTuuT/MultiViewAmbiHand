from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar, cast

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from kornia.color import hsv_to_rgb, rgb_to_hsv
    from kornia.geometry.transform import warp_affine
except ImportError as e:
    raise ImportError(
        "kornia is required for GPU-accelerated augmentation. "
        "Please install it with: pip install kornia"
    ) from e


__all__ = [
    "AugmentStateGPU",
    "AugmentOpGPU",
    "AugmentPipelineGPU",
    "SequenceAugmentorGPU",
    "Transform2DUtilsGPU",
    "CropResizeOpGPU",
    "GeometricOpGPU",
    "ImageDegradationOpGPU",
    "ColorOpGPU",
    "NoiseOpGPU",
    "NoiseKind",
    "build_default_pipeline_gpu",
]


# =====================================================================================
# Core Data Structures
# =====================================================================================


@dataclass
class AugmentStateGPU:
    """GPU-accelerated state container holding image data, annotations, and the shared RNG."""

    image: Tensor  # (B, H, W, 3) or (H, W, 3) for single image, uint8
    pts2d: Tensor | None = None  # (B, N, 2) or (N, 2), float32
    pts3d: Tensor | None = None  # (B, N, 3) or (N, 3), float32
    global_rotation: Tensor | None = None  # (B, 3, 3) or (3, 3), float32
    cam_K: Tensor | None = None  # (B, 3, 3) or (3, 3), float32
    extras: dict[str, Any] = field(
        default_factory=dict
    )  # For storing any additional info needed by transforms
    generator: torch.Generator | None = None
    device: torch.device | None = None

    def __post_init__(self):
        """Ensure device is set from image tensor if not provided."""
        if self.device is None and isinstance(self.image, Tensor):
            self.device = self.image.device
        if self.generator is None:
            self.generator = torch.Generator(device=self.device)

    def clone(self, **overrides: Any) -> AugmentStateGPU:
        """Return a shallow copy with selected fields overridden."""
        data = {
            "image": self.image,
            "pts2d": self.pts2d,
            "pts3d": self.pts3d,
            "global_rotation": self.global_rotation,
            "cam_K": self.cam_K,
            "extras": dict(self.extras),
            "generator": self.generator,
            "device": self.device,
        }
        data.update(overrides)
        return AugmentStateGPU(**data)

    def ensure_batch_dim(self) -> AugmentStateGPU:
        """Ensure all tensors have batch dimension."""
        image = self.image
        if image.ndim == 3:
            image = image.unsqueeze(0)

        pts2d = self.pts2d
        if pts2d is not None and pts2d.ndim == 2:
            pts2d = pts2d.unsqueeze(0)

        pts3d = self.pts3d
        if pts3d is not None and pts3d.ndim == 2:
            pts3d = pts3d.unsqueeze(0)

        global_rotation = self.global_rotation
        if global_rotation is not None and global_rotation.ndim == 2:
            global_rotation = global_rotation.unsqueeze(0)

        cam_K = self.cam_K
        if cam_K is not None and cam_K.ndim == 2:
            cam_K = cam_K.unsqueeze(0)

        return self.clone(
            image=image,
            pts2d=pts2d,
            pts3d=pts3d,
            global_rotation=global_rotation,
            cam_K=cam_K,
        )

    def squeeze_batch_dim(self) -> AugmentStateGPU:
        """Remove batch dimension if batch size is 1."""
        image = self.image
        if image.ndim == 4 and image.shape[0] == 1:
            image = image.squeeze(0)

        pts2d = self.pts2d
        if pts2d is not None and pts2d.ndim == 3 and pts2d.shape[0] == 1:
            pts2d = pts2d.squeeze(0)

        pts3d = self.pts3d
        if pts3d is not None and pts3d.ndim == 3 and pts3d.shape[0] == 1:
            pts3d = pts3d.squeeze(0)

        global_rotation = self.global_rotation
        if (
            global_rotation is not None
            and global_rotation.ndim == 3
            and global_rotation.shape[0] == 1
        ):
            global_rotation = global_rotation.squeeze(0)

        cam_K = self.cam_K
        if cam_K is not None and cam_K.ndim == 3 and cam_K.shape[0] == 1:
            cam_K = cam_K.squeeze(0)

        return self.clone(
            image=image,
            pts2d=pts2d,
            pts3d=pts3d,
            global_rotation=global_rotation,
            cam_K=cam_K,
        )


@dataclass(frozen=True)
class FieldRuleGPU:
    """Simple validation rule applied to fields inside an AugmentStateGPU."""

    name: str
    shape: tuple[int, ...] | None = None
    dtype: torch.dtype | None = None
    optional: bool = True


class InputValidatorGPU:
    """Lightweight input validator to surface malformed inputs early."""

    def __init__(self, rules: Iterable[FieldRuleGPU]):
        self.rules = list(rules)

    def validate(self, state: AugmentStateGPU) -> None:
        missing: list[str] = []
        mismatch: list[str] = []

        for rule in self.rules:
            value = getattr(state, rule.name)

            if value is None:
                if not rule.optional:
                    missing.append(rule.name)
                continue

            if not isinstance(value, Tensor):
                mismatch.append(f"{rule.name}: expect Tensor, got {type(value)}")
                continue

            if rule.shape is not None and len(rule.shape) != value.ndim:
                mismatch.append(
                    f"{rule.name}: expect {len(rule.shape)}D, got {value.ndim}D"
                )
            elif rule.shape is not None:
                for idx, (exp, got) in enumerate(zip(rule.shape, value.shape)):
                    if exp != -1 and exp != got:
                        mismatch.append(
                            f"{rule.name}: dim {idx} expect {exp}, got {got}"
                        )
                        break

            if rule.dtype is not None and value.dtype != rule.dtype:
                mismatch.append(
                    f"{rule.name}: dtype expect {rule.dtype}, got {value.dtype}"
                )

        errors: list[str] = []
        if missing:
            errors.append(f"Missing required fields: {missing}")
        if mismatch:
            errors.append(
                "Fields do not match specification: " + "; ".join(mismatch)
            )

        if errors:
            raise ValueError("; ".join(errors))


# =====================================================================================
# Transform Base Classes
# =====================================================================================


@dataclass(frozen=True)
class BaseParamsGPU:
    apply: Tensor  # (B,) bool tensor indicating which samples to apply


P = TypeVar("P", bound="BaseParamsGPU")


class AugmentOpGPU(Generic[P]):
    """Abstract base class for all GPU-accelerated augmentation operators."""

    probability: float
    validator: InputValidatorGPU | None

    def __init__(
        self, probability: float = 1.0, validator: InputValidatorGPU | None = None
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability must be within [0, 1], got {probability}")
        self.probability = probability
        self.validator = validator

    def sample(self, state: AugmentStateGPU) -> P:
        raise NotImplementedError

    def apply(self, state: AugmentStateGPU, params: P) -> AugmentStateGPU:
        raise NotImplementedError

    def _should_apply(self, state: AugmentStateGPU) -> Tensor:
        """Return a boolean tensor indicating which samples should be augmented."""
        batch_size = state.image.shape[0] if state.image.ndim == 4 else 1
        device = state.device
        if device is None:
            device = state.image.device
        return (
            torch.rand(batch_size, generator=state.generator, device=device)
            < self.probability
        )

    def _validate(self, state: AugmentStateGPU) -> None:
        if self.validator is not None:
            self.validator.validate(state)


# =====================================================================================
# Utility Functions
# =====================================================================================


class Transform2DUtilsGPU:
    """Utility helpers for 2D homogeneous coordinate transforms on GPU."""

    @staticmethod
    def apply(points: Tensor, matrix: Tensor) -> Tensor:
        """Apply 2D affine transform to points.

        Args:
            points: (B, N, 2) or (N, 2) tensor of 2D points
            matrix: (B, 2, 3) or (2, 3) affine transformation matrix

        Returns:
            Transformed points with same shape as input
        """
        if points.numel() == 0:
            return points

        # Ensure batch dimension
        if points.ndim == 2:
            points = points.unsqueeze(0)
            matrix = matrix.unsqueeze(0) if matrix.ndim == 2 else matrix
            squeeze_output = True
        else:
            squeeze_output = False
            if matrix.ndim == 2:
                matrix = matrix.unsqueeze(0).expand(points.shape[0], -1, -1)

        # Extract translation
        translation = matrix[:, :, 2:3]  # (B, 2, 1)

        # Apply linear part: points @ linear_part.T
        # points: (B, N, 2), linear_part: (B, 2, 2)
        linear_part = matrix[:, :, :2]  # (B, 2, 2)
        transformed = torch.bmm(
            points, linear_part.transpose(1, 2)
        )  # (B, N, 2) @ (B, 2, 2) = (B, N, 2)
        # Broadcast translation: (B, 2, 1) -> (B, 1, 2) -> (B, N, 2)
        translation_broadcast = translation.transpose(1, 2).expand(
            -1, points.shape[1], -1
        )  # (B, N, 2)
        transformed = transformed + translation_broadcast  # (B, N, 2)

        if squeeze_output:
            transformed = transformed.squeeze(0)

        return transformed

    @staticmethod
    def rotation(angle_rad: float | Tensor) -> Tensor:
        """Create 2D rotation matrix.

        Args:
            angle_rad: scalar or (B,) tensor of rotation angles in radians

        Returns:
            (B, 3, 3) or (3, 3) rotation matrix
        """
        if isinstance(angle_rad, (int, float)):
            cos_a = torch.cos(torch.tensor(angle_rad, dtype=torch.float32))
            sin_a = torch.sin(torch.tensor(angle_rad, dtype=torch.float32))
            return torch.tensor(
                [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
        else:
            # Batch version
            device = angle_rad.device
            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            batch_size = angle_rad.shape[0]
            matrix = torch.zeros(
                batch_size, 3, 3, dtype=torch.float32, device=device
            )
            matrix[:, 0, 0] = cos_a
            matrix[:, 0, 1] = -sin_a
            matrix[:, 1, 0] = sin_a
            matrix[:, 1, 1] = cos_a
            matrix[:, 2, 2] = 1.0
            return matrix

    @staticmethod
    def translation(tx: float | Tensor, ty: float | Tensor) -> Tensor:
        """Create 2D translation matrix.

        Args:
            tx: scalar or (B,) tensor of x translation
            ty: scalar or (B,) tensor of y translation

        Returns:
            (B, 3, 3) or (3, 3) translation matrix
        """
        if isinstance(tx, (int, float)) and isinstance(ty, (int, float)):
            return torch.tensor(
                [[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
        else:
            # Batch version
            # Ensure at least one is a tensor to get shape/device
            if isinstance(tx, (int, float)) and isinstance(ty, Tensor):
                tx = torch.full(
                    (ty.shape[0],), float(tx), dtype=torch.float32, device=ty.device
                )
            elif isinstance(ty, (int, float)) and isinstance(tx, Tensor):
                ty = torch.full(
                    (tx.shape[0],), float(ty), dtype=torch.float32, device=tx.device
                )
            elif isinstance(tx, (int, float)) and isinstance(ty, (int, float)):
                raise ValueError(
                    "At least one of tx or ty must be a Tensor for batch processing"
                )

            # At this point, at least one of tx or ty is a Tensor
            assert isinstance(tx, Tensor) or isinstance(ty, Tensor)
            tx_tensor: Tensor = cast(Tensor, tx if isinstance(tx, Tensor) else ty)
            device = tx_tensor.device
            batch_size = tx_tensor.shape[0]
            matrix = torch.zeros(
                batch_size, 3, 3, dtype=torch.float32, device=device
            )
            matrix[:, 0, 0] = 1.0
            matrix[:, 1, 1] = 1.0
            matrix[:, 2, 2] = 1.0
            matrix[:, 0, 2] = tx
            matrix[:, 1, 2] = ty
            return matrix

    @staticmethod
    def scale(sx: float | Tensor, sy: float | Tensor) -> Tensor:
        """Create 2D scale matrix.

        Args:
            sx: scalar or (B,) tensor of x scale
            sy: scalar or (B,) tensor of y scale

        Returns:
            (B, 3, 3) or (3, 3) scale matrix
        """
        if isinstance(sx, (int, float)) and isinstance(sy, (int, float)):
            return torch.tensor(
                [[float(sx), 0.0, 0.0], [0.0, float(sy), 0.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
        else:
            # Batch version
            # Ensure at least one is a tensor to get shape/device
            if isinstance(sx, (int, float)) and isinstance(sy, Tensor):
                sx = torch.full(
                    (sy.shape[0],), float(sx), dtype=torch.float32, device=sy.device
                )
            elif isinstance(sy, (int, float)) and isinstance(sx, Tensor):
                sy = torch.full(
                    (sx.shape[0],), float(sy), dtype=torch.float32, device=sx.device
                )
            elif isinstance(sx, (int, float)) and isinstance(sy, (int, float)):
                raise ValueError(
                    "At least one of sx or sy must be a Tensor for batch processing"
                )

            # At this point, at least one of sx or sy is a Tensor
            assert isinstance(sx, Tensor) or isinstance(sy, Tensor)
            sx_tensor: Tensor = cast(Tensor, sx if isinstance(sx, Tensor) else sy)
            device = sx_tensor.device
            batch_size = sx_tensor.shape[0]
            matrix = torch.zeros(
                batch_size, 3, 3, dtype=torch.float32, device=device
            )
            matrix[:, 0, 0] = sx
            matrix[:, 1, 1] = sy
            matrix[:, 2, 2] = 1.0
            return matrix


# =====================================================================================
# Augmentation Operators
# =====================================================================================


@dataclass(frozen=True)
class CropResizeParamsGPU(BaseParamsGPU):
    target_size: tuple[int, int]
    bbox_expansion: float


class CropResizeOpGPU(AugmentOpGPU):
    """GPU-accelerated crop around keypoints and resize to target resolution."""

    def __init__(
        self, target_size: tuple[int, int] = (256, 256), bbox_expansion: float = 1.2
    ):
        super().__init__(
            probability=1.0,
            validator=InputValidatorGPU(
                [
                    FieldRuleGPU(
                        "image",
                        shape=(-1, -1, -1, 3),
                        dtype=torch.uint8,
                        optional=False,
                    ),
                    FieldRuleGPU(
                        "pts2d",
                        shape=(-1, -1, 2),
                        dtype=torch.float32,
                        optional=True,
                    ),
                    FieldRuleGPU(
                        "cam_K", shape=(-1, 3, 3), dtype=torch.float32, optional=True
                    ),
                ]
            ),
        )
        if bbox_expansion <= 0:
            raise ValueError("bbox_expansion must be greater than 0")
        self.target_size = target_size
        self.bbox_expansion = bbox_expansion

    def sample(self, state: AugmentStateGPU) -> CropResizeParamsGPU:
        batch_size = state.image.shape[0] if state.image.ndim == 4 else 1
        device = state.device if state.device is not None else state.image.device
        apply = torch.ones(batch_size, dtype=torch.bool, device=device)
        return CropResizeParamsGPU(
            apply=apply,
            target_size=self.target_size,
            bbox_expansion=self.bbox_expansion,
        )

    def apply(
        self, state: AugmentStateGPU, params: CropResizeParamsGPU
    ) -> AugmentStateGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device

        self._validate(state)
        image = state.image  # (B, H, W, 3)

        # Convert to (B, C, H, W) for kornia
        image_chw = image.permute(0, 3, 1, 2).float()  # (B, 3, H, W)

        # Check if we have keypoints
        has_keypoints = state.pts2d is not None and state.pts2d.numel() > 0

        if not has_keypoints:
            # Simple resize
            resized = F.interpolate(
                image_chw,
                size=params.target_size,
                mode="bilinear",
                align_corners=False,
            )  # (B, 3, H', W')
            resized = (
                resized.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)
            )  # (B, H', W', 3)

            cam_K = None
            if state.cam_K is not None:
                h, w = image.shape[1:3]
                sx = params.target_size[0] / float(w)
                sy = params.target_size[1] / float(h)
                # Handle both single and batch cases
                if state.cam_K.ndim == 2:
                    scale_mat = Transform2DUtilsGPU.scale(sx, sy)
                    if scale_mat.ndim == 3:
                        scale_mat = scale_mat.squeeze(0)
                    cam_K = torch.matmul(scale_mat[:3, :3], state.cam_K)
                else:
                    # Batch case: (B, 3, 3)
                    scale_mat = Transform2DUtilsGPU.scale(
                        torch.full(
                            (batch_size,), sx, dtype=torch.float32, device=device
                        ),
                        torch.full(
                            (batch_size,), sy, dtype=torch.float32, device=device
                        ),
                    )  # (B, 3, 3)
                    cam_K = torch.bmm(scale_mat[:, :3, :3], state.cam_K)  # (B, 3, 3)

            return state.clone(image=resized, cam_K=cam_K)

        # Compute bbox for each sample in batch
        pts2d = state.pts2d  # (B, N, 2)
        if pts2d is None:
            raise ValueError("pts2d is required for crop resize with keypoints")
        bboxes = self._compute_bbox_batch(pts2d, params.bbox_expansion)  # (B, 4)

        # Generate crop matrices
        crop_matrices = self._crop_matrix_batch(
            bboxes, params.target_size, device
        )  # (B, 2, 3)

        # Apply warp using kornia
        warped = warp_affine(
            image_chw,
            crop_matrices,
            dsize=params.target_size,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B, 3, H', W')
        warped = (
            warped.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)
        )  # (B, H', W', 3)

        # Transform points
        if pts2d is not None:
            pts2d_transformed = Transform2DUtilsGPU.apply(pts2d, crop_matrices)
        else:
            pts2d_transformed = None

        # Update camera matrix
        cam_K = None
        if state.cam_K is not None:
            # Convert crop_matrix to 3x3
            crop_matrix_3x3 = torch.zeros(
                batch_size, 3, 3, dtype=torch.float32, device=device
            )
            crop_matrix_3x3[:, :2, :] = crop_matrices
            crop_matrix_3x3[:, 2, 2] = 1.0
            cam_K = torch.bmm(crop_matrix_3x3, state.cam_K)

        extras = dict(state.extras)
        extras["crop_transform"] = crop_matrices

        return state.clone(
            image=warped, pts2d=pts2d_transformed, cam_K=cam_K, extras=extras
        )

    @staticmethod
    def _compute_bbox_batch(points: Tensor, expansion: float) -> Tensor:
        """Compute bounding boxes for batch of point sets.

        Args:
            points: (B, N, 2) tensor
            expansion: expansion factor

        Returns:
            (B, 4) tensor of [center_x, center_y, width, height]
        """
        x_min = points[:, :, 0].min(dim=1)[0]  # (B,)
        y_min = points[:, :, 1].min(dim=1)[0]  # (B,)
        x_max = points[:, :, 0].max(dim=1)[0]  # (B,)
        y_max = points[:, :, 1].max(dim=1)[0]  # (B,)

        center_x = 0.5 * (x_min + x_max)
        center_y = 0.5 * (y_min + y_max)
        width = (x_max - x_min) * expansion
        height = (y_max - y_min) * expansion
        edge = torch.maximum(width, height)

        return torch.stack(
            [center_x - 0.5 * edge, center_y - 0.5 * edge, edge, edge], dim=1
        )

    @staticmethod
    def _crop_matrix_batch(
        bbox: Tensor, target_size: tuple[int, int], device: torch.device
    ) -> Tensor:
        """Generate crop matrices for batch.

        Args:
            bbox: (B, 4) tensor of [tx, ty, width, height]
            target_size: (W, H) target size
            device: device for output

        Returns:
            (B, 2, 3) affine transformation matrices
        """
        batch_size = bbox.shape[0]
        tx, ty, bw, bh = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]

        translate = Transform2DUtilsGPU.translation(-tx, -ty)  # (B, 3, 3)
        scale = Transform2DUtilsGPU.scale(
            target_size[0] / torch.clamp(bw, min=1.0),
            target_size[1] / torch.clamp(bh, min=1.0),
        )  # (B, 3, 3)

        # Compose: scale @ translate
        full_matrix = torch.bmm(scale, translate)  # (B, 3, 3)
        return full_matrix[:, :2, :]  # (B, 2, 3)


@dataclass(frozen=True)
class GeometricParamsGPU(BaseParamsGPU):
    scale: Tensor  # (B,)
    rotation_angle: Tensor  # (B,)
    translation_x: Tensor  # (B,)
    translation_y: Tensor  # (B,)


class GeometricOpGPU(AugmentOpGPU):
    """GPU-accelerated rotation, scaling, and translation."""

    def __init__(
        self,
        probability: float = 0.9,
        scale_range: tuple[float, float] = (0.85, 1.15),
        rotation_factor: float = 1.0,
        translation_factor: float = 0.125,
    ):
        super().__init__(
            probability=probability,
            validator=InputValidatorGPU(
                [
                    FieldRuleGPU(
                        "image",
                        shape=(-1, -1, -1, 3),
                        dtype=torch.uint8,
                        optional=False,
                    ),
                    FieldRuleGPU(
                        "pts2d",
                        shape=(-1, -1, 2),
                        dtype=torch.float32,
                        optional=True,
                    ),
                    FieldRuleGPU(
                        "pts3d",
                        shape=(-1, -1, 3),
                        dtype=torch.float32,
                        optional=True,
                    ),
                    FieldRuleGPU(
                        "global_rotation",
                        shape=(-1, 3, 3),
                        dtype=torch.float32,
                        optional=True,
                    ),
                    FieldRuleGPU(
                        "cam_K", shape=(-1, 3, 3), dtype=torch.float32, optional=True
                    ),
                ]
            ),
        )
        self.scale_range = scale_range
        self.rotation_factor = rotation_factor
        self.translation_factor = translation_factor

    def sample(self, state: AugmentStateGPU) -> GeometricParamsGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device
        generator = state.generator

        apply = self._should_apply(state)  # (B,)

        # Sample parameters for all samples, but only use where apply=True
        scale = torch.empty(batch_size, dtype=torch.float32, device=device)
        rotation_angle = torch.empty(batch_size, dtype=torch.float32, device=device)
        translation_x = torch.empty(batch_size, dtype=torch.float32, device=device)
        translation_y = torch.empty(batch_size, dtype=torch.float32, device=device)

        # Uniform scale
        scale.uniform_(self.scale_range[0], self.scale_range[1], generator=generator)
        # Normal rotation
        rotation_angle.normal_(0.0, 0.4 * self.rotation_factor, generator=generator)
        # Normal translation
        translation_x.normal_(
            0.0, 0.4 * self.translation_factor, generator=generator
        )
        translation_y.normal_(
            0.0, 0.4 * self.translation_factor, generator=generator
        )

        # Set to identity where not applying
        scale = torch.where(apply, scale, torch.ones_like(scale))
        rotation_angle = torch.where(
            apply, rotation_angle, torch.zeros_like(rotation_angle)
        )
        translation_x = torch.where(
            apply, translation_x, torch.zeros_like(translation_x)
        )
        translation_y = torch.where(
            apply, translation_y, torch.zeros_like(translation_y)
        )

        return GeometricParamsGPU(
            apply=apply,
            scale=scale,
            rotation_angle=rotation_angle,
            translation_x=translation_x,
            translation_y=translation_y,
        )

    def apply(
        self, state: AugmentStateGPU, params: GeometricParamsGPU
    ) -> AugmentStateGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device

        self._validate(state)

        image = state.image  # (B, H, W, 3)
        h, w = image.shape[1:3]
        center_x, center_y = w / 2.0, h / 2.0

        # Build transformation matrices for each sample
        center_to_origin = Transform2DUtilsGPU.translation(
            torch.full((batch_size,), -center_x, dtype=torch.float32, device=device),
            torch.full((batch_size,), -center_y, dtype=torch.float32, device=device),
        )  # (B, 3, 3)

        origin_to_center = Transform2DUtilsGPU.translation(
            torch.full((batch_size,), center_x, dtype=torch.float32, device=device),
            torch.full((batch_size,), center_y, dtype=torch.float32, device=device),
        )  # (B, 3, 3)

        scale_matrix = Transform2DUtilsGPU.scale(
            params.scale, params.scale
        )  # (B, 3, 3)
        rotation_matrix = Transform2DUtilsGPU.rotation(
            params.rotation_angle
        )  # (B, 3, 3)
        translation_matrix = Transform2DUtilsGPU.translation(
            params.translation_x * w, params.translation_y * h
        )  # (B, 3, 3)

        # Compose: origin_to_center @ translation @ rotation @ scale @ center_to_origin
        full_matrix = torch.bmm(origin_to_center, translation_matrix)
        full_matrix = torch.bmm(full_matrix, rotation_matrix)
        full_matrix = torch.bmm(full_matrix, scale_matrix)
        full_matrix = torch.bmm(full_matrix, center_to_origin)  # (B, 3, 3)

        # Camera matrix (without rotation for 3D points)
        camera_matrix = torch.bmm(origin_to_center, translation_matrix)
        camera_matrix = torch.bmm(camera_matrix, scale_matrix)
        camera_matrix = torch.bmm(camera_matrix, center_to_origin)  # (B, 3, 3)

        # Convert image to (B, C, H, W) for kornia
        image_chw = image.permute(0, 3, 1, 2).float()  # (B, 3, H, W)

        # Apply warp
        warped = warp_affine(
            image_chw,
            full_matrix[:, :2, :],  # (B, 2, 3)
            dsize=(h, w),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B, 3, H, W)

        warped = (
            warped.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)
        )  # (B, H, W, 3)

        # Transform 2D points
        pts2d = None
        if state.pts2d is not None:
            pts2d = Transform2DUtilsGPU.apply(state.pts2d, full_matrix[:, :2, :])

        # Transform 3D points (rotation only)
        pts3d = None
        if state.pts3d is not None:
            rot3d = rotation_matrix[:, :3, :3]  # (B, 3, 3)
            pts3d = torch.bmm(state.pts3d, rot3d.transpose(1, 2))  # (B, N, 3)

        # Update global rotation
        global_rotation = None
        if state.global_rotation is not None:
            rot3d = rotation_matrix[:, :3, :3]  # (B, 3, 3)
            global_rotation = torch.bmm(rot3d, state.global_rotation)

        # Update camera matrix
        cam_K = None
        if state.cam_K is not None:
            cam_K = torch.bmm(camera_matrix, state.cam_K)

        extras = dict(state.extras)
        extras["geometric_transform"] = full_matrix

        return state.clone(
            image=warped,
            pts2d=pts2d,
            pts3d=pts3d,
            global_rotation=global_rotation,
            cam_K=cam_K,
            extras=extras,
        )


@dataclass(frozen=True)
class ImageDegradationParamsGPU(BaseParamsGPU):
    random_erasing: Tensor  # (B,)
    erasing_seed: Tensor | None  # (B,) int64
    motion_blur: Tensor  # (B,)
    blur_seed: Tensor | None  # (B,) int64


class ImageDegradationOpGPU(AugmentOpGPU):
    """GPU-accelerated random erasing and motion blur."""

    MAX_ERASING_ATTEMPTS = 100

    def __init__(
        self,
        probability: float = 0.5,
        erasing_probability: float = 0.5,
        motion_blur_probability: float = 0.5,
    ):
        super().__init__(
            probability=probability,
            validator=InputValidatorGPU(
                [
                    FieldRuleGPU(
                        "image",
                        shape=(-1, -1, -1, 3),
                        dtype=torch.uint8,
                        optional=False,
                    )
                ]
            ),
        )
        self.erasing_probability = erasing_probability
        self.motion_blur_probability = motion_blur_probability

    def sample(self, state: AugmentStateGPU) -> ImageDegradationParamsGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device
        generator = state.generator

        apply = self._should_apply(state)  # (B,)

        random_erasing = (
            torch.rand(batch_size, generator=generator, device=device)
            < self.erasing_probability
        )
        motion_blur = (
            torch.rand(batch_size, generator=generator, device=device)
            < self.motion_blur_probability
        )

        # Only apply if parent probability allows
        random_erasing = random_erasing & apply
        motion_blur = motion_blur & apply

        erasing_seed = None
        if random_erasing.any():
            erasing_seed = torch.randint(
                0,
                2**32,
                (batch_size,),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
            erasing_seed = torch.where(
                random_erasing, erasing_seed, torch.zeros_like(erasing_seed)
            )

        blur_seed = None
        if motion_blur.any():
            blur_seed = torch.randint(
                0,
                2**32,
                (batch_size,),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
            blur_seed = torch.where(
                motion_blur, blur_seed, torch.zeros_like(blur_seed)
            )

        return ImageDegradationParamsGPU(
            apply=apply,
            random_erasing=random_erasing,
            erasing_seed=erasing_seed,
            motion_blur=motion_blur,
            blur_seed=blur_seed,
        )

    def apply(
        self, state: AugmentStateGPU, params: ImageDegradationParamsGPU
    ) -> AugmentStateGPU:
        if not params.apply.any():
            return state

        state = state.ensure_batch_dim()
        self._validate(state)

        image = state.image.float()  # (B, H, W, 3)

        # Apply random erasing
        if params.random_erasing.any() and params.erasing_seed is not None:
            image = self._random_erasing_batch(
                image, params.random_erasing, params.erasing_seed
            )

        # Apply motion blur
        if params.motion_blur.any() and params.blur_seed is not None:
            image = self._motion_blur_batch(
                image, params.motion_blur, params.blur_seed
            )

        image = image.clamp(0, 255).to(torch.uint8)
        return state.clone(image=image)

    def _random_erasing_batch(
        self,
        image: Tensor,
        mask: Tensor,
        seeds: Tensor,
        area_range: tuple[float, float] = (0.02, 0.2),
        aspect_ratio_range: tuple[float, float] = (0.3, 3.3),
    ) -> Tensor:
        """Apply random erasing to batch of images."""
        batch_size, h, w, c = image.shape
        device = image.device
        result = image.clone()

        for b in range(batch_size):
            if not mask[b]:
                continue

            # Create generator from seed
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seeds[b].item()))

            area = h * w
            for _ in range(self.MAX_ERASING_ATTEMPTS):
                target_area = (
                    torch.empty(1, device=device)
                    .uniform_(*area_range, generator=gen)
                    .item()
                    * area
                )
                aspect_ratio = (
                    torch.empty(1, device=device)
                    .uniform_(*aspect_ratio_range, generator=gen)
                    .item()
                )

                erase_h = int(round((target_area * aspect_ratio) ** 0.5))
                erase_w = int(round((target_area / aspect_ratio) ** 0.5))

                if erase_w < w and erase_h < h:
                    x = int(
                        torch.randint(
                            0, w - erase_w + 1, (1,), generator=gen, device=device
                        ).item()
                    )
                    y = int(
                        torch.randint(
                            0, h - erase_h + 1, (1,), generator=gen, device=device
                        ).item()
                    )
                    patch = torch.randint(
                        0,
                        256,
                        (erase_h, erase_w, c),
                        dtype=torch.float32,
                        generator=gen,
                        device=device,
                    )
                    result[b, y : y + erase_h, x : x + erase_w] = patch
                    break

        return result

    def _motion_blur_batch(
        self, image: Tensor, mask: Tensor, seeds: Tensor, max_kernel_size: int = 15
    ) -> Tensor:
        """Apply motion blur to batch of images."""
        batch_size = image.shape[0]
        device = image.device
        result = image.clone()

        # Convert to (B, C, H, W) for convolution
        image_chw = image.permute(0, 3, 1, 2)  # (B, 3, H, W)

        for b in range(batch_size):
            if not mask[b]:
                continue

            # Create generator from seed
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seeds[b].item()))

            kernel_size = int(
                torch.randint(
                    3, max_kernel_size + 1, (1,), generator=gen, device=device
                ).item()
            )
            if kernel_size % 2 == 0:
                kernel_size += 1

            angle = (
                torch.empty(1, device=device).uniform_(0, 180, generator=gen).item()
            )
            angle_rad = torch.tensor(angle, device=device) * (torch.pi / 180.0)

            # Create motion blur kernel
            kernel = torch.zeros(
                kernel_size, kernel_size, dtype=torch.float32, device=device
            )
            cx = kernel_size // 2
            dx, dy = torch.cos(angle_rad), torch.sin(angle_rad)

            for i in range(kernel_size):
                x = int(cx + (i - cx) * dx.item())
                y = int(cx + (i - cx) * dy.item())
                if 0 <= x < kernel_size and 0 <= y < kernel_size:
                    kernel[y, x] = 1.0

            norm = kernel.sum()
            if norm > 0:
                kernel /= norm
            else:
                kernel[cx, cx] = 1.0

            # Apply convolution
            kernel = kernel.view(1, 1, kernel_size, kernel_size).expand(
                3, -1, -1, -1
            )  # (3, 1, k, k)
            kernel = kernel.unsqueeze(0)  # (1, 3, 1, k, k)

            img_b = image_chw[b : b + 1]  # (1, 3, H, W)
            # Grouped convolution: each channel separately
            blurred = torch.zeros_like(img_b)
            for c in range(3):
                blurred[0, c] = F.conv2d(
                    img_b[:, c : c + 1],
                    kernel[0, c : c + 1],
                    padding=kernel_size // 2,
                ).squeeze(1)

            result[b] = blurred.permute(0, 2, 3, 1).squeeze(0)  # (H, W, 3)

        return result


@dataclass(frozen=True)
class ColorParamsGPU(BaseParamsGPU):
    hue_shift: Tensor  # (B,)
    saturation_factor: Tensor  # (B,)
    brightness_factor: Tensor  # (B,)
    contrast_factor: Tensor  # (B,)


class ColorOpGPU(AugmentOpGPU):
    """GPU-accelerated hue, saturation, brightness, and contrast jitter."""

    def __init__(
        self,
        probability: float = 0.8,
        hue_shift_strength: float = 0.05,
        saturation_range: tuple[float, float] = (0.75, 1.25),
        brightness_range: tuple[float, float] = (0.75, 1.25),
        contrast_range: tuple[float, float] = (0.8, 1.2),
    ):
        super().__init__(
            probability=probability,
            validator=InputValidatorGPU(
                [
                    FieldRuleGPU(
                        "image",
                        shape=(-1, -1, -1, 3),
                        dtype=torch.uint8,
                        optional=False,
                    )
                ]
            ),
        )
        self.hue_shift_strength = hue_shift_strength
        self.saturation_range = saturation_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def sample(self, state: AugmentStateGPU) -> ColorParamsGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device
        generator = state.generator

        apply = self._should_apply(state)  # (B,)

        hue_shift = torch.empty(batch_size, dtype=torch.float32, device=device)
        saturation = torch.empty(batch_size, dtype=torch.float32, device=device)
        brightness = torch.empty(batch_size, dtype=torch.float32, device=device)
        contrast = torch.empty(batch_size, dtype=torch.float32, device=device)

        hue_shift.normal_(0.0, 0.4 * self.hue_shift_strength, generator=generator)
        saturation.uniform_(*self.saturation_range, generator=generator)
        brightness.uniform_(*self.brightness_range, generator=generator)
        contrast.uniform_(*self.contrast_range, generator=generator)

        # Set to identity where not applying
        hue_shift = torch.where(apply, hue_shift, torch.zeros_like(hue_shift))
        saturation = torch.where(apply, saturation, torch.ones_like(saturation))
        brightness = torch.where(apply, brightness, torch.ones_like(brightness))
        contrast = torch.where(apply, contrast, torch.ones_like(contrast))

        return ColorParamsGPU(
            apply=apply,
            hue_shift=hue_shift,
            saturation_factor=saturation,
            brightness_factor=brightness,
            contrast_factor=contrast,
        )

    def apply(
        self, state: AugmentStateGPU, params: ColorParamsGPU
    ) -> AugmentStateGPU:
        if not params.apply.any():
            return state

        state = state.ensure_batch_dim()
        self._validate(state)

        image = state.image.float()  # (B, H, W, 3)

        # Apply contrast adjustment
        image = 127.0 + (image - 127.0) * params.contrast_factor.unsqueeze(
            -1
        ).unsqueeze(-1).unsqueeze(-1)
        image = torch.clamp(image, 0.0, 255.0)

        # Convert to HSV
        # kornia expects (B, C, H, W)
        image_chw = image.permute(0, 3, 1, 2) / 255.0  # (B, 3, H, W) in [0, 1]
        image_hsv = rgb_to_hsv(image_chw)  # (B, 3, H, W)

        # Apply HSV adjustments
        batch_size = image_hsv.shape[0]
        hue_shift_scaled = (
            params.hue_shift.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * 180.0
        )
        image_hsv[:, 0:1] = (
            (image_hsv[:, 0:1] * 180.0 + hue_shift_scaled) % 180.0 / 180.0
        )
        image_hsv[:, 1:2] = image_hsv[:, 1:2] * params.saturation_factor.unsqueeze(
            -1
        ).unsqueeze(-1).unsqueeze(-1)
        image_hsv[:, 2:3] = image_hsv[:, 2:3] * params.brightness_factor.unsqueeze(
            -1
        ).unsqueeze(-1).unsqueeze(-1)
        image_hsv = torch.clamp(image_hsv, 0.0, 1.0)

        # Convert back to RGB
        image_rgb = hsv_to_rgb(image_hsv)  # (B, 3, H, W)
        image_rgb = image_rgb.permute(0, 2, 3, 1) * 255.0  # (B, H, W, 3)

        image_rgb = torch.clamp(image_rgb, 0.0, 255.0).to(torch.uint8)
        return state.clone(image=image_rgb)


class NoiseKind(Enum):
    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    POISSON = "poisson"


@dataclass(frozen=True)
class NoiseParamsGPU(BaseParamsGPU):
    kind: Tensor  # (B,) int64 tensor with NoiseKind enum values
    seed: Tensor | None  # (B,) int64
    strength: Tensor | None = None  # (B,)
    amount: Tensor | None = None  # (B,)


class NoiseOpGPU(AugmentOpGPU):
    """GPU-accelerated Gaussian, salt-pepper, and Poisson noise injection."""

    def __init__(
        self,
        probability: float = 0.6,
        noise_kinds: Sequence[NoiseKind] = (
            NoiseKind.GAUSSIAN,
            NoiseKind.SALT_PEPPER,
            NoiseKind.POISSON,
        ),
        gaussian_range: tuple[float, float] = (1.0, 15.0),
        salt_pepper_range: tuple[float, float] = (0.001, 0.01),
    ):
        super().__init__(
            probability=probability,
            validator=InputValidatorGPU(
                [
                    FieldRuleGPU(
                        "image",
                        shape=(-1, -1, -1, 3),
                        dtype=torch.uint8,
                        optional=False,
                    )
                ]
            ),
        )
        if not noise_kinds:
            raise ValueError("noise_kinds must contain at least one noise type")
        self.noise_kinds = tuple(noise_kinds)
        self.gaussian_range = gaussian_range
        self.salt_pepper_range = salt_pepper_range
        self._kind_to_int = {kind: i for i, kind in enumerate(noise_kinds)}

    def sample(self, state: AugmentStateGPU) -> NoiseParamsGPU:
        state = state.ensure_batch_dim()
        batch_size = state.image.shape[0]
        device = state.image.device
        generator = state.generator

        apply = self._should_apply(state)  # (B,)

        # Sample noise kind for each sample
        kind_indices = torch.randint(
            0,
            len(self.noise_kinds),
            (batch_size,),
            generator=generator,
            device=device,
        )
        # kind_indices are already the integer values we need (0, 1, 2, ...)
        kind_values = kind_indices.to(device=device)

        seed = torch.randint(
            0,
            2**32,
            (batch_size,),
            generator=generator,
            device=device,
            dtype=torch.int64,
        )
        seed = torch.where(apply, seed, torch.zeros_like(seed))

        strength = None
        amount = None

        # Sample parameters based on noise kind
        # Check if each noise kind is in the available kinds and get its index
        gaussian_idx = self._kind_to_int.get(NoiseKind.GAUSSIAN, -1)
        salt_pepper_idx = self._kind_to_int.get(NoiseKind.SALT_PEPPER, -1)
        poisson_idx = self._kind_to_int.get(NoiseKind.POISSON, -1)

        gaussian_mask = (
            (kind_values == gaussian_idx)
            if gaussian_idx >= 0
            else torch.zeros(batch_size, dtype=torch.bool, device=device)
        )
        salt_pepper_mask = (
            (kind_values == salt_pepper_idx)
            if salt_pepper_idx >= 0
            else torch.zeros(batch_size, dtype=torch.bool, device=device)
        )

        if gaussian_mask.any():
            strength = torch.empty(batch_size, dtype=torch.float32, device=device)
            strength.uniform_(*self.gaussian_range, generator=generator)
            strength = torch.where(
                gaussian_mask & apply, strength, torch.zeros_like(strength)
            )

        if salt_pepper_mask.any():
            amount = torch.empty(batch_size, dtype=torch.float32, device=device)
            amount.uniform_(*self.salt_pepper_range, generator=generator)
            amount = torch.where(
                salt_pepper_mask & apply, amount, torch.zeros_like(amount)
            )

        return NoiseParamsGPU(
            apply=apply,
            kind=kind_values,
            seed=seed,
            strength=strength,
            amount=amount,
        )

    def apply(
        self, state: AugmentStateGPU, params: NoiseParamsGPU
    ) -> AugmentStateGPU:
        if not params.apply.any() or params.seed is None:
            return state

        state = state.ensure_batch_dim()
        self._validate(state)

        image = state.image.float()  # (B, H, W, 3)
        batch_size, h, w, c = image.shape
        device = image.device

        result = image.clone()

        # Process each noise type separately
        # Get indices for each noise kind (if available)
        gaussian_idx = self._kind_to_int.get(NoiseKind.GAUSSIAN, -1)
        salt_pepper_idx = self._kind_to_int.get(NoiseKind.SALT_PEPPER, -1)
        poisson_idx = self._kind_to_int.get(NoiseKind.POISSON, -1)

        gaussian_mask = (
            (params.kind == gaussian_idx)
            if gaussian_idx >= 0
            else torch.zeros(batch_size, dtype=torch.bool, device=device)
        )
        salt_pepper_mask = (
            (params.kind == salt_pepper_idx)
            if salt_pepper_idx >= 0
            else torch.zeros(batch_size, dtype=torch.bool, device=device)
        )
        poisson_mask = (
            (params.kind == poisson_idx)
            if poisson_idx >= 0
            else torch.zeros(batch_size, dtype=torch.bool, device=device)
        )

        # Gaussian noise
        if gaussian_mask.any() and params.strength is not None:
            for b in range(batch_size):
                if not gaussian_mask[b]:
                    continue
                gen = torch.Generator(device=device)
                gen.manual_seed(int(params.seed[b].item()))
                noise = (
                    torch.randn(h, w, c, generator=gen, device=device)
                    * params.strength[b]
                )
                result[b] = result[b] + noise

        # Salt and pepper noise
        if salt_pepper_mask.any() and params.amount is not None:
            for b in range(batch_size):
                if not salt_pepper_mask[b]:
                    continue
                gen = torch.Generator(device=device)
                gen.manual_seed(int(params.seed[b].item()))
                total_pixels = h * w
                num_salt = int(
                    torch.ceil(params.amount[b] * total_pixels * 0.5).item()
                )
                num_pepper = int(
                    torch.ceil(params.amount[b] * total_pixels * 0.5).item()
                )

                if num_salt > 0:
                    idx = torch.randint(
                        0, total_pixels, (num_salt,), generator=gen, device=device
                    )
                    y = idx // w
                    x = idx % w
                    result[b, y, x] = 255.0

                if num_pepper > 0:
                    idx = torch.randint(
                        0, total_pixels, (num_pepper,), generator=gen, device=device
                    )
                    y = idx // w
                    x = idx % w
                    result[b, y, x] = 0.0

        # Poisson noise
        if poisson_mask.any():
            for b in range(batch_size):
                if not poisson_mask[b]:
                    continue
                gen = torch.Generator(device=device)
                gen.manual_seed(int(params.seed[b].item()))
                vals = 64.0
                result[b] = torch.poisson(result[b] * vals, generator=gen) / vals

        result = torch.clamp(result, 0.0, 255.0).to(torch.uint8)
        return state.clone(image=result)


# =====================================================================================
# Pipeline Assembly
# =====================================================================================


class AugmentPipelineGPU:
    """GPU-accelerated linear pipeline that chains multiple augmentation operators."""

    def __init__(self, ops: Sequence[AugmentOpGPU]):
        self.ops = list(ops)

    def sample(
        self, state: AugmentStateGPU, *, propagate_state: bool = True
    ) -> list[BaseParamsGPU]:
        """Sample augmentation parameters."""
        params_list: list[BaseParamsGPU] = []
        current_state = state.ensure_batch_dim()

        for op in self.ops:
            params = op.sample(current_state)
            params_list.append(params)
            if propagate_state and params.apply.any():
                current_state = op.apply(current_state, params)

        return params_list

    def run(
        self,
        state: AugmentStateGPU,
        params_list: Sequence[BaseParamsGPU] | None = None,
    ) -> AugmentStateGPU:
        """Apply augmentations to state."""
        current_state = state.ensure_batch_dim()
        if params_list is None:
            params_list = self.sample(current_state, propagate_state=False)

        if len(params_list) != len(self.ops):
            raise ValueError("params_list length must match the number of operators")

        for op, params in zip(self.ops, params_list):
            if params.apply.any():
                current_state = op.apply(current_state, params)

        return current_state


class SequenceAugmentorGPU:
    """GPU-accelerated helper to apply identical augment parameters across frame sequences."""

    def __init__(self, pipeline: AugmentPipelineGPU):
        self.pipeline = pipeline

    def run(
        self, frames: Sequence[AugmentStateGPU], reference_index: int = 0
    ) -> list[AugmentStateGPU]:
        """Apply same augmentation to sequence of frames."""
        if not frames:
            return []
        if not (0 <= reference_index < len(frames)):
            raise IndexError("reference_index is out of bounds")

        reference_state = frames[reference_index].ensure_batch_dim()
        # Sample once on the reference frame
        params = self.pipeline.sample(reference_state, propagate_state=True)

        augmented: list[AugmentStateGPU] = []
        for frame in frames:
            frame_batched = frame.ensure_batch_dim()
            # Replay the sampled parameters on each frame
            augmented_frame = self.pipeline.run(frame_batched, params)
            augmented.append(augmented_frame.squeeze_batch_dim())

        return augmented


# =====================================================================================
# Default Pipeline Example
# =====================================================================================


def build_default_pipeline_gpu(
    device: torch.device | None = None,
) -> AugmentPipelineGPU:
    """Construct a representative GPU-accelerated augmentation pipeline for hand datasets."""
    ops: list[AugmentOpGPU] = [
        CropResizeOpGPU(target_size=(256, 256), bbox_expansion=1.2),
        GeometricOpGPU(probability=0.9),
        ImageDegradationOpGPU(
            probability=0.5, erasing_probability=0.5, motion_blur_probability=0.5
        ),
        ColorOpGPU(probability=0.8),
        NoiseOpGPU(probability=0.6),
    ]
    return AugmentPipelineGPU(ops)


if __name__ == "__main__":
    # Minimal usage example for sanity-checking the GPU pipeline.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create dummy state
    dummy_image = torch.randint(
        0, 255, (480, 640, 3), dtype=torch.uint8, device=device
    )
    dummy_pts2d = torch.tensor(
        [[100.0, 150.0], [200.0, 250.0]], dtype=torch.float32, device=device
    )
    dummy_pts3d = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32, device=device
    )
    dummy_cam_K = torch.eye(3, dtype=torch.float32, device=device)

    dummy_state = AugmentStateGPU(
        image=dummy_image,
        pts2d=dummy_pts2d,
        pts3d=dummy_pts3d,
        cam_K=dummy_cam_K,
        device=device,
    )

    pipeline = build_default_pipeline_gpu(device=device)
    params = pipeline.sample(dummy_state)
    augmented_state = pipeline.run(dummy_state, params)
    print("Augmented image shape:", augmented_state.image.shape)

    # Test batch processing
    batch_images = torch.randint(
        0, 255, (4, 480, 640, 3), dtype=torch.uint8, device=device
    )
    batch_state = AugmentStateGPU(image=batch_images, device=device)
    augmented_batch = pipeline.run(batch_state)
    print("Augmented batch shape:", augmented_batch.image.shape)

    sequencer = SequenceAugmentorGPU(pipeline)
    sequence = [
        AugmentStateGPU(image=dummy_image.clone(), device=device) for _ in range(4)
    ]
    augmented_sequence = sequencer.run(sequence)
    print("Sequence augmentation sample count:", len(augmented_sequence))
