"""Provide a self-contained single-warp augmentation pipeline.

The public ``SingleWarp*`` types own their state, sampling, replay, and operator
order. Spatial crop-resize and randomized geometry compose in continuous coordinates so
the source RGB image is rasterized exactly once before appearance blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Generic, TypeVar, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ._jpeg import reconstruct_jpeg_rgb, require_jpeg_kernel
from ._poisson_noise import sample_poisson_uint8

FloatArray = NDArray[np.float32]

__all__ = [
    "SingleWarpAugmentState",
    "SingleWarpAugmentParams",
    "SingleWarpAugmentOp",
    "SingleWarpAugmentPipeline",
    "SingleWarpSequenceAugmentor",
    "CropResizeOp",
    "SingleWarpSpatialOp",
    "SingleWarpIlluminationOp",
    "SingleWarpJpegOp",
    "SingleWarpColorOp",
    "SingleWarpNoiseOp",
    "SingleWarpNoiseKind",
    "build_single_warp_pipeline",
]


@dataclass
class SingleWarpAugmentState:
    """Carry an image, aligned annotations, and the sampling generator.

    Keeping every mutable augmentation input in one value lets ordered blocks
    update image and geometry together. ``clone`` copies the metadata mapping
    but shares unchanged arrays and the generator, so operators can return new
    states without mutating caller-owned arrays.

    Parameters
    ----------
    image : numpy.ndarray
        RGB uint8 source image. Shape: (H, W, 3).
    pts2d : numpy.ndarray | None, default=None
        Source-image keypoints in pixels. Shape: (N, 2), dtype float32.
    pts3d : numpy.ndarray | None, default=None
        Camera-frame keypoints. Shape: (N, 3), dtype float32.
    global_rotation : numpy.ndarray | None, default=None
        Camera-frame root rotation. Shape: (3, 3), dtype float32.
    cam_K : numpy.ndarray | None, default=None
        Source-image camera intrinsics. Shape: (3, 3), dtype float32.
    extras : dict[str, Any], default={}
        Per-state transform metadata. The mapping is copied by ``clone``.
    rng : numpy.random.Generator
        Generator advanced by sampling. Sharing it makes a caller-provided seed
        control the complete ordered pipeline.
    """

    image: NDArray[np.uint8]
    pts2d: FloatArray | None = None
    pts3d: FloatArray | None = None
    global_rotation: FloatArray | None = None
    cam_K: FloatArray | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def clone(self, **overrides: Any) -> SingleWarpAugmentState:
        """Return a shallow state clone with selected fields replaced.

        Parameters
        ----------
        **overrides : Any
            State fields to replace in the clone.

        Returns
        -------
        SingleWarpAugmentState
            A new state with a copied ``extras`` mapping. Unchanged arrays and
            ``rng`` retain their identity.
        """
        values: dict[str, Any] = {
            "image": self.image,
            "pts2d": self.pts2d,
            "pts3d": self.pts3d,
            "global_rotation": self.global_rotation,
            "cam_K": self.cam_K,
            "extras": dict(self.extras),
            "rng": self.rng,
        }
        values.update(overrides)
        values["extras"] = dict(values["extras"])
        return SingleWarpAugmentState(**values)


@dataclass(frozen=True)
class SingleWarpAugmentParams:
    """Represent the replayable apply decision shared by all parameter sets.

    Parameters
    ----------
    apply : bool
        Whether the owning operator contributes to a pipeline run.
    """

    apply: bool


P = TypeVar("P", bound=SingleWarpAugmentParams)


class SingleWarpAugmentOp(Generic[P]):
    """Define the independent sample/apply contract for one augmentation block.

    Sampling is separated from application so a parameter set can be replayed
    on the same state or across a frame sequence. Subclasses own the sampled
    value type and must avoid implicit random draws inside ``apply``.

    Parameters
    ----------
    probability : float, default=1.0
        Probability in ``[0, 1]`` used by ``_should_apply``.

    Raises
    ------
    ValueError
        If ``probability`` lies outside ``[0, 1]``.
    """

    def __init__(self, probability: float = 1.0) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability must be within [0, 1], got {probability}")
        self.probability = probability

    def sample(self, state: SingleWarpAugmentState) -> P:
        """Sample a replayable parameter value from ``state.rng``."""
        raise NotImplementedError

    def apply(
        self, state: SingleWarpAugmentState, params: P
    ) -> SingleWarpAugmentState:
        """Apply previously sampled parameters without drawing randomness."""
        raise NotImplementedError

    def _should_apply(self, state: SingleWarpAugmentState) -> bool:
        return bool(state.rng.random() < self.probability)


@dataclass(frozen=True)
class _CropResizeParams(SingleWarpAugmentParams):
    target_size: tuple[int, int]
    bbox_expansion: float


@dataclass(frozen=True)
class _SpatialParams(_CropResizeParams):
    geometric_apply: bool
    scale: float
    rotation_angle_rad: float
    translation_x_norm: float
    translation_y_norm: float


@dataclass(frozen=True)
class _IlluminationParams(SingleWarpAugmentParams):
    lut: NDArray[np.uint8] | None


@dataclass(frozen=True)
class _ColorParams(SingleWarpAugmentParams):
    hue_shift: float
    saturation_factor: float
    brightness_factor: float
    contrast_factor: float


@dataclass(frozen=True)
class _JpegParams(SingleWarpAugmentParams):
    quality: float


@dataclass(frozen=True)
class _NoiseParams(SingleWarpAugmentParams):
    kind: SingleWarpNoiseKind
    seed: int | None
    strength: float | None = None
    amount: float | None = None


def _translation(tx: float, ty: float) -> FloatArray:
    return np.array(
        [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float32
    )


def _scale(sx: float, sy: float) -> FloatArray:
    return np.array(
        [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )


def _rotation(angle_rad: float) -> FloatArray:
    cos_angle = float(np.cos(angle_rad))
    sin_angle = float(np.sin(angle_rad))
    return np.array(
        [[cos_angle, -sin_angle, 0.0], [sin_angle, cos_angle, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _apply_points(points: FloatArray, matrix: FloatArray) -> FloatArray:
    if points.size == 0:
        return points
    x_coord = (
        points[:, 0] * matrix[0, 0] + points[:, 1] * matrix[0, 1] + matrix[0, 2]
    )
    y_coord = (
        points[:, 0] * matrix[1, 0] + points[:, 1] * matrix[1, 1] + matrix[1, 2]
    )
    return np.asarray(np.stack([x_coord, y_coord], axis=-1), dtype=np.float32)


def _crop_matrix(
    state: SingleWarpAugmentState,
    target_size: tuple[int, int],
    bbox_expansion: float,
) -> FloatArray:
    source_height, source_width = state.image.shape[:2]
    if state.pts2d is None or state.pts2d.size == 0:
        return _scale(target_size[0] / source_width, target_size[1] / source_height)

    x_min, y_min = np.min(state.pts2d, axis=0)
    x_max, y_max = np.max(state.pts2d, axis=0)
    center_x = float(0.5 * (x_min + x_max))
    center_y = float(0.5 * (y_min + y_max))
    bbox_width = float((x_max - x_min) * bbox_expansion)
    bbox_height = float((y_max - y_min) * bbox_expansion)
    bbox_edge = max(bbox_width, bbox_height)
    bbox_x = center_x - 0.5 * bbox_edge
    bbox_y = center_y - 0.5 * bbox_edge

    return _scale(
        target_size[0] / max(bbox_edge, 1.0), target_size[1] / max(bbox_edge, 1.0)
    ) @ _translation(-bbox_x, -bbox_y)


def _resample_spatial_image(
    state: SingleWarpAugmentState,
    target_size: tuple[int, int],
    source_to_output: FloatArray,
    *,
    force_warp: bool = False,
) -> NDArray[np.uint8]:
    if not force_warp and (state.pts2d is None or state.pts2d.size == 0):
        image = cv2.resize(state.image, target_size, interpolation=cv2.INTER_LINEAR)
    else:
        image = cv2.warpAffine(
            state.image,
            source_to_output[:2],
            target_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
    return np.asarray(image, dtype=np.uint8)


def _geometry_matrices(
    target_size: tuple[int, int],
    scale: float,
    rotation_angle_rad: float,
    translation_x_norm: float,
    translation_y_norm: float,
    cam_K: NDArray[np.floating[Any]] | None,
) -> tuple[FloatArray, FloatArray | None, FloatArray]:
    """Return image affine G, standard intrinsics K', and optical-axis R.

    For zero-skew input intrinsics, G K = K' R. Pixel rotation is
    D R[:2, :2] D^-1 for D = diag(fx, fy), and the principal point follows G.
    Without intrinsics, G is an ordinary image-space similarity transform.
    """
    target_width, target_height = target_size
    center_x = target_width / 2.0
    center_y = target_height / 2.0
    center_to_origin = _translation(-center_x, -center_y)
    origin_to_center = _translation(center_x, center_y)
    scale_matrix = _scale(scale, scale)
    rotation_matrix = _rotation(rotation_angle_rad)
    image_rotation = rotation_matrix
    if cam_K is not None:
        image_rotation = rotation_matrix.astype(np.float64)
        focal_ratio = float(cam_K[0, 0]) / float(cam_K[1, 1])
        image_rotation[0, 1] *= focal_ratio
        image_rotation[1, 0] /= focal_ratio
    translation_matrix = _translation(
        translation_x_norm * target_width, translation_y_norm * target_height
    )
    image_matrix = (
        origin_to_center
        @ translation_matrix
        @ image_rotation
        @ scale_matrix
        @ center_to_origin
    )
    transformed_K = None
    if cam_K is not None:
        transformed_K = np.asarray(cam_K, dtype=np.float64).copy()
        transformed_K[:2, :2] *= scale_matrix[0, 0]
        transformed_K[:2, 2] = (image_matrix @ cam_K[:, 2])[:2]
        transformed_K = transformed_K.astype(np.float32)
    return (
        image_matrix.astype(np.float32, copy=False),
        transformed_K,
        rotation_matrix,
    )


class CropResizeOp(SingleWarpAugmentOp[_CropResizeParams]):
    """Crop and resize RGB inputs deterministically for preprocessing.

    Nonempty ``pts2d`` defines a square crop in source pixels. The image is
    sampled once with linear interpolation and black padding outside the
    source. With no points, resize the whole image and scale the intrinsics
    along each axis. Sampling leaves the state's generator untouched.

    Parameters
    ----------
    target_size : tuple[int, int], default=(256, 256)
        Output ``(width, height)`` in pixels.
    bbox_expansion : float, default=1.2
        Positive multiplier for the square crop side length.

    Raises
    ------
    ValueError
        If the bounding-box expansion is not positive.
    """

    def __init__(
        self, target_size: tuple[int, int] = (256, 256), bbox_expansion: float = 1.2
    ) -> None:
        super().__init__()
        if not bbox_expansion > 0.0:
            raise ValueError("bbox_expansion must be greater than 0")
        self.target_size = target_size
        self.bbox_expansion = bbox_expansion

    def sample(self, state: SingleWarpAugmentState) -> _CropResizeParams:
        """Return the fixed crop policy for replay on each input's points."""
        return _CropResizeParams(
            apply=True,
            target_size=self.target_size,
            bbox_expansion=self.bbox_expansion,
        )

    def apply(
        self, state: SingleWarpAugmentState, params: _CropResizeParams
    ) -> SingleWarpAugmentState:
        """Return the resized image and annotations in its pixel coordinates.

        Returns
        -------
        SingleWarpAugmentState
            Output with the source-to-crop matrix in ``extras['crop_transform']``
            and any 2D points and intrinsics updated by that matrix. Camera-frame
            3D points and root rotation retain their input values.
        """
        if not params.apply:
            return state

        crop_matrix = _crop_matrix(state, params.target_size, params.bbox_expansion)
        return state.clone(
            image=_resample_spatial_image(state, params.target_size, crop_matrix),
            pts2d=_apply_points(state.pts2d, crop_matrix)
            if state.pts2d is not None
            else None,
            cam_K=crop_matrix @ state.cam_K if state.cam_K is not None else None,
            extras={**state.extras, "crop_transform": crop_matrix},
        )


class SingleWarpSpatialOp(SingleWarpAugmentOp[_SpatialParams]):
    """Crop and randomize geometry with one source-image rasterization.

    Crop-resize and optional scale, in-plane rotation, and translation are
    composed as ``G @ C`` before OpenCV samples the RGB source. This lets output
    pixels use real source context outside the intermediate crop while keeping
    constant black only for coordinates outside the source image.

    Parameters
    ----------
    target_size : tuple[int, int], default=(256, 256)
        Output ``(width, height)`` in pixels.
    bbox_expansion : float, default=1.2
        Multiplier applied to the square keypoint bounding box.
    geometric_probability : float, default=0.5
        Probability of randomized geometry. Crop-resize always applies.
    scale_range : tuple[float, float], default=(0.8, 1.25)
        Uniform range for isotropic target-space scale. Reciprocal bounds
        keep the sampled factor centered on one while spanning the crop-window
        ratio between real and predicted bounding boxes.
    rotation_factor : float, default=1.0
        Multiplier for a ``N(0, 0.4)`` angle sampled in radians.
    translation_factor : float, default=0.25
        Multiplier for each ``N(0, 0.4)`` target-size-normalized translation.
        The resulting 10% target-edge standard deviation absorbs crop-center
        offsets from predicted bounding boxes.

    Raises
    ------
    ValueError
        If a probability lies outside ``[0, 1]`` or bbox expansion is not
        positive.

    Notes
    -----
    Image and 2D points use ``G @ C``. Updated standard intrinsics satisfy
    ``G @ C @ K = K' @ Rz``; 3D points and root rotation receive ``Rz``.
    """

    def __init__(
        self,
        target_size: tuple[int, int] = (256, 256),
        bbox_expansion: float = 1.2,
        geometric_probability: float = 0.5,
        scale_range: tuple[float, float] = (0.8, 1.25),
        rotation_factor: float = 1.0,
        translation_factor: float = 0.25,
    ) -> None:
        super().__init__(probability=1.0)
        if bbox_expansion <= 0.0:
            raise ValueError("bbox_expansion must be greater than 0")
        if not 0.0 <= geometric_probability <= 1.0:
            raise ValueError(
                "geometric_probability must be within [0, 1], "
                f"got {geometric_probability}"
            )
        self.target_size = target_size
        self.bbox_expansion = bbox_expansion
        self.geometric_probability = geometric_probability
        self.scale_range = scale_range
        self.rotation_factor = rotation_factor
        self.translation_factor = translation_factor

    def sample(self, state: SingleWarpAugmentState) -> _SpatialParams:
        """Sample geometry while keeping crop-resize enabled.

        The method advances ``state.rng`` once for the geometry decision and,
        when enabled, for scale, rotation, and two translation components.
        """
        geometric_apply = bool(state.rng.random() < self.geometric_probability)
        if not geometric_apply:
            return _SpatialParams(
                apply=True,
                target_size=self.target_size,
                bbox_expansion=self.bbox_expansion,
                geometric_apply=False,
                scale=1.0,
                rotation_angle_rad=0.0,
                translation_x_norm=0.0,
                translation_y_norm=0.0,
            )

        return _SpatialParams(
            apply=True,
            target_size=self.target_size,
            bbox_expansion=self.bbox_expansion,
            geometric_apply=True,
            scale=float(state.rng.uniform(*self.scale_range)),
            rotation_angle_rad=float(
                state.rng.normal(0.0, 0.4) * self.rotation_factor
            ),
            translation_x_norm=float(
                state.rng.normal(0.0, 0.4) * self.translation_factor
            ),
            translation_y_norm=float(
                state.rng.normal(0.0, 0.4) * self.translation_factor
            ),
        )

    def apply(
        self, state: SingleWarpAugmentState, params: _SpatialParams
    ) -> SingleWarpAugmentState:
        """Apply sampled spatial parameters to image and annotations.

        Parameters
        ----------
        state : SingleWarpAugmentState
            Source RGB and source-coordinate annotations.
        params : _SpatialParams
            Replayable crop and geometry values returned by ``sample``.

        Returns
        -------
        SingleWarpAugmentState
            Target-size image with aligned annotations. The input arrays are not
            modified.
        """
        if not params.apply:
            return state

        crop_matrix = _crop_matrix(state, params.target_size, params.bbox_expansion)
        cam_K = crop_matrix @ state.cam_K if state.cam_K is not None else None
        image_geometry, cam_K, rotation_matrix = _geometry_matrices(
            params.target_size,
            params.scale,
            params.rotation_angle_rad,
            params.translation_x_norm,
            params.translation_y_norm,
            cam_K,
        )
        source_to_output = (image_geometry @ crop_matrix).astype(
            np.float32, copy=False
        )

        warped = _resample_spatial_image(
            state,
            params.target_size,
            source_to_output,
            force_warp=params.geometric_apply,
        )
        pts2d = (
            _apply_points(state.pts2d, source_to_output)
            if state.pts2d is not None
            else None
        )
        pts3d = state.pts3d
        global_rotation = state.global_rotation
        if params.geometric_apply:
            if pts3d is not None:
                pts3d = pts3d @ rotation_matrix.T
            if global_rotation is not None:
                global_rotation = rotation_matrix @ global_rotation

        extras = dict(state.extras)
        extras["crop_transform"] = crop_matrix
        if params.geometric_apply:
            extras["geometric_transform"] = image_geometry
        else:
            extras.pop("geometric_transform", None)

        return state.clone(
            image=warped,
            pts2d=pts2d,
            pts3d=pts3d,
            global_rotation=global_rotation,
            cam_K=cam_K,
            extras=extras,
        )


class SingleWarpIlluminationOp(SingleWarpAugmentOp[_IlluminationParams]):
    """Approximate a global illuminant cast in an sRGB image.

    Sample a continuous direction on the red–blue and green–magenta axes
    in log-gain space, then normalize the gains to preserve neutral-gray
    luminance before clipping. A per-channel uint8 lookup table allows the
    same transform to be replayed on every frame in a window.

    Parameters
    ----------
    probability : float, default=0.2
        Probability of applying an illuminant cast.

    Notes
    -----
    Direction is uniform over the full circle. The log-gain radius is
    uniform in ``[0.05, 0.30]`` for 80% of applied casts and uniform in
    ``[0.30, 0.60]`` for the rest.
    """

    def __init__(self, probability: float = 0.2) -> None:
        super().__init__(probability)

    def sample(self, state: SingleWarpAugmentState) -> _IlluminationParams:
        """Sample a cast and encode its linear-light transform as a LUT."""
        if not self._should_apply(state):
            return _IlluminationParams(False, None)

        angle = state.rng.uniform(0.0, 2.0 * np.pi)
        radius_range = (0.05, 0.30) if state.rng.random() < 0.8 else (0.30, 0.60)
        radius = state.rng.uniform(*radius_range)
        red_blue = radius * np.cos(angle) / np.sqrt(2.0)
        magenta_green = radius * np.sin(angle) / np.sqrt(6.0)
        gains = np.exp(
            [
                red_blue + magenta_green,
                -2.0 * magenta_green,
                magenta_green - red_blue,
            ]
        )
        gains /= gains @ np.asarray([0.2126, 0.7152, 0.0722])

        srgb = np.arange(256, dtype=np.float64) / 255.0
        linear = np.where(
            srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
        )
        linear = np.clip(linear[:, None] * gains, 0.0, 1.0)
        encoded = np.where(
            linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        lut = np.rint(encoded * 255.0).astype(np.uint8).reshape(256, 1, 3)
        return _IlluminationParams(True, lut)

    def apply(
        self, state: SingleWarpAugmentState, params: _IlluminationParams
    ) -> SingleWarpAugmentState:
        """Apply the lookup table to RGB without modifying the source image."""
        if params.lut is None:
            return state
        return state.clone(image=cv2.LUT(state.image, params.lut))


class SingleWarpColorOp(SingleWarpAugmentOp[_ColorParams]):
    """Apply RGB contrast followed by HSV hue, saturation, and brightness jitter.

    The RGB and HSV adjustments map 8-bit channel values independently, so
    lookup tables preserve the per-channel truncation at each conversion.

    Parameters
    ----------
    probability : float, default=0.8
        Probability of applying the entire color block.
    hue_shift_strength : float, default=0.05
        Multiplier for a ``N(0, 0.4)`` normalized hue offset.
    saturation_range : tuple[float, float], default=(0.75, 1.25)
        Uniform range for HSV saturation scale.
    brightness_range : tuple[float, float], default=(0.75, 1.25)
        Uniform range for HSV value scale.
    contrast_range : tuple[float, float], default=(0.8, 1.2)
        Uniform range for RGB contrast around midpoint 127.
    """

    def __init__(
        self,
        probability: float = 0.8,
        hue_shift_strength: float = 0.05,
        saturation_range: tuple[float, float] = (0.75, 1.25),
        brightness_range: tuple[float, float] = (0.75, 1.25),
        contrast_range: tuple[float, float] = (0.8, 1.2),
    ) -> None:
        super().__init__(probability)
        self.hue_shift_strength = hue_shift_strength
        self.saturation_range = saturation_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def sample(self, state: SingleWarpAugmentState) -> _ColorParams:
        """Sample color factors from the state generator."""
        if not self._should_apply(state):
            return _ColorParams(False, 0.0, 1.0, 1.0, 1.0)
        return _ColorParams(
            apply=True,
            hue_shift=float(state.rng.normal(0.0, 0.4) * self.hue_shift_strength),
            saturation_factor=float(state.rng.uniform(*self.saturation_range)),
            brightness_factor=float(state.rng.uniform(*self.brightness_range)),
            contrast_factor=float(state.rng.uniform(*self.contrast_range)),
        )

    def apply(
        self, state: SingleWarpAugmentState, params: _ColorParams
    ) -> SingleWarpAugmentState:
        """Apply sampled color factors without mutating the input RGB array."""
        if not params.apply:
            return state

        levels = np.arange(256, dtype=np.float32)
        contrast = 127.0 + (levels - 127.0) * params.contrast_factor
        contrast_lut = np.clip(contrast, 0.0, 255.0).astype(np.uint8)
        hue = (levels + 180.0 * params.hue_shift) % 180.0
        saturation = np.clip(levels * params.saturation_factor, 0.0, 255.0)
        brightness = np.clip(levels * params.brightness_factor, 0.0, 255.0)
        hsv_lut = np.stack((hue, saturation, brightness), axis=-1).astype(np.uint8)

        image = cv2.LUT(state.image, contrast_lut)
        image_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        adjusted_hsv = cv2.LUT(image_hsv, hsv_lut.reshape(256, 1, 3))
        image_rgb = cv2.cvtColor(adjusted_hsv, cv2.COLOR_HSV2RGB)
        return state.clone(image=np.asarray(image_rgb, dtype=np.uint8))


class SingleWarpJpegOp(SingleWarpAugmentOp[_JpegParams]):
    """Simulate JPEG artifacts on one spatially transformed RGB image.

    Floating-point quantization steps vary with quality while 4:2:0 subsampling
    and hard rounding of 8×8 DCT coefficients reproduce compression artifacts.
    The sampled quality is replayable. Geometry and annotations retain their
    values. Constructing an enabled instance loads its AVX2/FMA kernel and
    compiles it on demand.

    Parameters
    ----------
    probability : float, default=0.30
        Probability of applying JPEG artifacts.
    quality_range : tuple[float, float], default=(85.0, 95.0)
        Uniform quality interval within [50, 100]. Equal endpoints select a
        fixed strength.
    """

    def __init__(
        self,
        probability: float = 0.30,
        quality_range: tuple[float, float] = (85.0, 95.0),
    ) -> None:
        super().__init__(probability)
        if not 50.0 <= quality_range[0] <= quality_range[1] <= 100.0:
            raise ValueError(
                f"JPEG quality_range must be ordered within [50, 100], got {quality_range}"
            )
        self.quality_range = quality_range
        if probability > 0:
            require_jpeg_kernel()

    def sample(self, state: SingleWarpAugmentState) -> _JpegParams:
        """Sample the apply decision and continuous quality from the state RNG."""
        if not self._should_apply(state):
            return _JpegParams(apply=False, quality=self.quality_range[0])
        return _JpegParams(
            apply=True, quality=float(state.rng.uniform(*self.quality_range))
        )

    def apply(
        self, state: SingleWarpAugmentState, params: _JpegParams
    ) -> SingleWarpAugmentState:
        """Reconstruct RGB using the sampled quality and preserve annotations."""
        if not params.apply:
            return state
        return state.clone(image=reconstruct_jpeg_rgb(state.image, params.quality))


class SingleWarpNoiseKind(Enum):
    """Identify the supported independent image-noise distributions.

    Attributes
    ----------
    GAUSSIAN : str
        Additive Gaussian noise.
    SALT_PEPPER : str
        Random black and white pixel replacement.
    POISSON : str
        Poisson sampling of scaled image intensities.
    """

    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    POISSON = "poisson"


def _add_gaussian_noise(
    image: NDArray[np.uint8], strength: float, rng: np.random.Generator
) -> NDArray[np.uint8]:
    if strength < 0.0:
        raise ValueError(
            f"Gaussian standard deviation must be nonnegative, got {strength}"
        )

    # Box–Muller gives two normal values per pair of uniforms. Use 1 - u to
    # keep the logarithm input in (0, 1] even when the generator returns zero.
    pair_count = (image.size + 1) // 2
    radius, angle = rng.random((2, pair_count), dtype=np.float32)
    np.subtract(1.0, radius, out=radius)
    np.log(radius, out=radius)
    radius *= -2.0
    np.sqrt(radius, out=radius)
    angle *= 2 * np.pi

    pairs = np.empty((2, pair_count), dtype=np.float32)
    np.cos(angle, out=pairs[0])
    np.sin(angle, out=pairs[1])
    pairs *= radius

    noise = pairs.ravel()[: image.size].reshape(image.shape)
    noise *= strength
    noise += image
    np.clip(noise, 0.0, 255.0, out=noise)
    return noise.astype(np.uint8)


class SingleWarpNoiseOp(SingleWarpAugmentOp[_NoiseParams]):
    """Inject one sampled Gaussian, salt-pepper, or Poisson noise variant.

    Parameters
    ----------
    probability : float, default=0.6
        Probability of applying one noise variant.
    noise_kinds : Sequence[SingleWarpNoiseKind]
        Non-empty candidate sequence sampled uniformly.
    gaussian_range : tuple[float, float], default=(1.0, 15.0)
        Uniform range for Gaussian standard deviation in uint8 intensity units.
    salt_pepper_range : tuple[float, float], default=(0.001, 0.01)
        Uniform range for the replaced pixel fraction.

    Raises
    ------
    ValueError
        If ``probability`` is invalid, ``noise_kinds`` is empty, or a sampled
        Gaussian standard deviation is negative.

    Notes
    -----
    ``sample`` draws and stores a seed. ``apply`` creates a local generator from
    that seed, so replay does not advance the state generator. Gaussian noise
    uses a vectorized Box–Muller transform. Poisson noise draws the final uint8
    intensities from a probability table indexed by source intensity.
    """

    def __init__(
        self,
        probability: float = 0.6,
        noise_kinds: Sequence[SingleWarpNoiseKind] = (
            SingleWarpNoiseKind.GAUSSIAN,
            SingleWarpNoiseKind.SALT_PEPPER,
            SingleWarpNoiseKind.POISSON,
        ),
        gaussian_range: tuple[float, float] = (1.0, 15.0),
        salt_pepper_range: tuple[float, float] = (0.001, 0.01),
    ) -> None:
        super().__init__(probability)
        if not noise_kinds:
            raise ValueError("noise_kinds must contain at least one noise type")
        self.noise_kinds = tuple(noise_kinds)
        self.gaussian_range = gaussian_range
        self.salt_pepper_range = salt_pepper_range

    def sample(self, state: SingleWarpAugmentState) -> _NoiseParams:
        """Sample a noise kind, replay seed, and kind-specific magnitude."""
        if not self._should_apply(state):
            return _NoiseParams(False, SingleWarpNoiseKind.GAUSSIAN, None)

        kind = self.noise_kinds[int(state.rng.integers(0, len(self.noise_kinds)))]
        seed = int(state.rng.integers(0, 2**32))
        strength = None
        amount = None
        if kind is SingleWarpNoiseKind.GAUSSIAN:
            strength = float(state.rng.uniform(*self.gaussian_range))
        elif kind is SingleWarpNoiseKind.SALT_PEPPER:
            amount = float(state.rng.uniform(*self.salt_pepper_range))
        return _NoiseParams(True, kind, seed, strength, amount)

    def reseed(self, params: _NoiseParams, seed: int) -> _NoiseParams:
        """Keep sampled noise semantics while changing its pixel realization."""
        return replace(params, seed=seed)

    def apply(
        self, state: SingleWarpAugmentState, params: _NoiseParams
    ) -> SingleWarpAugmentState:
        """Apply sampled noise using only its stored local seed."""
        if not params.apply or params.seed is None:
            return state

        rng = np.random.default_rng(params.seed)
        if params.kind is SingleWarpNoiseKind.GAUSSIAN:
            return state.clone(
                image=_add_gaussian_noise(
                    state.image, cast(float, params.strength), rng
                )
            )
        if params.kind is SingleWarpNoiseKind.POISSON:
            return state.clone(image=sample_poisson_uint8(state.image, rng))

        image = state.image.astype(np.float32)
        noisy = image.copy()
        total_pixels = noisy.shape[0] * noisy.shape[1]
        amount = 0.0 if params.amount is None else params.amount
        num_salt = int(np.ceil(amount * total_pixels * 0.5))
        num_pepper = int(np.ceil(amount * total_pixels * 0.5))
        if num_salt > 0:
            indices = rng.integers(0, total_pixels, num_salt)
            noisy[indices // noisy.shape[1], indices % noisy.shape[1]] = 255
        if num_pepper > 0:
            indices = rng.integers(0, total_pixels, num_pepper)
            noisy[indices // noisy.shape[1], indices % noisy.shape[1]] = 0

        image = np.clip(noisy, 0.0, 255.0).astype(np.uint8)
        return state.clone(image=image)


class SingleWarpAugmentPipeline:
    """Sample and execute an ordered list of independent augmentation blocks.

    Parameters
    ----------
    ops : Sequence[SingleWarpAugmentOp[Any]]
        Operators whose sampled parameters and applications share the same
        order.
    """

    def __init__(self, ops: Sequence[SingleWarpAugmentOp[Any]]) -> None:
        self.ops = list(ops)

    def sample(
        self, state: SingleWarpAugmentState, *, propagate_state: bool = True
    ) -> list[SingleWarpAugmentParams]:
        """Sample one parameter value per operator.

        Parameters
        ----------
        state : SingleWarpAugmentState
            State whose generator supplies every random draw.
        propagate_state : bool, default=True
            Whether sampled operators update temporary state before downstream
            sampling.

        Returns
        -------
        list[SingleWarpAugmentParams]
            Replayable parameters aligned with ``ops``.
        """
        params_list: list[SingleWarpAugmentParams] = []
        current_state = state
        for op in self.ops:
            params = op.sample(current_state)
            params_list.append(params)
            if propagate_state and params.apply:
                current_state = op.apply(current_state, params)
        return params_list

    def run(
        self,
        state: SingleWarpAugmentState,
        params_list: Sequence[SingleWarpAugmentParams] | None = None,
    ) -> SingleWarpAugmentState:
        """Run freshly sampled or supplied parameters in operator order.

        Raises
        ------
        ValueError
            If the parameter count differs from the operator count.
        """
        if params_list is None:
            params_list = self.sample(state, propagate_state=False)
        if len(params_list) != len(self.ops):
            raise ValueError("params_list length must match the number of operators")

        current_state = state
        for op, params in zip(self.ops, params_list, strict=True):
            if params.apply:
                current_state = op.apply(current_state, params)
        return current_state


class SingleWarpSequenceAugmentor:
    """Replay one sampled pipeline parameter set across a frame sequence.

    Spatial randomness is shared, while each spatial application derives its
    crop matrix from that frame's source keypoints. This preserves sequence
    consistency without assuming identical source framing.

    Parameters
    ----------
    pipeline : SingleWarpAugmentPipeline
        Independent pipeline used for sampling and replay.
    """

    def __init__(self, pipeline: SingleWarpAugmentPipeline) -> None:
        self.pipeline = pipeline

    def run(
        self, frames: Sequence[SingleWarpAugmentState], reference_index: int = 0
    ) -> list[SingleWarpAugmentState]:
        """Augment every frame with parameters sampled from one reference.

        Parameters
        ----------
        frames : Sequence[SingleWarpAugmentState]
            Source states to augment.
        reference_index : int, default=0
            Non-negative index whose generator supplies the shared parameters.

        Returns
        -------
        list[SingleWarpAugmentState]
            Augmented states in input order.

        Raises
        ------
        IndexError
            If ``reference_index`` is outside the frame sequence.
        """
        if not frames:
            return []
        if not 0 <= reference_index < len(frames):
            raise IndexError("reference_index is out of bounds")

        params_list = self.pipeline.sample(
            frames[reference_index], propagate_state=True
        )
        return [self.pipeline.run(frame, params_list) for frame in frames]


def build_single_warp_pipeline(
    target_size: tuple[int, int] = (256, 256),
    bbox_expansion: float = 1.2,
    geometric_probability: float = 0.5,
    color_probability: float = 0.5,
    noise_probability: float = 0.25,
) -> SingleWarpAugmentPipeline:
    """Build the active-dataset single-warp augmentation order.

    The builder keeps the current training probabilities while changing only
    spatial rasterization order. Callers needing different block internals can
    directly assemble the public operators.

    Parameters
    ----------
    target_size : tuple[int, int], default=(256, 256)
        Spatial output ``(width, height)`` in pixels.
    bbox_expansion : float, default=1.2
        Square keypoint bbox expansion.
    geometric_probability : float, default=0.5
        Probability of random scale, rotation, and translation.
    color_probability : float, default=0.5
        Probability of color jitter.
    noise_probability : float, default=0.25
        Probability of one noise variant.

    Returns
    -------
    SingleWarpAugmentPipeline
        Ordered spatial, color, and noise operators.
    """
    return SingleWarpAugmentPipeline(
        [
            SingleWarpSpatialOp(
                target_size=target_size,
                bbox_expansion=bbox_expansion,
                geometric_probability=geometric_probability,
            ),
            SingleWarpColorOp(probability=color_probability),
            SingleWarpNoiseOp(probability=noise_probability),
        ]
    )
