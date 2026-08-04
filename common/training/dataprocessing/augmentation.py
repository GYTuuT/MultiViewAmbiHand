from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
UINT8_DTYPE = np.dtype(np.uint8)
FLOAT32_DTYPE = np.dtype(np.float32)


__all__ = [
    "AugmentState",
    "AugmentOp",
    "AugmentPipeline",
    "SequenceAugmentor",
    "Transform2DUtils",
    "CropResizeOp",
    "GeometricOp",
    "ImageDegradationOp",
    "ColorOp",
    "NoiseOp",
    "NoiseKind",
]


# =====================================================================================
# Core Data Structures
# =====================================================================================


@dataclass
class AugmentState:
    """Store augmentation inputs and shared random generator.

    Attributes
    ----------
    image : NDArray[np.uint8]
        Input RGB image, shape=(H, W, 3), default=N/A
    pts2d : Optional[NDArray[np.float32]]
        Optional 2D keypoints, shape=(N, 2), default=None
    pts3d : Optional[NDArray[np.float32]]
        Optional 3D keypoints in camera frame, shape=(N, 3), default=None
    global_rotation : Optional[NDArray[np.float32]]
        Optional global rotation matrix, shape=(3, 3), default=None
    cam_K : Optional[NDArray[np.float32]]
        Optional camera intrinsic matrix, shape=(3, 3), default=None
    extras : Dict[str, Any]
        Mutable metadata dictionary for intermediate transforms, shape=N/A, default={}
    rng : np.random.Generator
        Shared random generator for deterministic sampling, shape=N/A, default=np.random.default_rng()

    Examples
    --------
    >>> state = AugmentState(image=np.zeros((256, 256, 3), dtype=np.uint8))
    >>> cloned = state.clone(extras={"tag": "demo"})
    >>> cloned.extras["tag"]
    'demo'
    """

    image: NDArray[np.uint8]  # (H, W, 3)
    pts2d: NDArray[np.float32] | None = None  # (N, 2)
    pts3d: NDArray[np.float32] | None = None  # (N, 3)
    global_rotation: NDArray[np.float32] | None = None  # (3, 3)
    cam_K: NDArray[np.float32] | None = None  # (3, 3)
    extras: dict[str, Any] = field(default_factory=dict)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def clone(self, **overrides: Any) -> AugmentState:
        """Create a shallow-copied state with overridden fields.

        Parameters
        ----------
        **overrides : Any
            Field-value mapping used to override copied attributes.

        Returns
        -------
        AugmentState
            New state instance sharing unchanged array references.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """

        data = {
            "image": self.image,
            "pts2d": self.pts2d,
            "pts3d": self.pts3d,
            "global_rotation": self.global_rotation,
            "cam_K": self.cam_K,
            "extras": dict(self.extras),
            "rng": self.rng,
        }
        data.update(overrides)
        return AugmentState(**data)


@dataclass(frozen=True)
class FieldRule:
    """Describe a validation rule for one state field.

    Attributes
    ----------
    name : str
        Target attribute name on `AugmentState`, shape=N/A, default=N/A
    shape : Optional[Tuple[int, ...]]
        Expected shape pattern where `-1` means wildcard, shape=N/A, default=None
    dtype : Optional[np.dtype[Any]]
        Expected NumPy dtype for array-like values, shape=N/A, default=None
    optional : bool
        Whether `None` is allowed for the target field, shape=N/A, default=True

    Examples
    --------
    >>> rule = FieldRule("pts2d", shape=(-1, 2), dtype=np.dtype(np.float32))
    >>> rule.optional
    True
    """

    name: str
    shape: tuple[int, ...] | None = None
    dtype: np.dtype[Any] | None = None
    optional: bool = True


class InputValidator:
    """Validate `AugmentState` fields before augmentation.

    Attributes
    ----------
    rules : List[FieldRule]
        Field rules applied during validation, shape=N/A, default=N/A

    Examples
    --------
    >>> validator = InputValidator([FieldRule("image", shape=(-1, -1, 3), optional=False)])
    >>> validator.rules[0].name
    'image'
    """

    def __init__(self, rules: Iterable[FieldRule]):
        """Initialize InputValidator.

        Parameters
        ----------
        rules : Iterable[FieldRule]
            Validation rules used to check state fields.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        self.rules = list(rules)

    def validate(self, state: AugmentState) -> None:
        """Validate an augmentation state against configured rules.

        Parameters
        ----------
        state : AugmentState
            State to validate before running augmentation operators.

        Returns
        -------
        None
            This method returns no value.

        Raises
        ------
        ValueError
            If required fields are missing, or shape/dtype checks fail.
        """
        missing: list[str] = []
        mismatch: list[str] = []

        for rule in self.rules:
            value = getattr(state, rule.name)

            if value is None:
                if not rule.optional:
                    missing.append(rule.name)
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
class BaseParams:
    """Store shared sampling flag for augmentation parameters.

    Attributes
    ----------
    apply : bool
        Whether the corresponding operator should run, shape=N/A, default=N/A

    Examples
    --------
    >>> params = BaseParams(apply=True)
    >>> params.apply
    True
    """

    apply: bool


P = TypeVar("P", bound="BaseParams")


class AugmentOp(Generic[P]):
    """Define common interface for augmentation operators.

    Attributes
    ----------
    probability : float
        Probability of enabling this operator during sampling, shape=N/A, default=1.0
    validator : Optional[InputValidator]
        Optional precondition validator for input state, shape=N/A, default=None

    Examples
    --------
    >>> class Demo(AugmentOp[BaseParams]):
    ...     def sample(self, state):
    ...         return BaseParams(apply=False)
    ...     def apply(self, state, params):
    ...         return state
    >>> Demo(probability=1.0).probability
    1.0
    """

    probability: float
    validator: InputValidator | None

    def __init__(
        self, probability: float = 1.0, validator: InputValidator | None = None
    ):
        """Initialize AugmentOp.

        Parameters
        ----------
        probability : float, optional
            Sampling probability in [0, 1]. Default: 1.0.
        validator : Optional[InputValidator], optional
            Validator used before applying transforms. Default: None.

        Raises
        ------
        ValueError
            If `probability` is outside [0, 1].
        """
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability must be within [0, 1], got {probability}")
        self.probability = probability
        self.validator = validator

    def sample(self, state: AugmentState) -> P:
        """Sample operator parameters from the current state.

        Parameters
        ----------
        state : AugmentState
            Input state providing image content and RNG context.

        Returns
        -------
        P
            Sampled operator-specific parameters.

        Raises
        ------
        NotImplementedError
            Always raised in base class implementation.
        """
        raise NotImplementedError

    def apply(self, state: AugmentState, params: P) -> AugmentState:
        """Apply sampled parameters to an augmentation state.

        Parameters
        ----------
        state : AugmentState
            Input state to transform.
        params : P
            Sampled parameters controlling this operator.

        Returns
        -------
        AugmentState
            Transformed state after applying the operator.

        Raises
        ------
        NotImplementedError
            Always raised in base class implementation.
        """
        raise NotImplementedError

    def _should_apply(self, state: AugmentState) -> bool:
        """Sample apply flag from operator probability."""
        return bool(state.rng.random() < self.probability)

    def _validate(self, state: AugmentState) -> None:
        """Validate input state when validator exists."""
        if self.validator is not None:
            self.validator.validate(state)


# =====================================================================================
# Utility Functions
# =====================================================================================
class Transform2DUtils:
    """Provide basic 2D homogeneous transformation helpers.

    Attributes
    ----------
    None
        This class only contains stateless static helper methods.

    Examples
    --------
    >>> mat = Transform2DUtils.translation(2.0, 3.0)
    >>> mat.shape
    (3, 3)
    """

    @staticmethod
    def apply(
        points: NDArray[np.float32], matrix: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Apply a 3x3 homogeneous transform to 2D points.

        Parameters
        ----------
        points : NDArray[np.float32]
            Input 2D points. Shape: (N, 2).
        matrix : NDArray[np.float32]
            Homogeneous transform matrix. Shape: (3, 3).

        Returns
        -------
        NDArray[np.float32]
            Transformed 2D points. Shape: (N, 2).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        if points.size == 0:
            return points
        x = points[:, 0] * matrix[0, 0] + points[:, 1] * matrix[0, 1] + matrix[0, 2]
        y = points[:, 0] * matrix[1, 0] + points[:, 1] * matrix[1, 1] + matrix[1, 2]
        return np.stack([x, y], axis=-1)

    @staticmethod
    def rotation(angle_rad: float) -> NDArray[np.float32]:
        """Build a 2D rotation matrix in homogeneous coordinates.

        Parameters
        ----------
        angle_rad : float
            Counterclockwise rotation angle in radians.

        Returns
        -------
        NDArray[np.float32]
            Rotation matrix. Shape: (3, 3).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        return np.array(
            [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    @staticmethod
    def translation(tx: float, ty: float) -> NDArray[np.float32]:
        """Build a 2D translation matrix in homogeneous coordinates.

        Parameters
        ----------
        tx : float
            Translation along x-axis in pixels.
        ty : float
            Translation along y-axis in pixels.

        Returns
        -------
        NDArray[np.float32]
            Translation matrix. Shape: (3, 3).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return np.array(
            [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float32
        )

    @staticmethod
    def scale(sx: float, sy: float) -> NDArray[np.float32]:
        """Build a 2D scaling matrix in homogeneous coordinates.

        Parameters
        ----------
        sx : float
            Scaling factor along x-axis.
        sy : float
            Scaling factor along y-axis.

        Returns
        -------
        NDArray[np.float32]
            Scaling matrix. Shape: (3, 3).

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return np.array(
            [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )


# =====================================================================================
# Augmentation Operators
# =====================================================================================


@dataclass(frozen=True)
class CropResizeParams(BaseParams):
    """Store deterministic crop-resize transformation parameters.

    Attributes
    ----------
    target_size : Tuple[int, int]
        Output image size as ``(width, height)``, shape=N/A, default=N/A
    bbox_expansion : float
        Scale factor expanding keypoint bounding box, shape=N/A, default=N/A

    Examples
    --------
    >>> params = CropResizeParams(apply=True, target_size=(256, 256), bbox_expansion=1.2)
    >>> params.target_size
    (256, 256)
    """

    target_size: tuple[int, int]
    bbox_expansion: float


class CropResizeOp(AugmentOp):
    """Crop hand region and resize to target resolution.

    Attributes
    ----------
    target_size : Tuple[int, int]
        Output image size as `(width, height)`, shape=N/A, default=(256, 256)
    bbox_expansion : float
        Scale factor expanding keypoint bounding box, shape=N/A, default=1.2

    Examples
    --------
    >>> op = CropResizeOp(target_size=(256, 256), bbox_expansion=1.2)
    >>> op.target_size
    (256, 256)
    """

    def __init__(
        self, target_size: tuple[int, int] = (256, 256), bbox_expansion: float = 1.2
    ):
        """Initialize CropResizeOp.

        Parameters
        ----------
        target_size : Tuple[int, int], optional
            Target image size `(width, height)` after resizing. Default: (256, 256).
        bbox_expansion : float, optional
            Multiplicative expansion for keypoint bounding box. Default: 1.2.

        Raises
        ------
        ValueError
            If `bbox_expansion` is not greater than 0.
        """
        super().__init__(
            probability=1.0,
            validator=InputValidator(
                [
                    FieldRule(
                        "image", shape=(-1, -1, 3), dtype=UINT8_DTYPE, optional=False
                    ),
                    FieldRule(
                        "pts2d", shape=(-1, 2), dtype=FLOAT32_DTYPE, optional=True
                    ),
                    FieldRule(
                        "cam_K", shape=(3, 3), dtype=FLOAT32_DTYPE, optional=True
                    ),
                ]
            ),
        )
        if bbox_expansion <= 0:
            raise ValueError("bbox_expansion must be greater than 0")
        self.target_size = target_size
        self.bbox_expansion = bbox_expansion

    def sample(self, state: AugmentState) -> CropResizeParams:
        """Sample deterministic crop-resize parameters.

        Parameters
        ----------
        state : AugmentState
            Input state used for API consistency.

        Returns
        -------
        CropResizeParams
            Parameters containing target size and expansion factor.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        return CropResizeParams(
            apply=True,
            target_size=self.target_size,
            bbox_expansion=self.bbox_expansion,
        )

    def apply(self, state: AugmentState, params: CropResizeParams) -> AugmentState:
        """Crop image around keypoints and update related annotations.

        Parameters
        ----------
        state : AugmentState
            Input state containing image and optional keypoints/camera matrix.
        params : CropResizeParams
            Crop-resize parameters sampled by `sample`.

        Returns
        -------
        AugmentState
            New state with resized image and transformed metadata.

        Raises
        ------
        ValueError
            If required fields fail validator checks.
        """
        if not params.apply:
            return state

        self._validate(state)
        image = state.image

        if state.pts2d is None or state.pts2d.size == 0:
            resized = cv2.resize(image, params.target_size)
            cam_K = None
            if state.cam_K is not None:
                sx = params.target_size[0] / image.shape[1]
                sy = params.target_size[1] / image.shape[0]
                cam_K = Transform2DUtils.scale(sx, sy) @ state.cam_K
            return state.clone(image=resized, cam_K=cam_K)

        bbox = self._compute_bbox(state.pts2d, params.bbox_expansion)
        crop_matrix = self._crop_matrix(bbox, params.target_size)

        warped = cv2.warpAffine(
            image, crop_matrix[:2, :], params.target_size, flags=cv2.INTER_LINEAR
        )

        pts2d = (
            Transform2DUtils.apply(state.pts2d, crop_matrix)
            if state.pts2d is not None
            else None
        )
        cam_K = crop_matrix @ state.cam_K if state.cam_K is not None else None

        extras = dict(state.extras)
        extras["crop_transform"] = crop_matrix

        return state.clone(image=warped, pts2d=pts2d, cam_K=cam_K, extras=extras)

    @staticmethod
    def _compute_bbox(
        points: NDArray[np.float32], expansion: float
    ) -> NDArray[np.float32]:
        """Compute square bbox from keypoints."""
        x_min, y_min = np.min(points[:, 0]), np.min(points[:, 1])
        x_max, y_max = np.max(points[:, 0]), np.max(points[:, 1])
        center_x = 0.5 * (x_min + x_max)
        center_y = 0.5 * (y_min + y_max)
        width = (x_max - x_min) * expansion
        height = (y_max - y_min) * expansion
        edge = max(float(width), float(height))
        return np.array(
            [center_x - 0.5 * edge, center_y - 0.5 * edge, edge, edge],
            dtype=np.float32,
        )

    @staticmethod
    def _crop_matrix(
        bbox: NDArray[np.float32], target_size: tuple[int, int]
    ) -> NDArray[np.float32]:
        """Build crop-resize transform matrix."""
        tx, ty, bw, bh = bbox
        translate = Transform2DUtils.translation(-tx, -ty)
        scale = Transform2DUtils.scale(
            target_size[0] / float(max(bw, 1.0)),
            target_size[1] / float(max(bh, 1.0)),
        )
        return scale @ translate


@dataclass(frozen=True)
class GeometricParams(BaseParams):
    """Store sampled geometric transformation parameters.

    Attributes
    ----------
    scale : float
        Isotropic scale factor applied to image, shape=N/A, default=N/A
    rotation_angle : float
        Rotation angle in radians around image center, shape=N/A, default=N/A
    translation_x : float
        Normalized horizontal translation as fraction of width, shape=N/A, default=N/A
    translation_y : float
        Normalized vertical translation as fraction of height, shape=N/A, default=N/A

    Examples
    --------
    >>> params = GeometricParams(apply=True, scale=1.0, rotation_angle=0.0, translation_x=0.0, translation_y=0.0)
    >>> params.scale
    1.0
    """

    scale: float
    rotation_angle: float
    translation_x: float
    translation_y: float


class GeometricOp(AugmentOp):
    """Apply geometric transforms to image and annotations.

    Attributes
    ----------
    scale_range : Tuple[float, float]
        Uniform sampling range for isotropic scale, shape=N/A, default=(0.85, 1.15)
    rotation_factor : float
        Standard-deviation multiplier for rotation sampling, shape=N/A, default=1.0
    translation_factor : float
        Standard-deviation multiplier for normalized translation, shape=N/A, default=0.125

    Examples
    --------
    >>> op = GeometricOp(probability=0.9)
    >>> 0.0 <= op.probability <= 1.0
    True
    """

    def __init__(
        self,
        probability: float = 0.9,
        scale_range: tuple[float, float] = (0.85, 1.15),
        rotation_factor: float = 1.0,
        translation_factor: float = 0.125,
    ):
        """Initialize GeometricOp.

        Parameters
        ----------
        probability : float, optional
            Probability to enable this augmentation. Default: 0.9.
        scale_range : Tuple[float, float], optional
            Sampling range for isotropic image scale. Default: (0.85, 1.15).
        rotation_factor : float, optional
            Multiplicative factor on sampled rotation magnitude. Default: 1.0.
        translation_factor : float, optional
            Multiplicative factor on sampled normalized translation. Default: 0.125.

        Raises
        ------
        ValueError
            If `probability` is outside [0, 1] in base-class constructor.
        """
        super().__init__(
            probability=probability,
            validator=InputValidator(
                [
                    FieldRule(
                        "image", shape=(-1, -1, 3), dtype=UINT8_DTYPE, optional=False
                    ),
                    FieldRule("pts2d", shape=(-1, 2), dtype=FLOAT32_DTYPE),
                    FieldRule("pts3d", shape=(-1, 3), dtype=FLOAT32_DTYPE),
                    FieldRule("global_rotation", shape=(3, 3), dtype=FLOAT32_DTYPE),
                    FieldRule("cam_K", shape=(3, 3), dtype=FLOAT32_DTYPE),
                ]
            ),
        )
        self.scale_range = scale_range
        self.rotation_factor = rotation_factor
        self.translation_factor = translation_factor

    def sample(self, state: AugmentState) -> GeometricParams:
        """Sample random geometric parameters.

        Parameters
        ----------
        state : AugmentState
            Input state that provides shared RNG.

        Returns
        -------
        GeometricParams
            Randomized geometric parameters with apply flag.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        apply = self._should_apply(state)
        if not apply:
            return GeometricParams(
                apply=False,
                scale=1.0,
                rotation_angle=0.0,
                translation_x=0.0,
                translation_y=0.0,
            )

        rng = state.rng
        scale = float(rng.uniform(self.scale_range[0], self.scale_range[1]))
        rotation_angle = float(rng.normal(0.0, 0.4) * self.rotation_factor)
        translation_x = float(rng.normal(0.0, 0.4) * self.translation_factor)
        translation_y = float(rng.normal(0.0, 0.4) * self.translation_factor)

        return GeometricParams(
            apply=True,
            scale=scale,
            rotation_angle=rotation_angle,
            translation_x=translation_x,
            translation_y=translation_y,
        )

    def apply(self, state: AugmentState, params: GeometricParams) -> AugmentState:
        """Apply sampled geometric transform to state fields.

        Parameters
        ----------
        state : AugmentState
            Input state containing image and optional geometry labels.
        params : GeometricParams
            Parameters controlling scale, rotation, and translation.

        Returns
        -------
        AugmentState
            New state with transformed image and annotations.

        Raises
        ------
        ValueError
            If required fields fail validator checks.
        """
        if not params.apply:
            return state

        self._validate(state)

        image = state.image
        h, w = image.shape[:2]
        center_x, center_y = w / 2.0, h / 2.0

        # Compose homogeneous transform around image center
        center_to_origin = Transform2DUtils.translation(-center_x, -center_y)
        origin_to_center = Transform2DUtils.translation(center_x, center_y)
        scale_matrix = Transform2DUtils.scale(params.scale, params.scale)
        rotation_matrix = Transform2DUtils.rotation(params.rotation_angle)
        translation_matrix = Transform2DUtils.translation(
            params.translation_x * w, params.translation_y * h
        )

        full_matrix = (
            origin_to_center
            @ translation_matrix
            @ rotation_matrix
            @ scale_matrix
            @ center_to_origin
        )
        full_matrix = full_matrix.astype(np.float32, copy=False)
        camera_matrix = (
            origin_to_center @ translation_matrix @ scale_matrix @ center_to_origin
        )
        camera_matrix = camera_matrix.astype(np.float32, copy=False)

        warped = cv2.warpAffine(
            image, full_matrix[:2, :], (w, h), flags=cv2.INTER_LINEAR
        )
        pts2d = (
            Transform2DUtils.apply(state.pts2d, full_matrix)
            if state.pts2d is not None
            else None
        )

        pts3d = None
        if state.pts3d is not None:
            # Rotate 3D points without translation for camera-frame consistency
            rot3d = rotation_matrix[:3, :3]
            pts3d = state.pts3d @ rot3d.T

        global_rotation = None
        if state.global_rotation is not None:
            rot3d = rotation_matrix[:3, :3]
            global_rotation = rot3d @ state.global_rotation

        cam_K = camera_matrix @ state.cam_K if state.cam_K is not None else None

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
class ImageDegradationParams(BaseParams):
    """Store sampled image degradation flags and deterministic seeds.

    Attributes
    ----------
    random_erasing : bool
        Whether to apply random rectangle erasing, shape=N/A, default=N/A
    erasing_seed : Optional[int]
        Deterministic seed for erasing RNG, shape=N/A, default=N/A
    motion_blur : bool
        Whether to apply directional motion blur, shape=N/A, default=N/A
    blur_seed : Optional[int]
        Deterministic seed for blur RNG, shape=N/A, default=N/A

    Examples
    --------
    >>> params = ImageDegradationParams(apply=True, random_erasing=True, erasing_seed=42, motion_blur=False, blur_seed=None)
    >>> params.random_erasing
    True
    """

    random_erasing: bool
    erasing_seed: int | None
    motion_blur: bool
    blur_seed: int | None


class ImageDegradationOp(AugmentOp):
    """Apply random erasing and motion blur degradations.

    Attributes
    ----------
    erasing_probability : float
        Probability of random erasing when operator is enabled, shape=N/A, default=0.5
    motion_blur_probability : float
        Probability of motion blur when operator is enabled, shape=N/A, default=0.5

    Examples
    --------
    >>> op = ImageDegradationOp(probability=0.5)
    >>> op.MAX_ERASING_ATTEMPTS
    100
    """

    MAX_ERASING_ATTEMPTS = 100

    def __init__(
        self,
        probability: float = 0.5,
        erasing_probability: float = 0.5,
        motion_blur_probability: float = 0.5,
    ):
        """Initialize ImageDegradationOp.

        Parameters
        ----------
        probability : float, optional
            Probability to enable this operator. Default: 0.5.
        erasing_probability : float, optional
            Probability to apply random erasing if enabled. Default: 0.5.
        motion_blur_probability : float, optional
            Probability to apply motion blur if enabled. Default: 0.5.

        Raises
        ------
        ValueError
            If `probability` is outside [0, 1] in base-class constructor.
        """
        super().__init__(
            probability=probability,
            validator=InputValidator(
                [
                    FieldRule(
                        "image", shape=(-1, -1, 3), dtype=UINT8_DTYPE, optional=False
                    )
                ]
            ),
        )
        self.erasing_probability = erasing_probability
        self.motion_blur_probability = motion_blur_probability

    def sample(self, state: AugmentState) -> ImageDegradationParams:
        """Sample degradation switches and random seeds.

        Parameters
        ----------
        state : AugmentState
            Input state providing shared RNG.

        Returns
        -------
        ImageDegradationParams
            Degradation flags and deterministic seeds.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        apply = self._should_apply(state)
        if not apply:
            return ImageDegradationParams(
                apply=False,
                random_erasing=False,
                erasing_seed=None,
                motion_blur=False,
                blur_seed=None,
            )

        rng = state.rng
        random_erasing = bool(rng.random() < self.erasing_probability)
        motion_blur = bool(rng.random() < self.motion_blur_probability)
        erasing_seed = int(rng.integers(0, 2**32)) if random_erasing else None
        blur_seed = int(rng.integers(0, 2**32)) if motion_blur else None

        return ImageDegradationParams(
            apply=True,
            random_erasing=random_erasing,
            erasing_seed=erasing_seed,
            motion_blur=motion_blur,
            blur_seed=blur_seed,
        )

    def apply(
        self, state: AugmentState, params: ImageDegradationParams
    ) -> AugmentState:
        """Apply sampled image degradations.

        Parameters
        ----------
        state : AugmentState
            Input state containing uint8 image.
        params : ImageDegradationParams
            Flags and seeds controlling degradation operations.

        Returns
        -------
        AugmentState
            New state with degraded image.

        Raises
        ------
        ValueError
            If required fields fail validator checks.
        """
        if not params.apply:
            return state

        self._validate(state)

        image = state.image.copy()

        if params.random_erasing and params.erasing_seed is not None:
            rng = np.random.default_rng(params.erasing_seed)
            image = self._random_erasing(image, rng)

        if params.motion_blur and params.blur_seed is not None:
            rng = np.random.default_rng(params.blur_seed)
            image = self._motion_blur(image, rng)

        return state.clone(image=image)

    def _random_erasing(
        self,
        image: NDArray[np.uint8],
        rng: np.random.Generator,
        area_range: tuple[float, float] = (0.02, 0.2),
        aspect_ratio_range: tuple[float, float] = (0.3, 3.3),
    ) -> NDArray[np.uint8]:
        """Erase one random rectangle in image."""
        h, w = image.shape[:2]
        area = h * w

        for _ in range(self.MAX_ERASING_ATTEMPTS):
            target_area = rng.uniform(*area_range) * area
            aspect_ratio = rng.uniform(*aspect_ratio_range)
            erase_h = int(round(np.sqrt(target_area * aspect_ratio)))
            erase_w = int(round(np.sqrt(target_area / aspect_ratio)))

            if erase_w < w and erase_h < h:
                x = int(rng.integers(0, w - erase_w + 1))
                y = int(rng.integers(0, h - erase_h + 1))
                patch = rng.uniform(0, 255, (erase_h, erase_w, 3))
                image[y : y + erase_h, x : x + erase_w] = patch
                break

        return image

    def _motion_blur(
        self,
        image: NDArray[np.uint8],
        rng: np.random.Generator,
        max_kernel_size: int = 15,
    ) -> NDArray[np.uint8]:
        """Apply directional blur with random kernel."""
        kernel_size = int(rng.integers(3, max_kernel_size + 1))
        if kernel_size % 2 == 0:
            kernel_size += 1

        angle = float(rng.uniform(0, 180))
        angle_rad = np.deg2rad(angle)

        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        cx = kernel_size // 2
        dx, dy = np.cos(angle_rad), np.sin(angle_rad)

        for i in range(kernel_size):
            x = int(cx + (i - cx) * dx)
            y = int(cx + (i - cx) * dy)
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0

        norm = kernel.sum()
        if norm > 0:
            kernel /= norm
        else:
            kernel[cx, cx] = 1.0

        result = cv2.filter2D(image, -1, kernel)
        return np.asarray(result, dtype=np.uint8)


@dataclass(frozen=True)
class ColorParams(BaseParams):
    """Store sampled color jitter factors for RGB/HSV augmentation.

    Attributes
    ----------
    hue_shift : float
        HSV hue channel offset in normalized units, shape=N/A, default=N/A
    saturation_factor : float
        HSV saturation channel multiplier, shape=N/A, default=N/A
    brightness_factor : float
        HSV value channel multiplier, shape=N/A, default=N/A
    contrast_factor : float
        RGB contrast multiplier around midpoint 127, shape=N/A, default=N/A

    Examples
    --------
    >>> params = ColorParams(apply=True, hue_shift=0.01, saturation_factor=1.0, brightness_factor=1.0, contrast_factor=1.0)
    >>> params.contrast_factor
    1.0
    """

    hue_shift: float
    saturation_factor: float
    brightness_factor: float
    contrast_factor: float


class ColorOp(AugmentOp):
    """Apply color jitter in RGB/HSV color spaces.

    Attributes
    ----------
    hue_shift_strength : float
        Scaling factor for normal-sampled hue offset, shape=N/A, default=0.05
    saturation_range : Tuple[float, float]
        Uniform range for saturation multiplier, shape=N/A, default=(0.75, 1.25)
    brightness_range : Tuple[float, float]
        Uniform range for value-channel multiplier, shape=N/A, default=(0.75, 1.25)
    contrast_range : Tuple[float, float]
        Uniform range for global contrast factor, shape=N/A, default=(0.8, 1.2)

    Examples
    --------
    >>> op = ColorOp(probability=0.8)
    >>> op.hue_shift_strength > 0
    True
    """

    def __init__(
        self,
        probability: float = 0.8,
        hue_shift_strength: float = 0.05,
        saturation_range: tuple[float, float] = (0.75, 1.25),
        brightness_range: tuple[float, float] = (0.75, 1.25),
        contrast_range: tuple[float, float] = (0.8, 1.2),
    ):
        """Initialize ColorOp.

        Parameters
        ----------
        probability : float, optional
            Probability to enable this operator. Default: 0.8.
        hue_shift_strength : float, optional
            Multiplier for sampled hue offset. Default: 0.05.
        saturation_range : Tuple[float, float], optional
            Uniform range for saturation multiplier. Default: (0.75, 1.25).
        brightness_range : Tuple[float, float], optional
            Uniform range for brightness multiplier. Default: (0.75, 1.25).
        contrast_range : Tuple[float, float], optional
            Uniform range for contrast multiplier. Default: (0.8, 1.2).

        Raises
        ------
        ValueError
            If `probability` is outside [0, 1] in base-class constructor.
        """
        super().__init__(
            probability=probability,
            validator=InputValidator(
                [
                    FieldRule(
                        "image", shape=(-1, -1, 3), dtype=UINT8_DTYPE, optional=False
                    )
                ]
            ),
        )
        self.hue_shift_strength = hue_shift_strength
        self.saturation_range = saturation_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def sample(self, state: AugmentState) -> ColorParams:
        """Sample color jitter parameters.

        Parameters
        ----------
        state : AugmentState
            Input state providing shared RNG.

        Returns
        -------
        ColorParams
            Sampled color jitter factors and apply flag.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        apply = self._should_apply(state)
        if not apply:
            return ColorParams(False, 0.0, 1.0, 1.0, 1.0)

        rng = state.rng
        hue_shift = float(rng.normal(0.0, 0.4) * self.hue_shift_strength)
        saturation = float(rng.uniform(*self.saturation_range))
        brightness = float(rng.uniform(*self.brightness_range))
        contrast = float(rng.uniform(*self.contrast_range))

        return ColorParams(True, hue_shift, saturation, brightness, contrast)

    def apply(self, state: AugmentState, params: ColorParams) -> AugmentState:
        """Apply sampled color jitter to image.

        Parameters
        ----------
        state : AugmentState
            Input state containing uint8 RGB image.
        params : ColorParams
            Color jitter factors for contrast and HSV channels.

        Returns
        -------
        AugmentState
            New state with color-jittered image.

        Raises
        ------
        ValueError
            If required fields fail validator checks.
        """
        if not params.apply:
            return state

        self._validate(state)

        image = state.image.astype(np.float32)
        image = 127.0 + (image - 127.0) * params.contrast_factor
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)

        image_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        image_hsv[..., 0] = (image_hsv[..., 0] + 180.0 * params.hue_shift) % 180.0
        image_hsv[..., 1] = np.clip(
            image_hsv[..., 1] * params.saturation_factor, 0.0, 255.0
        )
        image_hsv[..., 2] = np.clip(
            image_hsv[..., 2] * params.brightness_factor, 0.0, 255.0
        )

        image_rgb = cv2.cvtColor(image_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return state.clone(image=image_rgb)


class NoiseKind(Enum):
    """Enumerate supported noise injection types.

    Attributes
    ----------
    GAUSSIAN : str
        Additive Gaussian noise with configurable sigma, shape=N/A, default=N/A
    SALT_PEPPER : str
        Random pixel replacement with black or white values, shape=N/A, default=N/A
    POISSON : str
        Poisson-distributed noise approximated via scaled counts, shape=N/A, default=N/A

    Examples
    --------
    >>> NoiseKind.GAUSSIAN.value
    'gaussian'
    """

    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    POISSON = "poisson"


@dataclass(frozen=True)
class NoiseParams(BaseParams):
    """Store sampled noise configuration.

    Attributes
    ----------
    kind : NoiseKind
        Selected noise type to apply, shape=N/A, default=N/A
    seed : Optional[int]
        Deterministic seed for reproducible noise, shape=N/A, default=N/A
    strength : Optional[float]
        Gaussian standard deviation when `kind` is gaussian, shape=N/A, default=None
    amount : Optional[float]
        Salt-pepper ratio when `kind` is salt_pepper, shape=N/A, default=None

    Examples
    --------
    >>> params = NoiseParams(True, NoiseKind.GAUSSIAN, 1, strength=5.0)
    >>> params.kind.value
    'gaussian'
    """

    kind: NoiseKind
    seed: int | None
    strength: float | None = None
    amount: float | None = None


class NoiseOp(AugmentOp):
    """Inject Gaussian, salt-pepper, or Poisson noise.

    Attributes
    ----------
    noise_kinds : Tuple[NoiseKind, ...]
        Candidate noise types for random selection, shape=N/A, default=(gaussian, salt_pepper, poisson)
    gaussian_range : Tuple[float, float]
        Uniform range for Gaussian sigma, shape=N/A, default=(1.0, 15.0)
    salt_pepper_range : Tuple[float, float]
        Uniform range for salt-pepper corruption ratio, shape=N/A, default=(0.001, 0.01)

    Examples
    --------
    >>> op = NoiseOp(probability=0.6)
    >>> len(op.noise_kinds) > 0
    True
    """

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
        """Initialize NoiseOp.

        Parameters
        ----------
        probability : float, optional
            Probability to enable this operator. Default: 0.6.
        noise_kinds : Sequence[NoiseKind], optional
            Candidate noise types for random sampling. Default: (gaussian, salt_pepper, poisson).
        gaussian_range : Tuple[float, float], optional
            Uniform sampling range for Gaussian sigma. Default: (1.0, 15.0).
        salt_pepper_range : Tuple[float, float], optional
            Uniform sampling range for salt-pepper amount. Default: (0.001, 0.01).

        Raises
        ------
        ValueError
            If `noise_kinds` is empty.
        """
        super().__init__(
            probability=probability,
            validator=InputValidator(
                [
                    FieldRule(
                        "image", shape=(-1, -1, 3), dtype=UINT8_DTYPE, optional=False
                    )
                ]
            ),
        )
        if not noise_kinds:
            raise ValueError("noise_kinds must contain at least one noise type")
        self.noise_kinds = tuple(noise_kinds)
        self.gaussian_range = gaussian_range
        self.salt_pepper_range = salt_pepper_range

    def sample(self, state: AugmentState) -> NoiseParams:
        """Sample one noise type and its parameters.

        Parameters
        ----------
        state : AugmentState
            Input state providing shared RNG.

        Returns
        -------
        NoiseParams
            Sampled noise configuration and deterministic seed.

        Raises
        ------
        None
            This method does not raise any exceptions.
        """
        apply = self._should_apply(state)
        if not apply:
            return NoiseParams(False, NoiseKind.GAUSSIAN, None)

        rng = state.rng
        kind = self.noise_kinds[int(rng.integers(0, len(self.noise_kinds)))]
        seed = int(rng.integers(0, 2**32))

        strength = None
        amount = None

        if kind is NoiseKind.GAUSSIAN:
            strength = float(rng.uniform(*self.gaussian_range))
        elif kind is NoiseKind.SALT_PEPPER:
            amount = float(rng.uniform(*self.salt_pepper_range))

        return NoiseParams(True, kind, seed, strength, amount)

    def apply(self, state: AugmentState, params: NoiseParams) -> AugmentState:
        """Apply sampled noise to input image.

        Parameters
        ----------
        state : AugmentState
            Input state containing uint8 image.
        params : NoiseParams
            Sampled noise type and corresponding numeric parameters.

        Returns
        -------
        AugmentState
            New state with noisy image.

        Raises
        ------
        ValueError
            If noise-specific required parameters are missing, or type is unsupported.
        """
        if not params.apply or params.seed is None:
            return state

        self._validate(state)
        rng = np.random.default_rng(params.seed)
        image = state.image.astype(np.float32)

        if params.kind is NoiseKind.GAUSSIAN:
            if params.strength is None:
                raise ValueError("Gaussian noise requires a strength value")
            noise = rng.normal(0.0, params.strength, image.shape)
            image = image + noise
        elif params.kind is NoiseKind.SALT_PEPPER:
            if params.amount is None:
                raise ValueError("Salt-and-pepper noise requires an amount value")
            noisy = image.copy()
            total_pixels = noisy.shape[0] * noisy.shape[1]
            num_salt = int(np.ceil(params.amount * total_pixels * 0.5))
            num_pepper = int(np.ceil(params.amount * total_pixels * 0.5))
            if num_salt > 0:
                idx = rng.integers(0, total_pixels, num_salt)
                y = idx // noisy.shape[1]
                x = idx % noisy.shape[1]
                noisy[y, x] = 255
            if num_pepper > 0:
                idx = rng.integers(0, total_pixels, num_pepper)
                y = idx // noisy.shape[1]
                x = idx % noisy.shape[1]
                noisy[y, x] = 0
            image = noisy
        elif params.kind is NoiseKind.POISSON:
            vals = 64.0
            image = rng.poisson(image * vals) / vals
        else:
            raise ValueError(f"Unknown noise type: {params.kind}")

        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        return state.clone(image=image)


# =====================================================================================
# Pipeline Assembly
# =====================================================================================


class AugmentPipeline:
    """Chain multiple augmentation operators in sequence.

    Attributes
    ----------
    ops : List[AugmentOp]
        Ordered operators executed by `sample` and `run`, shape=N/A, default=N/A

    Examples
    --------
    >>> pipeline = AugmentPipeline([CropResizeOp()])
    >>> len(pipeline.ops)
    1
    """

    def __init__(self, ops: Sequence[AugmentOp]):
        """Initialize AugmentPipeline.

        Parameters
        ----------
        ops : Sequence[AugmentOp]
            Ordered augmentation operators for pipeline execution.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        self.ops = list(ops)

    def sample(
        self, state: AugmentState, *, propagate_state: bool = True
    ) -> list[BaseParams]:
        """Sample parameters for each operator in order.

        Parameters
        ----------
        state : AugmentState
            Input state used to drive random sampling.
        propagate_state : bool, optional
            If True, apply sampled params during sampling to update downstream context. Default: True.

        Returns
        -------
        List[BaseParams]
            Parameter list aligned with `self.ops` order.

        Raises
        ------
        ValueError
            If downstream operator application raises validator errors during propagation.
        """
        params_list: list[BaseParams] = []
        current_state = state

        for op in self.ops:
            params = op.sample(current_state)
            params_list.append(params)
            if propagate_state and params.apply:
                current_state = op.apply(current_state, params)

        return params_list

    def run(
        self, state: AugmentState, params_list: Sequence[BaseParams] | None = None
    ) -> AugmentState:
        """Execute pipeline with provided or freshly sampled params.

        Parameters
        ----------
        state : AugmentState
            Input state to augment.
        params_list : Optional[Sequence[BaseParams]], optional
            Pre-sampled params aligned with operators. If None, sample internally.

        Returns
        -------
        AugmentState
            Final state after sequential operator execution.

        Raises
        ------
        ValueError
            If `params_list` length does not match number of operators.
        """
        current_state = state
        if params_list is None:
            params_list = self.sample(state, propagate_state=False)

        if len(params_list) != len(self.ops):
            raise ValueError("params_list length must match the number of operators")

        for op, params in zip(self.ops, params_list):
            if params.apply:
                current_state = op.apply(current_state, params)

        return current_state


class SequenceAugmentor:
    """Replay shared augmentation params across frame sequences.

    Attributes
    ----------
    pipeline : AugmentPipeline
        Pipeline used for parameter sampling and replay, shape=N/A, default=N/A

    Examples
    --------
    >>> seq_aug = SequenceAugmentor(build_default_pipeline())
    >>> isinstance(seq_aug.pipeline, AugmentPipeline)
    True
    """

    def __init__(self, pipeline: AugmentPipeline):
        """Initialize SequenceAugmentor.

        Parameters
        ----------
        pipeline : AugmentPipeline
            Pipeline used for per-frame replay.

        Raises
        ------
        None
            This constructor does not raise any exceptions.
        """
        self.pipeline = pipeline

    def run(
        self, frames: Sequence[AugmentState], reference_index: int = 0
    ) -> list[AugmentState]:
        """Apply one sampled parameter set to all frames.

        Parameters
        ----------
        frames : Sequence[AugmentState]
            Sequence of frame states to augment.
        reference_index : int, optional
            Frame index used to sample shared parameters. Default: 0.

        Returns
        -------
        List[AugmentState]
            Augmented frame states with temporally consistent parameters.

        Raises
        ------
        IndexError
            If `reference_index` is outside frame bounds.
        """
        if not frames:
            return []
        if not (0 <= reference_index < len(frames)):
            raise IndexError("reference_index is out of bounds")

        reference_state = frames[reference_index]
        params = self.pipeline.sample(reference_state, propagate_state=True)

        augmented: list[AugmentState] = []
        for frame in frames:
            augmented.append(self.pipeline.run(frame, params))

        return augmented


# =====================================================================================
# Default Pipeline Example
# =====================================================================================


def build_default_pipeline() -> AugmentPipeline:
    """Build the default augmentation pipeline for hand data.

    Parameters
    ----------
    None
        This function does not take any parameters.

    Returns
    -------
    AugmentPipeline
        Pipeline composed of crop/geometry/degradation/color/noise ops.

    Raises
    ------
    None
        This function does not raise any exceptions.
    """
    ops: list[AugmentOp] = [
        CropResizeOp(target_size=(256, 256), bbox_expansion=1.2),
        GeometricOp(probability=0.9),
        ImageDegradationOp(
            probability=0.5, erasing_probability=0.5, motion_blur_probability=0.5
        ),
        ColorOp(probability=0.8),
        NoiseOp(probability=0.6),
    ]
    return AugmentPipeline(ops)


if __name__ == "__main__":
    dummy_state = AugmentState(
        image=np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        pts2d=np.array([[100.0, 150.0], [200.0, 250.0]], dtype=np.float32),
        pts3d=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        cam_K=np.eye(3, dtype=np.float32),
    )

    pipeline = build_default_pipeline()
    params = pipeline.sample(dummy_state)
    augmented_state = pipeline.run(dummy_state, params)
    print("Augmented image shape:", augmented_state.image.shape)

    sequencer = SequenceAugmentor(pipeline)
    sequence = [dummy_state.clone(image=dummy_state.image.copy()) for _ in range(4)]
    augmented_sequence = sequencer.run(sequence)
    print("Sequence augmentation sample count:", len(augmented_sequence))
