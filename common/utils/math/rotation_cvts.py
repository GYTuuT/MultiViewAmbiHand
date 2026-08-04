from typing import TypeVar

import torch
import torch.nn.functional as F
from numpy import ndarray
from torch import Tensor

Device = str | torch.device

_rotType = TypeVar("_rotType", Tensor, ndarray)


"""
======================================================================================================
The below code is copied from:
https://github.com/facebookresearch/pytorch3d/blob/master/pytorch3d/transforms/rotation_conversions.py
======================================================================================================
"""

"""
The transformation matrices returned from the functions in this file assume
the points on which the transformation will be applied are column vectors.
i.e. the R matrix is structured as

    R = [
            [Rxx, Rxy, Rxz],
            [Ryx, Ryy, Ryz],
            [Rzx, Rzy, Rzz],
        ]  # (3, 3)

This matrix can be applied to column vectors by post multiplication
by the points e.g.

    points = [[0], [1], [2]]  # (3 x 1) xyz coordinates of a point
    transformed_points = R * points

To apply the same matrix to points which are row vectors, the R matrix
can be transposed and pre multiplied by the points:

e.g.
    points = [[0, 1, 2]]  # (1 x 3) xyz coordinates of a point
    transformed_points = points * R.transpose(1, 0)
"""


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def _copysign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Return a tensor where each element has the absolute value taken from the,
    corresponding element of a, with sign taken from the corresponding
    element of b. This is like the standard copysign floating-point operation,
    but is not careful about negative 0 and NaN.

    Args:
        a: source tensor.
        b: tensor whose signs will be used, of the same shape as a.

    Returns:
        Tensor of the same shape as a with the signs of b.
    """
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack(
                [q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1
            ),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack(
                [m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1
            ),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack(
                [m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1
            ),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack(
                [m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1
            ),
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is small,
    # the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)
    out = quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))
    return standardize_quaternion(out)


def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    """
    Return the rotation matrices for one of the rotations about an axis
    of which Euler angles describe, for each value of the angle given.

    Args:
        axis: Axis label "X" or "Y or "Z".
        angle: any shape tensor of Euler angles in radians

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """

    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("letter must be either X, Y or Z.")

    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(
    euler_angles: torch.Tensor, convention: str
) -> torch.Tensor:
    """
    Convert rotations given as Euler angles in radians to rotation matrices.

    Args:
        euler_angles: Euler angles in radians as tensor of shape (..., 3).
        convention: Convention string of three uppercase letters from
            {"X", "Y", and "Z"}.

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]
    # return functools.reduce(torch.matmul, matrices)
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])


def _angle_from_tan(
    axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool
) -> torch.Tensor:
    """
    Extract the first or third Euler angle from the two members of
    the matrix which are positive constant times its sine and cosine.

    Args:
        axis: Axis label "X" or "Y or "Z" for the angle we are finding.
        other_axis: Axis label "X" or "Y or "Z" for the middle axis in the
            convention.
        data: Rotation matrices as tensor of shape (..., 3, 3).
        horizontal: Whether we are looking for the angle for the third axis,
            which means the relevant entries are in the same row of the
            rotation matrix. If not, they are in the same column.
        tait_bryan: Whether the first and third axes in the convention differ.

    Returns:
        Euler Angles in radians for each matrix in data as a tensor
        of shape (...).
    """

    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return torch.atan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return torch.atan2(-data[..., i2], data[..., i1])
    return torch.atan2(data[..., i2], -data[..., i1])


def _index_from_letter(letter: str) -> int:
    if letter == "X":
        return 0
    if letter == "Y":
        return 1
    if letter == "Z":
        return 2
    raise ValueError("letter must be either X, Y or Z.")


def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to Euler angles in radians.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
        convention: Convention string of three uppercase letters.

    Returns:
        Euler angles in radians as tensor of shape (..., 3).
    """
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = torch.asin(
            matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0)
        )
    else:
        central_angle = torch.acos(matrix[..., i0, i0])

    o = (
        _angle_from_tan(
            convention[0], convention[1], matrix[..., i2], False, tait_bryan
        ),
        central_angle,
        _angle_from_tan(
            convention[2], convention[1], matrix[..., i0, :], True, tait_bryan
        ),
    )
    return torch.stack(o, -1)


def random_quaternions(
    n: int,
    dtype: torch.dtype | None = None,
    device: Device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Generate random quaternions representing rotations,
    i.e. versors with nonnegative real part.

    Args:
        n: Number of quaternions in a batch to return.
        dtype: Type to return.
        device: Desired device of returned tensor. Default:
            uses the current device for the default tensor type.
        generator: Optional random number generator for reproducibility.

    Returns:
        Quaternions as tensor of shape (N, 4).
    """
    if isinstance(device, str):
        device = torch.device(device)
    o = torch.randn((n, 4), dtype=dtype, device=device, generator=generator)
    s = (o * o).sum(1)
    o = o / _copysign(torch.sqrt(s), o[:, 0])[:, None]
    return o


def random_rotations(
    n: int,
    dtype: torch.dtype | None = None,
    device: Device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Generate random rotations as 3x3 rotation matrices.

    Args:
        n: Number of rotation matrices in a batch to return.
        dtype: Type to return.
        device: Device of returned tensor. Default: if None,
            uses the current device for the default tensor type.
        generator: Optional random number generator for reproducibility.

    Returns:
        Rotation matrices as tensor of shape (n, 3, 3).
    """
    quaternions = random_quaternions(
        n, dtype=dtype, device=device, generator=generator
    )
    return quaternion_to_matrix(quaternions)


def random_rotation(
    dtype: torch.dtype | None = None, device: Device | None = None
) -> torch.Tensor:
    """
    Generate a single random 3x3 rotation matrix.

    Args:
        dtype: Type to return
        device: Device of returned tensor. Default: if None,
            uses the current device for the default tensor type

    Returns:
        Rotation matrix as tensor of shape (3, 3).
    """
    return random_rotations(1, dtype, device)[0]


def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert a unit quaternion to a standard form: one in which the real
    part is non negative.

    Args:
        quaternions: Quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Standardized quaternions as tensor of shape (..., 4).
    """
    return torch.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)


def quaternion_raw_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions.
    Usual torch rules for broadcasting apply.

    Args:
        a: Quaternions as tensor of shape (..., 4), real part first.
        b: Quaternions as tensor of shape (..., 4), real part first.

    Returns:
        The product of a and b, a tensor of quaternions shape (..., 4).
    """
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions representing rotations, returning the quaternion
    representing their composition, i.e. the versor with nonnegative real part.
    Usual torch rules for broadcasting apply.

    Args:
        a: Quaternions as tensor of shape (..., 4), real part first.
        b: Quaternions as tensor of shape (..., 4), real part first.

    Returns:
        The product of a and b, a tensor of quaternions of shape (..., 4).
    """
    ab = quaternion_raw_multiply(a, b)
    return standardize_quaternion(ab)


def quaternion_invert(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Given a quaternion representing rotation, get the quaternion representing
    its inverse.

    Args:
        quaternion: Quaternions as tensor of shape (..., 4), with real part
            first, which must be versors (unit quaternions).

    Returns:
        The inverse, a tensor of quaternions of shape (..., 4).
    """

    scaling = torch.tensor([1, -1, -1, -1], device=quaternion.device)
    return quaternion * scaling


def quaternion_apply(quaternion: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """
    Apply the rotation given by a quaternion to a 3D point.
    Usual torch rules for broadcasting apply.

    Args:
        quaternion: Tensor of quaternions, real part first, of shape (..., 4).
        point: Tensor of 3D points of shape (..., 3).

    Returns:
        Tensor of rotated points of shape (..., 3).
    """
    if point.size(-1) != 3:
        raise ValueError(f"Points are not in 3D, {point.shape}.")
    real_parts = point.new_zeros(point.shape[:-1] + (1,))
    point_as_quaternion = torch.cat((real_parts, point), -1)
    out = quaternion_raw_multiply(
        quaternion_raw_multiply(quaternion, point_as_quaternion),
        quaternion_invert(quaternion),
    )
    return out[..., 1:]


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as axis/angle to rotation matrices.

    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to axis/angle.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as axis/angle to quaternions.

    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    quaternions = torch.cat(
        [torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1
    )
    return quaternions


def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to axis/angle.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    return quaternions[..., 1:] / sin_half_angles_over_angles


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1].
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """
    Converts rotation matrices to 6D rotation representation by Zhou et al. [1]
    by dropping the last row. Note that 6D representation is not unique.
    Args:
        matrix: batch of rotation matrices of size (*, 3, 3)

    Returns:
        6D rotation representation, of size (*, 6)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """
    batch_dim = matrix.size()[:-2]
    return matrix[..., :2, :].clone().reshape(batch_dim + (6,))


"""

======================================================================================================
The above code is copied from:
https://github.com/facebookresearch/pytorch3d/blob/master/pytorch3d/transforms/rotation_conversions.py
======================================================================================================
"""


class RotationCvt:
    # ----------
    @staticmethod
    def euler_2_rmt(euler: _rotType, order: str = "XYZ") -> _rotType:
        """
        Convert euler angles to rotation matrix

        Args:
        ----
            euler: [..., 3]
                the input euler angles
            order: str
                the order of euler angles
        Returns:
        ----
            rmt: [..., 3, 3]
                the output rotation matrix
        """
        if isinstance(euler, Tensor):
            return euler_angles_to_matrix(euler, order)
        elif isinstance(euler, ndarray):
            return euler_angles_to_matrix(torch.from_numpy(euler), order).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rmt_2_euler(rmt: _rotType, order: str = "XYZ") -> _rotType:
        """
        Convert rotation matrix to euler angles

        Args:
        ----
            rmt: [..., 3, 3]
                the input rotation matrix
            order: str
                the order of euler angles
        Returns:
        ----
            euler: [..., 3]
                the output euler angles
        """
        if isinstance(rmt, Tensor):
            return matrix_to_euler_angles(rmt, order)
        elif isinstance(rmt, ndarray):
            return matrix_to_euler_angles(torch.from_numpy(rmt), order).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rvc_2_rmt(rvc: _rotType) -> _rotType:
        """
        Convert rotation vector (axis angle) to rotation matrix

        Args:
        ----
            rvc: [..., 3]
                the input rotation vector (axis angle)
        Returns:
        ----
            rmt: [..., 3, 3]
                the output rotation matrix
        """
        if isinstance(rvc, Tensor):
            return axis_angle_to_matrix(rvc)
        elif isinstance(rvc, ndarray):
            return axis_angle_to_matrix(torch.from_numpy(rvc)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rmt_2_rvc(rmt: _rotType) -> _rotType:
        """
        Convert rotation matrix to rotation vector (axis angle)

        Args:
        ----
            rmt: [..., 3, 3]
                the input rotation matrix
        Returns:
        ----
            rvc: [..., 3]
                the output rotation vector (axis angle)
        """
        if isinstance(rmt, Tensor):
            return matrix_to_axis_angle(rmt)
        elif isinstance(rmt, ndarray):
            return matrix_to_axis_angle(torch.from_numpy(rmt)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def r6d_2_rmt(r6d: _rotType) -> _rotType:
        """
        Convert rotation 6d to rotation matrix

        Args:
        ----
            r6d: [..., 6]
                the input rotation 6d
        Returns:
        ----
            rmt: [..., 3, 3]
                the output rotation matrix
        """
        if isinstance(r6d, Tensor):
            return rotation_6d_to_matrix(r6d)
        elif isinstance(r6d, ndarray):
            return rotation_6d_to_matrix(torch.from_numpy(r6d)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rmt_2_r6d(rmt: _rotType) -> _rotType:
        """
        Convert rotation matrix to rotation 6d

        Args:
        ----
            rmt: [..., 3, 3]
                the input rotation matrix
        Returns:
        ----
            r6d: [..., 6]
                the output rotation 6d
        """
        if isinstance(rmt, Tensor):
            return matrix_to_rotation_6d(rmt)
        elif isinstance(rmt, ndarray):
            return matrix_to_rotation_6d(torch.from_numpy(rmt)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rmt_2_quat(rmt: _rotType) -> _rotType:
        """
        Convert rotation matrix to quaternion

        Args:
        ----
            rmt: [..., 3, 3]
                the input rotation matrix
        Returns:
        ----
            quaternion: [..., 4]
                the output quaternion
        """
        if isinstance(rmt, Tensor):
            return matrix_to_quaternion(rmt)
        elif isinstance(rmt, ndarray):
            return matrix_to_quaternion(torch.from_numpy(rmt)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def quat_2_rmt(quaternion: _rotType) -> _rotType:
        """
        Convert quaternion to rotation matrix

        Args:
        ----
            quaternion: [..., 4]
                the input quaternion
        Returns:
        ----
            rmt: [..., 3, 3]
                the output rotation matrix
        """
        if isinstance(quaternion, Tensor):
            return quaternion_to_matrix(quaternion)
        elif isinstance(quaternion, ndarray):
            return quaternion_to_matrix(torch.from_numpy(quaternion)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def quat_2_rvc(quaternion: _rotType) -> _rotType:
        """
        Convert quaternion to rotation vector (axis angle)
        """
        if isinstance(quaternion, Tensor):
            return quaternion_to_axis_angle(quaternion)
        elif isinstance(quaternion, ndarray):
            return quaternion_to_axis_angle(torch.from_numpy(quaternion)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ----------
    @staticmethod
    def rvc_2_quat(rvc: _rotType) -> _rotType:
        """
        Convert rotation vector (axis angle) to quaternion
        """
        if isinstance(rvc, Tensor):
            return axis_angle_to_quaternion(rvc)
        elif isinstance(rvc, ndarray):
            return axis_angle_to_quaternion(torch.from_numpy(rvc)).numpy()
        else:
            raise ValueError("The input type is not supported.")

    # ============================
    @staticmethod
    def orthogonalize_r6d_tensor(r6d: Tensor, eps: float = 1e-6) -> Tensor:
        """Project a 6D rotation representation back to an orthonormal frame.

        Args:
            r6d: Tensor with shape [..., 6] where the first 3 elements encode the
                first column of a rotation matrix and the last 3 encode the second.
            eps: Numerical safeguard used when normalising vectors.

        Returns:
            Tensor with the same shape as ``r6d`` whose columns are orthonormal.
        """
        if r6d.dim() < 1:
            raise ValueError(
                f"Input tensor must have at least 1 dimension, got {r6d.dim()}"
            )

        if r6d.shape[-1] != 6:
            raise ValueError(
                f"Last dimension of input must be 6, got {r6d.shape[-1]}"
            )

        if r6d.numel() == 0:
            return r6d.clone()

        # Replace NaN/Inf early to keep the downstream algebra finite.
        r6d = torch.nan_to_num(r6d, nan=0.0, posinf=0.0, neginf=0.0)

        original_shape = r6d.shape
        flat = r6d.reshape(-1, 6)

        # Split the two columns that define the 3x3 rotation matrix.
        col0_raw = flat[:, 0:3]
        col1_raw = flat[:, 3:6]

        # Normalise the first column, falling back to the canonical x-axis when needed.
        col0_norm = torch.linalg.norm(col0_raw, dim=-1, keepdim=True)
        fallback_col0 = torch.tensor(
            [[1.0, 0.0, 0.0]], device=r6d.device, dtype=r6d.dtype
        )
        col0 = col0_raw / torch.clamp(col0_norm, min=eps)
        col0 = torch.where(col0_norm < eps, fallback_col0.expand_as(col0), col0)
        col0 = F.normalize(col0, dim=-1, eps=eps)

        # Gram-Schmidt: remove the component of the second column along the first.
        projection = torch.sum(col0 * col1_raw, dim=-1, keepdim=True)
        col1 = col1_raw - projection * col0

        # If the adjusted second column is too small, pick a stable orthogonal fallback.
        col1_norm = torch.linalg.norm(col1, dim=-1, keepdim=True)
        needs_fallback_col1 = col1_norm < eps
        if needs_fallback_col1.any():
            canonical = torch.eye(3, device=r6d.device, dtype=r6d.dtype)  # (3, 3)
            dots = torch.matmul(col0, canonical.t())  # (N, 3)
            # Pick the axis least aligned with col0 to avoid near-zero cross products.
            axis_index = torch.argmin(torch.abs(dots), dim=-1)
            fallback_col1 = canonical[axis_index]
            fallback_col1 = (
                fallback_col1
                - torch.sum(fallback_col1 * col0, dim=-1, keepdim=True) * col0
            )
            fallback_col1 = F.normalize(fallback_col1, dim=-1, eps=eps)
            col1 = torch.where(
                needs_fallback_col1.expand_as(col1), fallback_col1, col1
            )

        # Final re-orthogonalisation and normalisation of the second column.
        col1 = col1 - torch.sum(col0 * col1, dim=-1, keepdim=True) * col0
        col1 = F.normalize(col1, dim=-1, eps=eps)

        # Build the full rotation matrix to double-check orientation.
        col2 = torch.cross(col0, col1, dim=-1)
        col2 = F.normalize(col2, dim=-1, eps=eps)

        # If any row still degenerates, fall back to identity to avoid NaNs downstream.
        stacked = torch.stack([col0, col1, col2], dim=-1)  # (N, 3, 3)
        bad_rows = ~torch.isfinite(stacked).all(dim=(-2, -1))
        if bad_rows.any():
            identity = torch.eye(3, device=r6d.device, dtype=r6d.dtype).expand(
                col0.shape[0], -1, -1
            )
            stacked = torch.where(bad_rows.view(-1, 1, 1), identity, stacked)

        # Return the first two columns in 6D form.
        r6d_orth = torch.cat([stacked[:, :, 0], stacked[:, :, 1]], dim=-1).reshape(
            original_shape
        )

        # Final NaN/Inf guard.
        if not torch.isfinite(r6d_orth).all():
            identity_r6d = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=r6d.device, dtype=r6d.dtype
            )
            r6d_orth = identity_r6d.expand_as(r6d_orth)

        return r6d_orth

    # --------------
    @staticmethod
    def orthogonalize_rotation_matrix(rmt: Tensor, eps: float = 1e-6) -> Tensor:
        """
        Project a rotation matrix to the closest special orthogonal matrix.

        Args:
            rmt: Tensor with shape [..., 3, 3]
            eps: Numerical safeguard used when normalising vectors.

        Returns:
            Tensor with the same shape as ``rmt`` whose columns are orthonormal.
        """
        if rmt.dim() < 2:
            raise ValueError(
                f"Input tensor must have at least 2 dimensions, got {rmt.dim()}"
            )

        if rmt.shape[-2:] != (3, 3):
            raise ValueError(
                f"Last two dimensions of input must be 3x3, got {rmt.shape[-2:]}"
            )

        if rmt.numel() == 0:
            return rmt.clone()

        rmt = torch.nan_to_num(rmt, nan=0.0, posinf=0.0, neginf=0.0)

        original_shape = rmt.shape
        flat = rmt.reshape(-1, 3, 3)

        col0_raw = flat[:, :, 0]
        col1_raw = flat[:, :, 1]

        col0_norm = torch.linalg.norm(col0_raw, dim=-1, keepdim=True)
        fallback_col0 = torch.tensor(
            [[1.0, 0.0, 0.0]], device=rmt.device, dtype=rmt.dtype
        )
        col0 = col0_raw / torch.clamp(col0_norm, min=eps)
        col0 = torch.where(col0_norm < eps, fallback_col0.expand_as(col0), col0)
        col0 = F.normalize(col0, dim=-1, eps=eps)

        projection = torch.sum(col0 * col1_raw, dim=-1, keepdim=True)
        col1 = col1_raw - projection * col0

        col1_norm = torch.linalg.norm(col1, dim=-1, keepdim=True)
        needs_fallback_col1 = col1_norm < eps
        if needs_fallback_col1.any():
            canonical = torch.eye(3, device=rmt.device, dtype=rmt.dtype)
            dots = torch.matmul(col0, canonical.t())
            axis_index = torch.argmin(torch.abs(dots), dim=-1)
            fallback_col1 = canonical[axis_index]
            fallback_col1 = (
                fallback_col1
                - torch.sum(fallback_col1 * col0, dim=-1, keepdim=True) * col0
            )
            fallback_col1 = F.normalize(fallback_col1, dim=-1, eps=eps)
            col1 = torch.where(
                needs_fallback_col1.expand_as(col1), fallback_col1, col1
            )

        col1 = col1 - torch.sum(col0 * col1, dim=-1, keepdim=True) * col0
        col1 = F.normalize(col1, dim=-1, eps=eps)

        col2 = torch.cross(col0, col1, dim=-1)
        col2 = F.normalize(col2, dim=-1, eps=eps)

        stacked = torch.stack([col0, col1, col2], dim=-1)

        det = torch.linalg.det(stacked)
        neg_det = det < 0
        if neg_det.any():
            col2 = torch.where(neg_det.view(-1, 1), -col2, col2)
            stacked = torch.stack([col0, col1, col2], dim=-1)

        bad_rows = ~torch.isfinite(stacked).all(dim=(-2, -1))
        if bad_rows.any():
            identity = torch.eye(3, device=rmt.device, dtype=rmt.dtype).expand(
                col0.shape[0], -1, -1
            )
            stacked = torch.where(bad_rows.view(-1, 1, 1), identity, stacked)

        rmt_orth = stacked.reshape(original_shape)

        if not torch.isfinite(rmt_orth).all():
            identity = torch.eye(3, device=rmt.device, dtype=rmt.dtype)
            view_shape = (1,) * (rmt_orth.dim() - 2) + (3, 3)
            identity = identity.view(view_shape).expand_as(rmt_orth)
            rmt_orth = torch.where(torch.isfinite(rmt_orth), rmt_orth, identity)

        return rmt_orth
