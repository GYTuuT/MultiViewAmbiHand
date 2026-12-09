#pragma once

#include <ATen/OpMathType.h>

#include <cmath>

namespace rotation_native {

// Native rotation-representation conversions for inference.
//
// Each public conversion mirrors the Python function of the same name in
// common/utils/geometry/rotation_conversions.py (the PyTorch3D copy); helpers
// name the reference they follow. Keep formulas, branch conditions and
// rounding aligned with the Python module.
//
// Conventions:
//   - Rotation matrices act on column vectors: p_out = R @ p. A 3x3 matrix is
//     stored row-major, m[3*row + column].
//   - Quaternions are real-first (w, x, y, z). Axis-angle vectors and Euler
//     angles are in radians; an axis-angle magnitude is the full angle.
//   - The ordinary 6D representation packs the first two matrix rows. The
//     explicit repair entry point interprets its two 3-vectors as columns and
//     returns the first two columns; do not interchange the layouts.
//
// Precision: T is the input dtype. Elementwise arithmetic is performed and
// rounded in T, matching the tensor reference's per-operation dtype. Reduction
// and transcendental helpers (norm3, dot, matmul3 and the sin/cos/atan2/asin/
// acos calls) accumulate in Math<T> (float for half and bfloat16) and round
// the result back to T. norm3 and dot reproduce the reference's reduction
// order because callers compare their results against eps to select fallback
// branches.

// Operation table: Python-facing name, flat input width, flat output width.
// Width 9 is a row-major 3x3 matrix; every other width is a single vector. The
// enum and the dispatch chain below are generated from this list, so keep the
// widths in sync with the tensor layouts.
#define ROTATION_OPERATIONS(X)           \
    X(quaternion_to_matrix, 4, 9)        \
    X(matrix_to_quaternion, 9, 4)        \
    X(axis_angle_to_quaternion, 3, 4)    \
    X(quaternion_to_axis_angle, 4, 3)    \
    X(axis_angle_to_matrix, 3, 9)        \
    X(matrix_to_axis_angle, 9, 3)        \
    X(euler_angles_to_matrix, 3, 9)      \
    X(matrix_to_euler_angles, 9, 3)      \
    X(rotation_6d_to_matrix, 6, 9)       \
    X(matrix_to_rotation_6d, 9, 6)       \
    X(orthogonalize_r6d_tensor, 6, 6)    \
    X(orthogonalize_rotation_matrix, 9, 9)

enum class Operation {
#define ROTATION_ENUM(name, input, output) name,
    ROTATION_OPERATIONS(ROTATION_ENUM)
#undef ROTATION_ENUM
};

// Axis indices in product order: 0 = X, 1 = Y, 2 = Z.
struct Axes { int first, middle, last; };

// Shared thresholds and scales. Names mirror the Python reference constants
// where one exists.
constexpr double kMatrixToQuaternionFloor = 0.1;  // divisor floor
constexpr double kSmallAngleThreshold = 1e-6;     // radians
// Default eps of F.normalize used by the ordinary 6D conversion. Cast to T
// before use, so FP16 rounds it to zero; that is the documented behavior for
// all-zero FP16 input.
constexpr double kOrdinary6dEps = 1e-12;

// Internal accumulator type for half and bfloat16.
template <typename T> using Math = at::opmath_type<T>;

template <bool ContiguousComponents = true, typename T>
C10_HOST_DEVICE inline T norm3(const T* v) {
    const Math<T> x = v[0], y = v[1], z = v[2];
    // The summation order must match the tensor reference's reduction so that
    // near-threshold fallback decisions agree. CPU reduces contiguous
    // components with fused squares; CUDA's three-element reduction combines
    // lanes 0 and 2 before lane 1.
#if defined(__CUDA_ARCH__)
    return T(std::sqrt((x*x + z*z) + y*y));
#else
    if constexpr (ContiguousComponents) {
        return T(std::sqrt(std::fma(z, z, std::fma(y, y, x*x))));
    }
    return T(std::sqrt((x*x + y*y) + z*z));
#endif
}

template <int N, typename T>
C10_HOST_DEVICE inline T dot(const T* a, const T* b) {
#if defined(__CUDA_ARCH__)
    // Match the tensor reduction order: even components first, then odd ones.
    // The projection feeds the near-threshold fallback branch.
    const Math<T> even_terms = Math<T>(a[0]*b[0]) + Math<T>(a[2]*b[2]);
    Math<T> odd_terms = a[1]*b[1];
    if constexpr (N == 4) odd_terms += Math<T>(a[3]*b[3]);
    return T(even_terms + odd_terms);
#else
    Math<T> sum = 0;
    for (int i = 0; i < N; ++i) sum += Math<T>(a[i] * b[i]);
    return T(sum);
#endif
}

template <typename T>
C10_HOST_DEVICE inline void quaternion_to_matrix(const T* q, T* m) {
    const T w = q[0], x = q[1], y = q[2], z = q[3];
    // two_s = 2 / |q|^2. A zero quaternion divides by zero and produces NaNs,
    // as in the reference.
    const T two_s = T(2) / dot<4>(q, q);
    m[0] = T(1) - two_s * (y*y + z*z);
    m[1] = two_s * (x*y - z*w);
    m[2] = two_s * (x*z + y*w);
    m[3] = two_s * (x*y + z*w);
    m[4] = T(1) - two_s * (x*x + z*z);
    m[5] = two_s * (y*z - x*w);
    m[6] = two_s * (x*z - y*w);
    m[7] = two_s * (y*z + x*w);
    m[8] = T(1) - two_s * (x*x + y*y);
}

// Recover the quaternion from its largest-magnitude component, as in
// rotation_conversions.py::matrix_to_quaternion.
template <typename T>
C10_HOST_DEVICE inline void matrix_to_quaternion(const T* m, T* q) {
    const T m00 = m[0], m01 = m[1], m02 = m[2];
    const T m10 = m[3], m11 = m[4], m12 = m[5];
    const T m20 = m[6], m21 = m[7], m22 = m[8];
    T q_abs[4] = {
        T(1) + m00 + m11 + m22, T(1) + m00 - m11 - m22,
        T(1) - m00 + m11 - m22, T(1) - m00 - m11 + m22,
    };
    int best = 0;
    for (int i = 0; i < 4; ++i) {
        q_abs[i] = q_abs[i] > T(0) ? T(std::sqrt(Math<T>(q_abs[i]))) : T(0);
        if (q_abs[i] > q_abs[best]) best = i;
    }
    // Every row uses the selected diagonal, so only row `best` is a complete candidate.
    const T diagonal = q_abs[best] * q_abs[best];
    const T quat_by_rijk[4][4] = {
        {diagonal, m21 - m12, m02 - m20, m10 - m01},
        {m21 - m12, diagonal, m10 + m01, m02 + m20},
        {m02 - m20, m10 + m01, diagonal, m12 + m21},
        {m10 - m01, m20 + m02, m21 + m12, diagonal},
    };
    const T floor = T(kMatrixToQuaternionFloor);
    const T divisor = T(2) * (q_abs[best] < floor ? floor : q_abs[best]);
    for (int i = 0; i < 4; ++i) q[i] = quat_by_rijk[best][i] / divisor;
    // standardize_quaternion keeps the real part nonnegative.
    if (q[0] < T(0)) {
        for (int i = 0; i < 4; ++i) q[i] = -q[i];
    }
}

// Returns sin(angle/2)/angle. For |angle| < kSmallAngleThreshold, use the
// reference's Taylor branch: sin(x/2)/x ~ 1/2 - x^2/48. `half_angle` must be
// angle/2.
template <typename T>
C10_HOST_DEVICE inline T sin_half_angle_over_angle(T half_angle, T angle) {
    if (std::abs(Math<T>(angle)) < Math<T>(T(kSmallAngleThreshold))) {
        return T(0.5) - angle * angle / T(48);
    }
    return T(std::sin(Math<T>(half_angle))) / angle;
}

template <typename T>
C10_HOST_DEVICE inline void axis_angle_to_quaternion(const T* axis_angle, T* q) {
    const T angle = norm3(axis_angle), half_angle = angle * T(0.5);
    const T half_sine_over_angle = sin_half_angle_over_angle(half_angle, angle);
    q[0] = T(std::cos(Math<T>(half_angle)));
    for (int i = 0; i < 3; ++i) q[i+1] = axis_angle[i] * half_sine_over_angle;
}

// The input sign selects the angle branch, including angles above pi.
template <typename T>
C10_HOST_DEVICE inline void quaternion_to_axis_angle(const T* q, T* axis_angle) {
    const T half_angle = T(std::atan2(Math<T>(norm3(q+1)), Math<T>(q[0])));
    const T half_sine_over_angle =
        sin_half_angle_over_angle(half_angle, T(2) * half_angle);
    for (int i = 0; i < 3; ++i) axis_angle[i] = q[i+1] / half_sine_over_angle;
}

// Row-major matrix of a right-handed rotation about one coordinate axis,
// matching rotation_conversions.py::_axis_angle_rotation. `u` and `v` are the
// other two axes in cyclic order; a positive angle rotates +u toward +v, so
// R[u][v] = -sin and R[v][u] = +sin.
template <typename T>
C10_HOST_DEVICE inline void axis_rotation(int axis, T angle, T* m) {
    const int u = (axis+1)%3, v = (axis+2)%3;
    const T sine = T(std::sin(Math<T>(angle)));
    const T cosine = T(std::cos(Math<T>(angle)));
    for (int k = 0; k < 9; ++k) m[k] = T(0);
    m[3*axis+axis] = T(1);
    m[3*u+u] = m[3*v+v] = cosine;
    m[3*u+v] = -sine;
    m[3*v+u] = sine;
}

// Row-major 3x3 product; the accumulation order is row-major k, matching the
// reference's tensor matmul.
template <typename T>
C10_HOST_DEVICE inline void matmul3(const T* a, const T* b, T* out) {
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            Math<T> sum = 0;
            for (int k = 0; k < 3; ++k) {
                sum += Math<T>(a[3*row+k]) * Math<T>(b[3*k+col]);
            }
            out[3*row+col] = T(sum);
        }
    }
}

// Mirrors rotation_conversions.py::_angle_from_tan. The first Euler angle is
// read from a fixed column (reads_row == false) and the third from a fixed row
// (reads_row == true). i1/i2 are the entries that are a positive constant times
// sin(angle) and cos(angle); they swap when the entries lie in a row.
template <typename T>
C10_HOST_DEVICE inline T outer_angle(int angle_axis, int middle_axis, const T* m,
                                     int line_index, bool reads_row,
                                     bool is_tait_bryan) {
    const int i1 = reads_row ? (angle_axis+1)%3 : (angle_axis+2)%3;
    const int i2 = reads_row ? (angle_axis+2)%3 : (angle_axis+1)%3;
    const Math<T> entry_i1 =
        reads_row ? m[3*line_index + i1] : m[3*i1 + line_index];
    const Math<T> entry_i2 =
        reads_row ? m[3*line_index + i2] : m[3*i2 + line_index];
    // even: the two axes are consecutive in cyclic order (XY, YZ, ZX).
    const bool even = middle_axis == (angle_axis+1)%3;
    if (reads_row == even) return T(std::atan2(entry_i1, entry_i2));
    if (is_tait_bryan) return T(std::atan2(-entry_i2, entry_i1));
    return T(std::atan2(entry_i2, -entry_i1));
}

// Divides by max(length, eps), matching F.normalize / torch.clamp. `length`
// must be the norm of `v`; a short nonzero vector is scaled by 1/eps rather
// than zeroed.
template <typename T>
C10_HOST_DEVICE inline void normalize_or_eps(T* v, T length, T eps) {
    const T divisor = length < eps ? eps : length;
    for (int i = 0; i < 3; ++i) v[i] = v[i] / divisor;
}

// Removes the component of `v` along the unit vector `unit` (Gram-Schmidt).
template <typename T>
C10_HOST_DEVICE inline void project_out(const T* unit, T* v) {
    const T projection = dot<3>(unit, v);
    for (int i = 0; i < 3; ++i) v[i] = v[i] - projection * unit[i];
}

// Right-handed triple produced by Gram-Schmidt and the cross product. The
// input/output packing decides whether the vectors are rows or columns.
template <typename T> struct Basis { T first[3], second[3], third[3]; };

// MatrixInput reads the first two columns of a row-major 3x3 matrix; otherwise
// the six values are the two packed 3-vectors. The ordinary 6D path treats
// them as rows, the repair path as columns; the arithmetic is identical.
template <bool MatrixInput, typename T>
C10_HOST_DEVICE inline void read_basis(const T* input, Basis<T>& basis) {
    for (int i = 0; i < 3; ++i) {
        basis.first[i] = input[MatrixInput ? 3*i : i];
        basis.second[i] = input[MatrixInput ? 3*i+1 : 3+i];
    }
}

template <typename T>
C10_HOST_DEVICE inline void repair_nonfinite(Basis<T>& basis) {
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(Math<T>(basis.first[i]))) basis.first[i] = T(0);
        if (!std::isfinite(Math<T>(basis.second[i]))) basis.second[i] = T(0);
    }
}

template <typename T>
C10_HOST_DEVICE inline void set_axis(T* v, int axis) {
    for (int i = 0; i < 3; ++i) v[i] = T(i == axis);
}

// Returns the canonical axis whose absolute dot product with `unit` is
// smallest, so projecting it out leaves the largest possible remainder.
template <typename T>
C10_HOST_DEVICE inline int least_aligned_axis(const T* unit) {
    int axis = 0;
    for (int i = 1; i < 3; ++i) {
        if (std::abs(Math<T>(unit[i])) < std::abs(Math<T>(unit[axis]))) axis = i;
    }
    return axis;
}

// Right-handed cross product, c = a x b.
template <typename T>
C10_HOST_DEVICE inline void cross3(const T* a, const T* b, T* c) {
    c[0] = a[1]*b[2] - a[2]*b[1];
    c[1] = a[2]*b[0] - a[0]*b[2];
    c[2] = a[0]*b[1] - a[1]*b[0];
}

template <typename T>
C10_HOST_DEVICE inline bool is_finite(const Basis<T>& basis) {
    bool finite = true;
    for (int i = 0; i < 3; ++i) {
        finite &= std::isfinite(Math<T>(basis.first[i]))
               && std::isfinite(Math<T>(basis.second[i]))
               && std::isfinite(Math<T>(basis.third[i]));
    }
    return finite;
}

template <typename T>
C10_HOST_DEVICE inline void set_identity(Basis<T>& basis) {
    set_axis(basis.first, 0);
    set_axis(basis.second, 1);
    set_axis(basis.third, 2);
}

// Matrix repair writes three columns; ordinary 6D writes three rows; 6D repair
// writes only the first two columns.
template <bool Repair, bool MatrixInput, typename T>
C10_HOST_DEVICE inline void write_basis(const Basis<T>& basis, T* output) {
    for (int i = 0; i < 3; ++i) {
        if constexpr (MatrixInput) {
            output[3*i] = basis.first[i];
            output[3*i+1] = basis.second[i];
            output[3*i+2] = basis.third[i];
        } else {
            output[i] = basis.first[i];
            output[3+i] = basis.second[i];
            if constexpr (!Repair) output[6+i] = basis.third[i];
        }
    }
}

// Gram-Schmidt basis construction shared by the 6D conversion and the explicit
// repair entry points. The repair path (Repair == true) zeroes non-finite
// inputs and adds canonical-axis and identity fallbacks; the ordinary 6D path
// (Repair == false) runs the same steps without them. Reads the two input
// vectors, normalizes the first, removes its component from the second, forms
// the right-handed third vector, then writes the requested layout.
template <bool Repair, bool MatrixInput, typename T>
C10_HOST_DEVICE inline void orthogonalize(const T* input, T* out, T eps) {
    Basis<T> basis;
    read_basis<MatrixInput>(input, basis);
    if constexpr (Repair) repair_nonfinite(basis);

    // First basis vector. MatrixInput reads a strided column, so the norm uses
    // the matching reduction order.
    const T first_norm = norm3<!MatrixInput>(basis.first);
    normalize_or_eps(basis.first, first_norm, eps);
    if constexpr (Repair) {
        if (first_norm < eps) set_axis(basis.first, 0);
        normalize_or_eps(basis.first, norm3(basis.first), eps);
    }

    // Second basis vector: Gram-Schmidt, then a canonical fallback when the
    // remainder is too short.
    project_out(basis.first, basis.second);
    if constexpr (Repair) {
        if (norm3(basis.second) < eps) {
            set_axis(basis.second, least_aligned_axis(basis.first));
            project_out(basis.first, basis.second);
            normalize_or_eps(basis.second, norm3(basis.second), eps);
        }
        project_out(basis.first, basis.second);
    }
    normalize_or_eps(basis.second, norm3(basis.second), eps);

    // Third basis vector: right-handed cross product.
    cross3(basis.first, basis.second, basis.third);
    if constexpr (Repair) {
        normalize_or_eps(basis.third, norm3(basis.third), eps);
        if (!is_finite(basis)) set_identity(basis);
    }

    write_basis<Repair, MatrixInput>(basis, out);
}

template <typename T>
C10_HOST_DEVICE inline void axis_angle_to_matrix(const T* axis_angle, T* m) {
    T q[4];
    axis_angle_to_quaternion(axis_angle, q);
    quaternion_to_matrix(q, m);
}

template <typename T>
C10_HOST_DEVICE inline void matrix_to_axis_angle(const T* m, T* axis_angle) {
    T q[4];
    matrix_to_quaternion(m, q);
    quaternion_to_axis_angle(q, axis_angle);
}

// R = R_first(angle0) @ R_middle(angle1) @ R_last(angle2), matching the Python
// matmul order.
template <typename T>
C10_HOST_DEVICE inline void euler_angles_to_matrix(const T* euler, T* m, Axes axes) {
    T first_rotation[9], middle_rotation[9], last_rotation[9], first_two[9];
    axis_rotation(axes.first, euler[0], first_rotation);
    axis_rotation(axes.middle, euler[1], middle_rotation);
    axis_rotation(axes.last, euler[2], last_rotation);
    matmul3(first_rotation, middle_rotation, first_two);
    matmul3(first_two, last_rotation, m);
}

// Mirrors rotation_conversions.py::matrix_to_euler_angles. The middle angle is
// asin for distinct outer axes and acos for a repeated outer axis; the outer
// angles come from _angle_from_tan (see outer_angle).
template <typename T>
C10_HOST_DEVICE inline void matrix_to_euler_angles(const T* m, T* euler, Axes axes) {
    const int first_axis = axes.first;
    const int last_axis = axes.last;
    const bool is_tait_bryan = first_axis != last_axis;
    // asin's argument is negated when the last axis follows the first in
    // cyclic order, keeping the middle angle in asin's principal range.
    const T middle_sign = last_axis == (first_axis+1)%3 ? T(-1) : T(1);
    euler[1] = is_tait_bryan
        ? T(std::asin(Math<T>(middle_sign * m[3*first_axis + last_axis])))
        : T(std::acos(Math<T>(m[3*first_axis + first_axis])));
    // The first angle reads a fixed column (last_axis); the third reads a fixed
    // row (first_axis).
    euler[0] = outer_angle(
        first_axis, axes.middle, m, last_axis, false, is_tait_bryan
    );
    euler[2] = outer_angle(
        last_axis, axes.middle, m, first_axis, true, is_tait_bryan
    );
}

// The ordinary 6D representation is the first two rows of the matrix.
template <typename T>
C10_HOST_DEVICE inline void matrix_to_rotation_6d(const T* m, T* d6) {
    for (int i = 0; i < 6; ++i) d6[i] = m[i];
}

// Ordinary 6D conversion: two rows, ordinary Gram-Schmidt with the reference's
// 1e-12 normalization floor and no repair.
template <typename T>
C10_HOST_DEVICE inline void rotation_6d_to_matrix(const T* d6, T* m) {
    orthogonalize<false, false>(d6, m, T(kOrdinary6dEps));
}

// Repair the two packed columns and return them in the same order.
template <typename T>
C10_HOST_DEVICE inline void orthogonalize_r6d_tensor(const T* input, T* output,
                                                     T eps) {
    orthogonalize<true, false>(input, output, eps);
}

// Read the first two columns and rebuild the third from their cross product.
template <typename T>
C10_HOST_DEVICE inline void orthogonalize_rotation_matrix(const T* input,
                                                          T* output, T eps) {
    orthogonalize<true, true>(input, output, eps);
}

template <Operation Op, typename T>
C10_HOST_DEVICE inline void convert(const T* input, T* output, Axes axes, T eps) {
    if constexpr (Op == Operation::quaternion_to_matrix) {
        quaternion_to_matrix(input, output);
    } else if constexpr (Op == Operation::matrix_to_quaternion) {
        matrix_to_quaternion(input, output);
    } else if constexpr (Op == Operation::axis_angle_to_quaternion) {
        axis_angle_to_quaternion(input, output);
    } else if constexpr (Op == Operation::quaternion_to_axis_angle) {
        quaternion_to_axis_angle(input, output);
    } else if constexpr (Op == Operation::axis_angle_to_matrix) {
        axis_angle_to_matrix(input, output);
    } else if constexpr (Op == Operation::matrix_to_axis_angle) {
        matrix_to_axis_angle(input, output);
    } else if constexpr (Op == Operation::euler_angles_to_matrix) {
        euler_angles_to_matrix(input, output, axes);
    } else if constexpr (Op == Operation::matrix_to_euler_angles) {
        matrix_to_euler_angles(input, output, axes);
    } else if constexpr (Op == Operation::rotation_6d_to_matrix) {
        rotation_6d_to_matrix(input, output);
    } else if constexpr (Op == Operation::matrix_to_rotation_6d) {
        matrix_to_rotation_6d(input, output);
    } else if constexpr (Op == Operation::orthogonalize_r6d_tensor) {
        orthogonalize_r6d_tensor(input, output, eps);
    } else if constexpr (Op == Operation::orthogonalize_rotation_matrix) {
        orthogonalize_rotation_matrix(input, output, eps);
    }
}

}  // namespace rotation_native
