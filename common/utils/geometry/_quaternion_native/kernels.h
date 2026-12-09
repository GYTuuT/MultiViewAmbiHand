#pragma once

#include <c10/macros/Macros.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace quaternion_native {

// Native quaternion and SO(3) operators shared by the CPU and CUDA backends.
//
// The kernels follow common/utils/geometry/quaternion_ops.py. The forward
// SO(3) left Jacobian uses a wider Taylor region to avoid FP32 cancellation.
// Quaternions are real-first (w, x, y, z). The log/exp maps use the
// half-angle convention of the reference: for a unit quaternion
// (cos(theta/2), sin(theta/2) * axis) the logarithm is
// (0, theta/2 * axis). Rotation-matrix output is row-major and follows the
// repository convention p_out = R @ p for column vectors.
//
// Rows hold float32 or float64 values. Epsilon is the dtype-aware tolerance
// from effective_epsilon() below. Non-finite or zero-norm quaternions
// normalize to the identity (1, 0, 0, 0).
//
// The operation names in QUATERNION_OPERATIONS are the native ABI used by
// common/utils/geometry/quaternion_ops_native.py; renaming one requires
// updating that wrapper.

// Operation name, first input width, optional second input width, output
// width. A zero second width marks a single-input operation; output width 9
// is a row-major 3x3 matrix and output width 1 is a scalar per row.
#define QUATERNION_OPERATIONS(X)        \
    X(standardize, 4, 0, 4)             \
    X(conjugate, 4, 0, 4)               \
    X(raw_multiply, 4, 4, 4)            \
    X(multiply, 4, 4, 4)                \
    X(apply, 4, 3, 3)                   \
    X(normalize, 4, 0, 4)               \
    X(align, 4, 4, 4)                   \
    X(pure, 4, 0, 4)                    \
    X(log, 4, 0, 4)                     \
    X(log_pi, 4, 0, 4)                  \
    X(exp, 4, 0, 4)                     \
    X(log_vector, 4, 0, 3)              \
    X(exp_vector, 3, 0, 4)              \
    X(add, 4, 4, 4)                     \
    X(subtract, 4, 4, 4)                \
    X(matrix, 4, 0, 9)                  \
    X(distance_log, 4, 4, 1)            \
    X(distance_arithmetic, 4, 4, 1)     \
    X(jacobian, 3, 0, 9)                \
    X(jacobian_inverse, 3, 0, 9)

enum class Operation {
#define QUAT_ENUM(name, left, right, output) name,
    QUATERNION_OPERATIONS(QUAT_ENUM)
#undef QUAT_ENUM
};

// Compile-time row widths of each operation.
template <Operation> struct Width;
#define QUAT_WIDTH(name, a, b, out)                  \
    template <> struct Width<Operation::name> {      \
        static constexpr int left = a;               \
        static constexpr int right = b;              \
        static constexpr int output = out;           \
    };
QUATERNION_OPERATIONS(QUAT_WIDTH)
#undef QUAT_WIDTH

// Raise a requested tolerance to the dtype epsilon, mirroring
// QuaternionOperations._eps so FP32 safeguards keep rejecting near-zero
// denominators.
template <typename T> inline T effective_epsilon(double requested) {
    const auto dtype_epsilon =
        static_cast<double>(std::numeric_limits<T>::epsilon());
    return static_cast<T>(std::max(requested, dtype_epsilon));
}

// One quaternion row in real-first (w, x, y, z) order.
template <typename T> struct Quaternion {
    T w, x, y, z;

    C10_HOST_DEVICE inline void write(T* out) const {
        out[0] = w;
        out[1] = x;
        out[2] = y;
        out[3] = z;
    }

    C10_HOST_DEVICE inline Quaternion operator-() const { return {-w, -x, -y, -z}; }
    C10_HOST_DEVICE inline Quaternion conjugate() const { return {w, -x, -y, -z}; }
};

template <typename T> C10_HOST_DEVICE inline Quaternion<T> read(const T* data) {
    return {data[0], data[1], data[2], data[3]};
}

template <typename T>
C10_HOST_DEVICE inline T dot(Quaternion<T> a, Quaternion<T> b) {
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

// Hamilton product q1 * q2:
//     (w1 w2 - v1.v2, w1 v2 + w2 v1 + v1 x v2).
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> hamilton_product(Quaternion<T> a, Quaternion<T> b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    };
}

// q and -q encode the same rotation; keep the representative with w >= 0.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> standardize_quaternion(Quaternion<T> q) {
    return q.w < 0 ? -q : q;
}

// Unit-length form. Non-finite or near-zero-norm input becomes the identity
// quaternion, matching QuaternionOperations.normalize.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> normalize(Quaternion<T> q, T epsilon) {
    const T norm = std::sqrt(dot(q, q));
    if (norm > epsilon && std::isfinite(q.w) && std::isfinite(q.x)
        && std::isfinite(q.y) && std::isfinite(q.z)) {
        return {q.w / norm, q.x / norm, q.y / norm, q.z / norm};
    }
    return {1, 0, 0, 0};
}

// Flip q when it lies in the hemisphere opposite to reference.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> align_with_reference(
    Quaternion<T> q, Quaternion<T> reference) {
    return dot(q, reference) < 0 ? -q : q;
}

// Drop the scalar part: (0, x, y, z).
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> to_pure_quaternion(Quaternion<T> q) {
    return {0, q.x, q.y, q.z};
}

// Sign-canonicalized Hamilton product, matching quaternion_multiply in the
// Python reference.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> quaternion_multiply(Quaternion<T> a, Quaternion<T> b) {
    return standardize_quaternion(hamilton_product(a, b));
}

// Apply rotation a, then rotation b: q_b * q_a, renormalized. Note the
// operand order, which matches QuaternionOperations.rotation_add.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> rotation_add(
    Quaternion<T> a, Quaternion<T> b, T epsilon) {
    return normalize(hamilton_product(b, a), epsilon);
}

// Apply rotation b's inverse, then rotation a: q_a * conjugate(q_b),
// renormalized.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> rotation_subtract(
    Quaternion<T> a, Quaternion<T> b, T epsilon) {
    return normalize(hamilton_product(a, b.conjugate()), epsilon);
}

// Rotate point (px, py, pz) by unit quaternion q: q * (0, p) * conjugate(q).
// The result is a pure quaternion; only its vector part is meaningful.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> rotate_point(Quaternion<T> q, T px, T py, T pz) {
    const auto rotated =
        hamilton_product(hamilton_product(q, {0, px, py, pz}), q.conjugate());
    return {0, rotated.x, rotated.y, rotated.z};
}

// Quaternion logarithm: for unit q = (cos(theta/2), sin(theta/2) * axis)
// the result is (0, theta/2 * axis), matching
// QuaternionOperations.quaternion_logarithm.
//
// A near-zero vector part is returned unchanged instead of being divided by
// its norm. HandlePi additionally stabilizes 180-degree rotations by
// flipping the axis so that its dominant component is nonnegative.
template <bool HandlePi, typename T>
C10_HOST_DEVICE inline Quaternion<T> quaternion_logarithm(Quaternion<T> q, T epsilon) {
    q = normalize(q, epsilon);
    const T norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    const T w = std::fmax(T(-1), std::fmin(T(1), q.w));
    const T angle = std::atan2(norm, w);
    if constexpr (HandlePi) {
        if (std::abs(w) < epsilon && norm > T(1) - epsilon) {
            // theta ~= pi: take a stable axis sign from the largest component.
            T dominant = q.x;
            if (std::abs(q.y) > std::abs(dominant)) dominant = q.y;
            if (std::abs(q.z) > std::abs(dominant)) dominant = q.z;
            const T denominator = std::fmax(norm, epsilon);
            const T signed_angle = dominant < 0 ? -angle : angle;
            return {0, q.x / denominator * signed_angle,
                    q.y / denominator * signed_angle,
                    q.z / denominator * signed_angle};
        }
    }
    if (norm < epsilon) {
        return {0, q.x, q.y, q.z};
    }
    return {0, q.x / norm * angle, q.y / norm * angle, q.z / norm * angle};
}

// Exponential of the pure quaternion (0, x, y, z). With
// angle = sqrt(x^2 + y^2 + z^2) the result is
// (cos angle, sin(angle)/angle * (x, y, z)), normalized; the input scalar
// part is ignored, matching QuaternionOperations.quaternion_exponential.
template <typename T>
C10_HOST_DEVICE inline Quaternion<T> quaternion_exponential(T x, T y, T z, T epsilon) {
    const T angle = std::sqrt(x * x + y * y + z * z);
    const bool small = angle < epsilon;
    // Taylor terms avoid dividing by a near-zero angle.
    const T w = small ? T(1) - angle * angle / 2 : std::cos(angle);
    const T scale = small ? T(1) - angle * angle / 6 : std::sin(angle) / angle;
    return normalize(Quaternion<T>{w, x * scale, y * scale, z * scale}, epsilon);
}

// Unit quaternion to a row-major 3x3 rotation matrix. The input is
// normalized first; the layout satisfies p_out = R @ p for column vectors.
template <typename T>
C10_HOST_DEVICE inline void quaternion_to_rotation_matrix(
    T* out, Quaternion<T> q, T epsilon) {
    q = normalize(q, epsilon);
    const auto [w, x, y, z] = q;
    out[0] = 1 - 2 * (y * y + z * z);
    out[1] = 2 * (x * y - w * z);
    out[2] = 2 * (x * z + w * y);
    out[3] = 2 * (x * y + w * z);
    out[4] = 1 - 2 * (x * x + z * z);
    out[5] = 2 * (y * z - w * x);
    out[6] = 2 * (x * z - w * y);
    out[7] = 2 * (y * z + w * x);
    out[8] = 1 - 2 * (x * x + y * y);
}

// Left Jacobian of SO(3) and its inverse:
//     J_l(phi)    = I + A [phi]_x + B [phi]_x^2
//     J_l(phi)^-1 = I - 0.5 [phi]_x + C [phi]_x^2
// with A = (1 - cos theta) / theta^2, B = (theta - sin theta) / theta^3,
// C = (1 - 0.5 theta / tan(0.5 theta)) / theta^2.
//
// Both branches use Taylor series near zero to avoid cancellation. The
// inverse threshold is sqrt(machine epsilon), matching the Python reference.
// The forward threshold is 0.05 rad to preserve FP32 accuracy.
template <bool Inverse, typename T>
C10_HOST_DEVICE inline void left_jacobian(T* out, const T* phi, T epsilon) {
    const T x = phi[0], y = phi[1], z = phi[2];
    const T theta2 = x * x + y * y + z * z;
    T linear, quadratic;
    if constexpr (Inverse) {
        linear = T(-0.5);
        const T threshold = std::sqrt(std::numeric_limits<T>::epsilon());
        if (theta2 < threshold * threshold) {
            quadratic = T(1.0 / 12) + theta2 / 720 + theta2 * theta2 / 30240;
        } else {
            const T theta = std::sqrt(theta2);
            const T tangent = std::tan(T(0.5) * theta);
            const T safe_tangent = std::abs(tangent) > epsilon
                ? tangent : (tangent >= 0 ? epsilon : -epsilon);
            quadratic = (T(1) - T(0.5) * theta / safe_tangent) / (theta * theta);
        }
    } else {
        // The Taylor terms avoid cancellation in 1 - cos(theta) in FP32.
        if (theta2 < T(0.05) * T(0.05)) {
            linear = T(0.5) - theta2 / 24 + theta2 * theta2 / 720;
            quadratic = T(1.0 / 6) - theta2 / 120 + theta2 * theta2 / 5040;
        } else {
            const T theta = std::sqrt(theta2);
            linear = (T(1) - std::cos(theta)) / (theta * theta);
            quadratic = (theta - std::sin(theta)) / (theta * theta * theta);
        }
    }

    const T skew[3][3]{{0, -z, y}, {z, 0, -x}, {-y, x, 0}};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const T skew2 = skew[row][0] * skew[0][col] + skew[row][1] * skew[1][col]
                + skew[row][2] * skew[2][col];
            out[row * 3 + col] = T(row == col) + linear * skew[row][col] + quadratic * skew2;
        }
    }
}

// Geodesic distance in radians. Both methods normalize the inputs and align
// q_a to the same hemisphere as q_b before evaluating these formulas.
// The log-space formula is 2 ||log(conjugate(q_b) * q_a)||.
// The arithmetic formula is 4 atan2(||q_a - q_b||, max(||q_a + q_b||, epsilon)).
template <bool LogSpace, typename T>
C10_HOST_DEVICE inline T geodesic_distance(Quaternion<T> a, Quaternion<T> b, T epsilon) {
    b = normalize(b, epsilon);
    a = align_with_reference(normalize(a, epsilon), b);
    if constexpr (LogSpace) {
        const auto relative_log =
            quaternion_logarithm<true>(hamilton_product(b.conjugate(), a), epsilon);
        return 2 * std::sqrt(dot(relative_log, relative_log));
    } else {
        const Quaternion<T> delta{a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z};
        const Quaternion<T> sum{a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
        return 4 * std::atan2(std::sqrt(dot(delta, delta)),
                              std::fmax(std::sqrt(dot(sum, sum)), epsilon));
    }
}

// Applies one operation to one row of contiguous storage. The wire names
// come from QUATERNION_OPERATIONS; the calls below use the reference names.
template <Operation Op, typename T>
C10_HOST_DEVICE inline void evaluate_row(const T* a, const T* b, T* out, int64_t row, T epsilon) {
    using Shape = Width<Op>;
    a += row * Shape::left;
    out += row * Shape::output;
    if constexpr (Shape::right != 0) b += row * Shape::right;

    if constexpr (Op == Operation::jacobian || Op == Operation::jacobian_inverse) {
        left_jacobian<Op == Operation::jacobian_inverse>(out, a, epsilon);
    } else if constexpr (Op == Operation::exp_vector) {
        quaternion_exponential(a[0], a[1], a[2], epsilon).write(out);
    } else {
        const auto q = read(a);
        if constexpr (Op == Operation::standardize) {
            standardize_quaternion(q).write(out);
        } else if constexpr (Op == Operation::conjugate) {
            q.conjugate().write(out);
        } else if constexpr (Op == Operation::raw_multiply) {
            hamilton_product(q, read(b)).write(out);
        } else if constexpr (Op == Operation::multiply) {
            quaternion_multiply(q, read(b)).write(out);
        } else if constexpr (Op == Operation::apply) {
            const auto rotated = rotate_point(q, b[0], b[1], b[2]);
            out[0] = rotated.x;
            out[1] = rotated.y;
            out[2] = rotated.z;
        } else if constexpr (Op == Operation::normalize) {
            normalize(q, epsilon).write(out);
        } else if constexpr (Op == Operation::align) {
            align_with_reference(q, read(b)).write(out);
        } else if constexpr (Op == Operation::pure) {
            to_pure_quaternion(q).write(out);
        } else if constexpr (Op == Operation::log || Op == Operation::log_pi) {
            quaternion_logarithm<Op == Operation::log_pi>(q, epsilon).write(out);
        } else if constexpr (Op == Operation::log_vector) {
            const auto log_value = quaternion_logarithm<true>(q, epsilon);
            out[0] = log_value.x;
            out[1] = log_value.y;
            out[2] = log_value.z;
        } else if constexpr (Op == Operation::exp) {
            quaternion_exponential(q.x, q.y, q.z, epsilon).write(out);
        } else if constexpr (Op == Operation::add) {
            // Wire name "add": apply rotation a, then rotation b.
            rotation_add(q, read(b), epsilon).write(out);
        } else if constexpr (Op == Operation::subtract) {
            // Wire name "subtract": apply b's inverse, then a.
            rotation_subtract(q, read(b), epsilon).write(out);
        } else if constexpr (Op == Operation::matrix) {
            quaternion_to_rotation_matrix(out, q, epsilon);
        } else if constexpr (Op == Operation::distance_log
                             || Op == Operation::distance_arithmetic) {
            *out = geodesic_distance<Op == Operation::distance_log>(q, read(b), epsilon);
        }
    }
}
}  // namespace quaternion_native
