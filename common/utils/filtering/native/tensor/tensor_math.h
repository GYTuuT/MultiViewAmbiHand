#pragma once

#include <ATen/ATen.h>
#include <ATen/TensorOperators.h>
#include <cmath>
#include <limits>

#include "types.h"

// ATen counterparts of the scalar SO(3) primitives in fixed/rotation.h. The
// quaternion convention is wxyz, transforms use column vectors, and
// rotation_difference returns a full-angle left increment in the common output
// frame of both rotations. Keep the two implementations aligned when changing
// either formulation.
namespace filtering {

using at::matmul;
using at::stack;
using at::cat;

// Prefix/suffix helpers for the last dimension. Quaternion wxyz vectors use
// first(4)/rest(4); the 10-vector rotation state uses the same slices.
inline Tensor first(const Tensor& value, int64_t end) {
    return value.slice(-1, 0, end);
}

inline Tensor rest(const Tensor& value, int64_t start) {
    return value.slice(-1, start);
}

inline Tensor outer_product(const Tensor& left, const Tensor& right) {
    return left.unsqueeze(-1) * right.unsqueeze(-2);
}

inline Tensor transpose(const Tensor& value) {
    return value.transpose(-2, -1);
}

inline Tensor vector_norm(const Tensor& value) {
    return at::linalg_vector_norm(value, 2, {-1}, true);
}

inline Tensor normalize(const Tensor& quaternion) {
    return quaternion / vector_norm(quaternion);
}

// Hamilton product in wxyz order: result = left * right.
inline Tensor quaternion_product(const Tensor& left, const Tensor& right) {
    auto a = left.unbind(-1);
    auto b = right.unbind(-1);
    return stack({
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    }, -1);
}

// Exponential map for a full-angle rotation vector (radians).
inline Tensor rotation_exp(const Tensor& full_angle) {
    constexpr double pi = 3.14159265358979323846;
    auto half_angle = 0.5 * vector_norm(full_angle);
    return cat({half_angle.cos(), 0.5 * half_angle.div(pi).sinc() * full_angle}, -1);
}

// Log(target * reference^{-1}) as a full-angle left increment. Its components
// are expressed in the common output frame of both rotations. The dominant
// component selects a deterministic branch at pi.
inline Tensor rotation_difference(const Tensor& target, const Tensor& reference) {
    constexpr double pi = 3.14159265358979323846;
    auto relative = quaternion_product(target, cat({first(reference, 1), -rest(reference, 1)}, -1));
    auto real = first(relative, 1);
    auto vector = rest(relative, 1);
    auto dominant = vector.gather(-1, vector.abs().argmax(-1, true));
    relative = at::where((real < 0) | ((real == 0) & (dominant < 0)), -relative, relative);
    vector = rest(relative, 1);
    auto half_angle = at::atan2(vector_norm(vector), first(relative, 1));
    return vector * (2.0 / half_angle.div(pi).sinc());
}

// Apply a full-angle increment on the left of the reference rotation.
inline Tensor rotate_by(const Tensor& reference, const Tensor& full_angle) {
    return normalize(quaternion_product(rotation_exp(full_angle), reference));
}

inline Tensor skew(const Tensor& vector) {
    auto x = vector.select(-1, 0);
    auto y = vector.select(-1, 1);
    auto z = vector.select(-1, 2);
    auto zero = at::zeros_like(x);
    return stack({stack({zero, -z, y}, -1), stack({z, zero, -x}, -1),
                  stack({-y, x, zero}, -1)}, -2);
}

// Rotation matrix for column-vector transforms: p_out = R @ p.
inline Tensor rotation_matrix(const Tensor& quaternion) {
    auto scalar = first(quaternion, 1).unsqueeze(-1);
    auto cross = skew(rest(quaternion, 1));
    auto scale = (2 / quaternion.square().sum(-1, true)).unsqueeze(-1);
    return at::eye(3, quaternion.options()) + scale * (scalar * cross + matmul(cross, cross));
}

inline Tensor symmetrize(const Tensor& matrix) {
    return 0.5 * (matrix + transpose(matrix));
}

// Solve matrix * X = right for a symmetric positive-definite matrix. Diagonal
// equilibration reduces the condition number before the Cholesky solve.
inline Tensor solve_spd(const Tensor& matrix, const Tensor& right) {
    auto scale = matrix.diagonal(0, -2, -1).sqrt();
    auto normalized = matrix / outer_product(scale, scale);
    auto column = scale.unsqueeze(-1);
    return at::cholesky_solve(right / column, at::linalg_cholesky(normalized)) / column;
}

inline Tensor constant(const Tensor& reference, double value) {
    return at::scalar_tensor(value, reference.options());
}

inline Tensor tensor(const Tensor& reference, at::ArrayRef<double> values) {
    return at::tensor(values, at::kDouble).to(reference.options());
}

}  // namespace filtering
