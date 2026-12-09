#pragma once

#include <cmath>
#include <limits>

#include "fixed/matrix.h"

// Error-state SO(3) Kalman primitives. The state is [wxyz, omega, alpha] and the
// 9-vector error uses the left tangent convention R_true = Exp(delta) @ R_est,
// with full-angle radians. Covariances are expressed in that left chart.
// The ATen counterpart is tensor/rotation.cpp; keep both formulations aligned.
namespace filtering::fixed {

template <typename S> using Quaternion = Matrix<S, 4>;
template <typename S> using Angle = Matrix<S, 3>;
template <typename S> using RotationCovariance = Matrix<S, 9, 9>;
template <typename S> using RotationError = Matrix<S, 9>;

// Per-track status exchanged with the fused kernels as an int tensor. Keep the
// numeric values: the CUDA binding and the host error check share them.
enum class Status : int {
    Ok = 0,
    FactorizationFailed = 1,
    MeanDiverged = 2,
};

template <typename S, int Size>
FILTER_MATH S length(const Matrix<S, Size>& value) {
    S squared = 0;
    for (int axis = 0; axis < Size; ++axis) {
        squared += value[axis][0] * value[axis][0];
    }
    return std::sqrt(squared);
}

template <typename S>
FILTER_MATH Quaternion<S> normalize(Quaternion<S> value) {
    auto norm = length(value);
    for (int axis = 0; axis < 4; ++axis) {
        value[axis][0] /= norm;
    }
    return value;
}

// Hamilton product in wxyz order: result = left * right.
template <typename S>
FILTER_MATH Quaternion<S> quaternion_product(const Quaternion<S>& left, const Quaternion<S>& right) {
    return {{{
        left[0][0]*right[0][0] - left[1][0]*right[1][0] - left[2][0]*right[2][0] - left[3][0]*right[3][0]
    }, {
        left[0][0]*right[1][0] + left[1][0]*right[0][0] + left[2][0]*right[3][0] - left[3][0]*right[2][0]
    }, {
        left[0][0]*right[2][0] - left[1][0]*right[3][0] + left[2][0]*right[0][0] + left[3][0]*right[1][0]
    }, {
        left[0][0]*right[3][0] + left[1][0]*right[2][0] - left[2][0]*right[1][0] + left[3][0]*right[0][0]
    }}};
}

// Exponential map for a full-angle rotation vector (radians).
template <typename S>
FILTER_MATH Quaternion<S> rotation_exp(const Angle<S>& angle) {
    auto half = length(angle) / 2;
    auto scale = half == 0 ? S(0.5) : std::sin(half) / (2 * half);
    return {{{std::cos(half)}, {scale * angle[0][0]}, {scale * angle[1][0]}, {scale * angle[2][0]}}};
}

// Log(target * reference^{-1}) as a full-angle left increment. Its components
// are expressed in the common output frame of both rotations. The dominant
// vector component selects a deterministic branch at pi.
template <typename S>
FILTER_MATH Angle<S> rotation_difference(const Quaternion<S>& target, const Quaternion<S>& reference) {
    auto relative = quaternion_product(target, Quaternion<S>{{
        {reference[0][0]}, {-reference[1][0]}, {-reference[2][0]}, {-reference[3][0]}
    }});
    int dominant = 1;
    for (int axis = 2; axis < 4; ++axis) {
        if (std::abs(relative[axis][0]) > std::abs(relative[dominant][0])) {
            dominant = axis;
        }
    }
    auto sign = relative[0][0] < 0 || (relative[0][0] == 0 && relative[dominant][0] < 0) ? S(-1) : S(1);
    Angle<S> vector{{{relative[1][0]}, {relative[2][0]}, {relative[3][0]}}};
    auto half = std::atan2(length(vector), std::abs(relative[0][0]));
    auto scale = half == 0 ? 2 * sign : 2 * sign * half / std::sin(half);
    for (int axis = 0; axis < 3; ++axis) {
        vector[axis][0] *= scale;
    }
    return vector;
}

template <typename S>
FILTER_MATH Matrix<S, 3, 3> skew(const Angle<S>& vector) {
    auto x = vector[0][0], y = vector[1][0], z = vector[2][0];
    return {{{0, -z, y}, {z, 0, -x}, {-y, x, 0}}};
}

// Left Jacobian J_l(phi) of SO(3), or its inverse. The small-angle branches use
// Taylor series so the coefficients stay finite as theta approaches zero.
template <typename S>
FILTER_MATH auto left_jacobian(const Angle<S>& angle, bool inverse = false) {
    auto theta = length(angle);
    auto squared = theta * theta;
    auto fourth = squared * squared;
    auto epsilon = std::numeric_limits<S>::epsilon();
    S linear, quadratic;
    if (inverse) {
        linear = -S(0.5);
        if (squared < epsilon) {
            quadratic = S(1.0 / 12) + squared / 720 + fourth / 30240;
        } else {
            auto tangent = std::tan(theta / 2);
            auto floor = epsilon > S(1e-8) ? epsilon : S(1e-8);
            auto safe = std::abs(tangent) <= floor ? std::copysign(floor, tangent) : tangent;
            quadratic = (1 - theta / (2 * safe)) / squared;
        }
    } else if (squared < epsilon) {
        linear = S(0.5) - squared / 24 + fourth / 720;
        quadratic = S(1.0 / 6) - squared / 120 + fourth / 5040;
    } else {
        linear = (1 - std::cos(theta)) / squared;
        quadratic = (theta - std::sin(theta)) / (squared * theta);
    }
    auto cross = skew(angle);
    auto result = identity<S, 3>();
    accumulate(result, cross, linear);
    accumulate(result, cross * cross, quadratic);
    return result;
}

template <typename S>
struct RotationState {
    Quaternion<S> quaternion;
    Angle<S> velocity;
    Angle<S> acceleration;
};

// Forward filter record. `state`/`covariance` are the posterior at this row;
// `predicted`/`prior` are the prediction; `cross` is the forward link consumed
// by the RTS smoother (sigma-point cross-covariance, 9x9).
template <typename S>
struct RotationFrame {
    RotationState<S> state;
    RotationCovariance<S> covariance;
    RotationState<S> predicted;
    RotationCovariance<S> prior;
    RotationCovariance<S> cross;
};

// Retract a left-chart error into a state.
template <typename S>
FILTER_MATH RotationState<S> compose(RotationState<S> state, const RotationError<S>& error) {
    Angle<S> orientation{{{error[0][0]}, {error[1][0]}, {error[2][0]}}};
    state.quaternion = normalize(quaternion_product(rotation_exp(orientation), state.quaternion));
    for (int axis = 0; axis < 3; ++axis) {
        state.velocity[axis][0] += error[axis + 3][0];
        state.acceleration[axis][0] += error[axis + 6][0];
    }
    return state;
}

// Error-state difference: rotation Log plus velocity/acceleration differences.
template <typename S>
FILTER_MATH RotationError<S> state_difference(const RotationState<S>& target, const RotationState<S>& reference) {
    RotationError<S> result;
    auto angle = rotation_difference(target.quaternion, reference.quaternion);
    for (int axis = 0; axis < 3; ++axis) {
        result[axis][0] = angle[axis][0];
        result[axis + 3][0] = target.velocity[axis][0] - reference.velocity[axis][0];
        result[axis + 6][0] = target.acceleration[axis][0] - reference.acceleration[axis][0];
    }
    return result;
}

// Conjugate a covariance by the left-Jacobian chart map. `inverse` applies the
// inverse Jacobian when a future covariance is moved into the current chart.
template <typename S>
FILTER_MATH RotationCovariance<S> transport_covariance(const RotationCovariance<S>& covariance,
                                                       const RotationError<S>& delta, bool inverse = false) {
    auto chart = identity<S, 9>();
    Angle<S> angle{{{delta[0][0]}, {delta[1][0]}, {delta[2][0]}}};
    auto orientation = left_jacobian(angle, inverse);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            chart[row][column] = orientation[row][column];
        }
    }
    return chart * covariance * transpose(chart);
}

// Fourth-order Magnus increment over dt.
template <typename S>
FILTER_MATH Angle<S> magnus(const Angle<S>& velocity, const Angle<S>& acceleration, S dt) {
    Angle<S> angle;
    accumulate(angle, velocity, dt);
    accumulate(angle, acceleration, dt * dt / 2);
    accumulate(angle, skew(velocity) * acceleration, -dt * dt * dt / 12);
    return angle;
}

// Integrate the process-noise model over [0, dt] with three-point
// Gauss-Legendre quadrature. Nodes and weights are exact for degree 5.
template <typename S>
FILTER_MATH RotationCovariance<S> process_covariance(const RotationState<S>& state, S dt, S velocity_noise,
                                                     S acceleration_noise) {
    constexpr S nodes[]{S(0.1127016653792583), S(0.5), S(0.8872983346207417)};
    constexpr S weights[]{S(5.0 / 18), S(4.0 / 9), S(5.0 / 18)};
    RotationCovariance<S> result;
    for (int node = 0; node < 3; ++node) {
        auto time = dt * nodes[node];
        auto suffix = dt - time;
        auto velocity = state.velocity;
        accumulate(velocity, state.acceleration, time);
        auto orientation = left_jacobian(magnus(velocity, state.acceleration, suffix));
        auto velocity_chart = identity<S, 3>();
        auto acceleration_chart = identity<S, 3>();
        for (int axis = 0; axis < 3; ++axis) {
            velocity_chart[axis][axis] = suffix;
            acceleration_chart[axis][axis] = suffix * suffix / 2;
        }
        auto cube = suffix * suffix * suffix;
        accumulate(velocity_chart, skew(state.acceleration), cube / 12);
        accumulate(acceleration_chart, skew(velocity), -cube / 12);
        velocity_chart = orientation * velocity_chart;
        acceleration_chart = orientation * acceleration_chart;
        Matrix<S, 9, 3> velocity_map, acceleration_map;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                velocity_map[row][column] = velocity_chart[row][column];
                acceleration_map[row][column] = acceleration_chart[row][column];
            }
            velocity_map[row + 3][row] = 1;
            acceleration_map[row + 3][row] = suffix;
            acceleration_map[row + 6][row] = 1;
        }
        accumulate(result, velocity_map * transpose(velocity_map), dt * weights[node] * velocity_noise);
        accumulate(result, acceleration_map * transpose(acceleration_map), dt * weights[node] * acceleration_noise);
    }
    return result;
}

constexpr int sigma_count = 19;

// 19 sigma points (2 * 9 + 1) from the lower Cholesky factor. Mean weights are
// W0 = 0 and Wi = 1/18; covariance weights are W0 = 2 and Wi = 1/18
// (alpha = 1, beta = 2, kappa = 0, n = 9).
template <typename S>
FILTER_MATH bool sigma_points(const RotationState<S>& state, const RotationCovariance<S>& covariance,
                              RotationState<S>* points, RotationError<S>* errors) {
    RotationCovariance<S> lower;
    if (!cholesky(covariance, lower)) {
        return false;
    }
    points[0] = compose(state, errors[0]);
    for (int col = 0; col < 9; ++col) {
        for (int row = 0; row < 9; ++row) {
            errors[col + 1][row][0] = 3 * lower[row][col];
            errors[col + 10][row][0] = -errors[col + 1][row][0];
        }
        points[col + 1] = compose(state, errors[col + 1]);
        points[col + 10] = compose(state, errors[col + 10]);
    }
    return true;
}

// Iterative mean on SO(3) using the same 1/18 weights for samples 1..18. The
// center sample has mean weight zero and only seeds the iteration.
template <typename S>
FILTER_MATH bool mean_orientation(const RotationState<S>* points, Quaternion<S>& mean) {
    mean = points[0].quaternion;
    constexpr auto tolerance = sizeof(S) == sizeof(double) ? S(1e-10) : S(2e-6);
    for (int iteration = 0; iteration < 50; ++iteration) {
        Angle<S> correction;
        for (int sample = 1; sample < sigma_count; ++sample) {
            accumulate(correction, rotation_difference(points[sample].quaternion, mean), S(1.0 / 18));
        }
        mean = normalize(quaternion_product(rotation_exp(correction), mean));
        if (length(correction) < tolerance) {
            return true;
        }
    }
    return false;
}

// UKF prediction: propagate sigma points through the Magnus model, then rebuild
// the prior and the forward link used by the RTS smoother.
template <typename S>
FILTER_MATH Status predict(const RotationState<S>& state, const RotationCovariance<S>& covariance, S dt,
                           S velocity_noise, S acceleration_noise, RotationFrame<S>& frame) {
    RotationState<S> points[sigma_count];
    RotationError<S> errors[sigma_count];
    if (!sigma_points(state, covariance, points, errors)) {
        return Status::FactorizationFailed;
    }
    auto& mean = frame.predicted;
    for (int sample = 0; sample < sigma_count; ++sample) {
        auto& point = points[sample];
        point.quaternion = normalize(quaternion_product(
            rotation_exp(magnus(point.velocity, point.acceleration, dt)), point.quaternion));
        accumulate(point.velocity, point.acceleration, dt);
        if (sample > 0) {
            accumulate(mean.velocity, point.velocity, S(1.0 / 18));
            accumulate(mean.acceleration, point.acceleration, S(1.0 / 18));
        }
    }
    if (!mean_orientation(points, mean.quaternion)) {
        return Status::MeanDiverged;
    }
    for (int sample = 0; sample < sigma_count; ++sample) {
        auto weight = sample == 0 ? S(2) : S(1.0 / 18);
        auto error = state_difference(points[sample], mean);
        accumulate_outer(frame.prior, error, error, weight);
        accumulate_outer(frame.cross, errors[sample], error, weight);
    }
    frame.prior = symmetric(frame.prior + process_covariance(state, dt, velocity_noise, acceleration_noise));
    return Status::Ok;
}

// UKF measurement update. The posterior is transported into the chart centered
// at the applied correction.
template <typename S>
FILTER_MATH Status update(const Quaternion<S>& measured, S noise, RotationFrame<S>& frame) {
    RotationState<S> points[sigma_count];
    RotationError<S> errors[sigma_count];
    if (!sigma_points(frame.predicted, frame.prior, points, errors)) {
        return Status::FactorizationFailed;
    }
    Quaternion<S> center;
    if (!mean_orientation(points, center)) {
        return Status::MeanDiverged;
    }
    Angle<S> residuals[sigma_count];
    Matrix<S, 3, 3> innovation;
    Matrix<S, 9, 3> cross, gain;
    for (int sample = 0; sample < sigma_count; ++sample) {
        auto weight = sample == 0 ? S(2) : S(1.0 / 18);
        residuals[sample] = rotation_difference(points[sample].quaternion, center);
        accumulate_outer(innovation, residuals[sample], residuals[sample], weight);
        accumulate_outer(cross, errors[sample], residuals[sample], weight);
    }
    for (int axis = 0; axis < 3; ++axis) {
        innovation[axis][axis] += noise;
    }
    if (!solve_gain(innovation, cross, gain)) {
        return Status::FactorizationFailed;
    }
    auto correction = gain * rotation_difference(measured, center);
    RotationCovariance<S> posterior;
    for (int sample = 0; sample < sigma_count; ++sample) {
        auto weight = sample == 0 ? S(2) : S(1.0 / 18);
        auto conditional = errors[sample] - gain * residuals[sample];
        accumulate_outer(posterior, conditional, conditional, weight);
    }
    accumulate(posterior, gain * transpose(gain), noise);
    frame.state = compose(frame.predicted, correction);
    frame.covariance = symmetric(transport_covariance(posterior, correction));
    return Status::Ok;
}

// RTS smoothing step. The gain comes from the forward cross-covariance link;
// the future covariance is first moved into the current chart.
template <typename S>
FILTER_MATH bool smooth(const RotationFrame<S>& current, const RotationFrame<S>& next,
                        RotationState<S>& state, RotationCovariance<S>& covariance) {
    RotationCovariance<S> gain;
    if (!solve_gain(next.prior, next.cross, gain)) {
        return false;
    }
    auto delta = state_difference(state, next.predicted);
    auto correction = gain * delta;
    auto posterior = current.covariance
                   + gain * (transport_covariance(covariance, delta, true) - next.prior) * transpose(gain);
    covariance = symmetric(transport_covariance(posterior, correction));
    state = compose(current.state, correction);
    return true;
}

}  // namespace filtering::fixed
