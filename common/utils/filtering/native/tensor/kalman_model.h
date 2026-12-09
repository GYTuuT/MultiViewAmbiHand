#pragma once

#include <cstdint>
#include <tuple>

#include "tensor/tensor_math.h"

namespace filtering {

// Model kind passed through the `kalman_step` schema. The values match
// POSITION, EKF, UKF in native/kalman_ops.py.
enum class Model : int64_t {
    Position = 0,
    Ekf = 1,
    Ukf = 2,
};

// Posterior or prior pair: (state, covariance).
using Estimate = std::tuple<Tensor, Tensor>;

// Prediction: (state, covariance, smoothing link). The link is the CA transition
// matrix for the position model and the sigma-point cross-covariance for the
// rotation models.
using Prediction = std::tuple<Tensor, Tensor, Tensor>;

// Slice rows of the last two dimensions: value[..., start:end, :].
inline Tensor rows(const Tensor& value, int64_t start, int64_t end = INT64_MAX) {
    return value.slice(-2, start, end);
}

// Covariance of the three-observation fit. `jacobian` maps the observed samples
// (3 * observed dims) to the state, `variances` are the per-sample measurement
// variances, and the two process terms cover the first and second intervals.
inline Tensor bootstrap_covariance(const Tensor& jacobian, const Tensor& variances,
                                   const Tensor& transition, const Tensor& first_process,
                                   const Tensor& second_process) {
    auto dimension = jacobian.size(-1);
    auto observed = dimension / 3;
    auto zero = at::zeros_like(rest(jacobian, observed));
    auto middle = cat({jacobian.slice(-1, observed, 2 * observed), zero}, -1);
    auto last = cat({rest(jacobian, 2 * observed), zero}, -1);
    auto identity = at::eye(dimension, jacobian.options());
    auto first_error = middle + matmul(last - identity, transition);
    auto second_error = last - identity;
    return symmetrize(
        matmul(jacobian * variances.unsqueeze(-2), transpose(jacobian)) +
        matmul(matmul(first_error, first_process), transpose(first_error)) +
        matmul(matmul(second_error, second_process), transpose(second_error))
    );
}

// Constant-acceleration model for the [p, v, a] state: the transition matrix and
// the velocity/acceleration process bases for the given dt.
inline std::tuple<Tensor, Tensor, Tensor> ca_model(const Tensor& reference, double dt) {
    auto square = dt * dt;
    auto cube = square * dt;
    auto fourth = cube * dt;
    auto fifth = fourth * dt;
    return {
        tensor(reference, {1, dt, square / 2, 0, 1, dt, 0, 0, 1}).reshape({3, 3}),
        tensor(reference, {cube / 3, square / 2, 0, square / 2, dt, 0, 0, 0, 0}).reshape({3, 3}),
        tensor(reference, {fifth / 20, fourth / 8, cube / 6, fourth / 8, cube / 3,
                           square / 2, cube / 6, square / 2, dt}).reshape({3, 3})
    };
}

// Per-track process covariance from the two continuous noise densities.
inline Tensor ca_process(const Tensor& velocity, const Tensor& acceleration,
                          const Tensor& velocity_basis, const Tensor& acceleration_basis) {
    return velocity.unsqueeze(-1).unsqueeze(-1) * velocity_basis +
           acceleration.unsqueeze(-1).unsqueeze(-1) * acceleration_basis;
}

// ATen counterparts of fixed/rotation.h. State is [wxyz, omega, alpha]; the
// 9-vector error uses the left full-angle chart.
Estimate rotation_bootstrap(const Tensor& measured, const Tensor& variances,
                            const Tensor& velocity_noise, const Tensor& acceleration_noise,
                            double first_dt, double last_dt);
Prediction rotation_predict(const Tensor& state, const Tensor& covariance, double dt,
                            const Tensor& velocity_noise, const Tensor& acceleration_noise,
                            bool unscented);
Estimate rotation_update(const Tensor& measurement, const Tensor& predicted,
                         const Tensor& covariance, const Tensor& noise, bool unscented);
Estimate rotation_smooth(const Tensor& filtered, const Tensor& covariance,
                         const Tensor& predicted, const Tensor& prior, const Tensor& link,
                         const Tensor& next_state, const Tensor& next_covariance, bool unscented);

}  // namespace filtering
