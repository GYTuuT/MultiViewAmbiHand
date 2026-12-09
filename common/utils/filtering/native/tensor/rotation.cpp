#include "tensor/kalman_model.h"

// ATen SO(3) model used by the composite, EKF, and UKF paths. The state layout is
// [wxyz, omega, alpha] and the 9-vector error uses the left full-angle chart
// R_true = Exp(delta) @ R_est. This file is the tensor counterpart of
// fixed/rotation.h; keep the formulas aligned.
namespace filtering {

namespace {

// Left Jacobian J_l(phi) of SO(3), or its inverse. The small-angle branches use
// scalar Taylor series after selecting a dtype-specific threshold.
Tensor left_jacobian(const Tensor& phi, bool inverse = false) {
    auto cross = skew(phi);
    auto squared = phi.square().sum(-1, true);
    double epsilon;
    switch (phi.scalar_type()) {
        case at::kDouble: epsilon = std::numeric_limits<double>::epsilon(); break;
        case at::kHalf: epsilon = 0.0009765625; break;
        case at::kBFloat16: epsilon = 0.0078125; break;
        default: epsilon = std::numeric_limits<float>::epsilon(); break;
    }
    auto small = squared < epsilon;
    auto angle = at::where(small, 1, squared).sqrt();
    auto fourth = squared.square();
    auto identity = at::eye(3, phi.options());
    auto cross_squared = matmul(cross, cross);
    if (inverse) {
        auto tangent = (0.5 * angle).tan();
        auto limit = std::max(1e-8, epsilon);
        tangent = at::where(tangent.abs() > limit, tangent,
                            at::where(tangent >= 0, limit, constant(tangent, -limit)));
        auto quadratic = at::where(small, 1.0 / 12 + squared / 720 + fourth / 30240,
                                   (1 - 0.5 * angle / tangent) / angle.square());
        return identity - 0.5 * cross + quadratic.unsqueeze(-1) * cross_squared;
    }
    auto linear = at::where(small, 0.5 - squared / 24 + fourth / 720,
                            (1 - angle.cos()) / angle.square());
    auto quadratic = at::where(small, 1.0 / 6 - squared / 120 + fourth / 5040,
                               (angle - angle.sin()) / angle.pow(3));
    return identity + linear.unsqueeze(-1) * cross + quadratic.unsqueeze(-1) * cross_squared;
}

// Conjugate a 9x9 covariance by the left-Jacobian chart map. Only the rotation
// block is transformed; the velocity/acceleration block stays in its own chart.
Tensor transport_covariance(const Tensor& covariance, const Tensor& phi, bool inverse = false) {
    auto jacobian = left_jacobian(phi, inverse);
    auto rotated = cat({matmul(jacobian, rows(covariance, 0, 3)), rows(covariance, 3)}, -2);
    return cat({matmul(first(rotated, 3), transpose(jacobian)), rest(rotated, 3)}, -1);
}

// Retract a 9-vector left error into a state.
Tensor compose(const Tensor& state, const Tensor& error) {
    return cat({rotate_by(first(state, 4), first(error, 3)), rest(state, 4) + rest(error, 3)}, -1);
}

// Error-state difference: rotation Log plus linear derivative differences.
Tensor state_difference(const Tensor& target, const Tensor& reference) {
    return cat({rotation_difference(first(target, 4), first(reference, 4)),
                rest(target, 4) - rest(reference, 4)}, -1);
}

// Fourth-order Magnus increment. dt is a tensor so the same expression supports
// a batch of intervals in process_covariance.
Tensor magnus(const Tensor& velocity, const Tensor& acceleration, const Tensor& dt) {
    return velocity * dt + acceleration * (dt.square() / 2)
         - at::linalg_cross(velocity, acceleration, -1) * (dt.pow(3) / 12);
}

// Error-state transition for one interval. The returned matrix is the 9x9
// first-order propagation used by the EKF update and RTS smoother; the increment
// is the rotation part of the propagated mean.
std::tuple<Tensor, Tensor> transition(const Tensor& velocity, const Tensor& acceleration,
                                     const Tensor& dt) {
    auto phi = magnus(velocity, acceleration, dt);
    auto increment = rotation_exp(phi);
    auto jacobian = left_jacobian(phi);
    auto identity = at::eye(3, velocity.options()).expand_as(jacobian);
    auto zero = at::zeros_like(identity);
    auto interval = dt.unsqueeze(-1);
    auto velocity_derivative = interval * identity + interval.pow(3) / 12 * skew(acceleration);
    auto acceleration_derivative = interval.square() / 2 * identity
                                 - interval.pow(3) / 12 * skew(velocity);
    return {increment, cat({
        cat({rotation_matrix(increment), matmul(jacobian, velocity_derivative),
             matmul(jacobian, acceleration_derivative)}, -1),
        cat({zero, identity, interval * identity}, -1),
        cat({zero, zero, identity}, -1)
    }, -2)};
}

// Three-point Gauss-Legendre integration of the Magnus process model over
// [0, dt]. Each node maps the velocity/acceleration noise into the 9x9 chart.
Tensor process_covariance(const Tensor& velocity, const Tensor& acceleration, double dt,
                          const Tensor& velocity_noise, const Tensor& acceleration_noise) {
    auto spacing = std::sqrt(3.0 / 5);
    auto times = (dt * tensor(velocity, {(1 - spacing) / 2, 0.5, (1 + spacing) / 2})).unsqueeze(-1);
    auto weights = dt * tensor(velocity, {5.0 / 18, 4.0 / 9, 5.0 / 18});
    auto [increment, transfer] = transition(
        velocity.unsqueeze(-2) + acceleration.unsqueeze(-2) * times,
        acceleration.unsqueeze(-2), dt - times
    );
    auto velocity_map = transfer.slice(-1, 3, 6);
    auto acceleration_map = rest(transfer, 6);
    auto covariance = velocity_noise.reshape({-1, 1, 1, 1}) *
                      matmul(velocity_map, transpose(velocity_map))
                    + acceleration_noise.reshape({-1, 1, 1, 1}) *
                      matmul(acceleration_map, transpose(acceleration_map));
    return (weights.reshape({3, 1, 1}) * covariance).sum(-3);
}

struct SigmaPoints {
    Tensor states;
    Tensor errors;
    Tensor mean_weights;
    Tensor covariance_weights;
};

// 19 points (2 * 9 + 1): the center point has mean weight 0 and covariance
// weight 2; all others have weight 1/18 (alpha = 1, beta = 2, kappa = 0).
// Each of the nine columns of the 9x9 lower Cholesky factor is scaled by 3 and
// used with both signs.
SigmaPoints sigma_points(const Tensor& state, const Tensor& covariance) {
    auto offsets = 3 * transpose(at::linalg_cholesky(covariance));
    auto errors = cat({at::zeros_like(offsets.slice(1, 0, 1)), offsets, -offsets}, 1);
    auto weights = at::full({19}, 1.0 / 18, state.options());
    auto covariance_weights = weights.clone();
    weights[0].zero_();
    covariance_weights[0].fill_(2);
    return {compose(state.unsqueeze(1), errors), errors, weights, covariance_weights};
}

// Iterative chart mean of the quaternion block. The derivative blocks use the
// same weights and are summed directly; the tolerance is dtype-specific.
Tensor mean_state(const Tensor& points, const Tensor& weights) {
    auto rotations = first(points, 4);
    auto mean = rotations.select(1, 0);
    auto tolerance = points.scalar_type() == at::kDouble ? 1e-10 : 2e-6;
    auto columns = weights.reshape({1, -1, 1});
    for (int iteration = 0; iteration < 50; ++iteration) {
        auto correction = (columns * rotation_difference(rotations, mean.unsqueeze(1))).sum(1);
        mean = rotate_by(mean, correction);
        if ((vector_norm(correction) < tolerance).all().item<bool>()) {
            return cat({mean, (columns * rest(points, 4)).sum(1)}, -1);
        }
    }
    TORCH_CHECK_VALUE(false, "SO(3) sigma-point mean did not converge in its local chart");
}

// Weighted cross moment left^T W right.
Tensor moments(const Tensor& weights, const Tensor& left, const Tensor& right) {
    return matmul(transpose(left * weights.reshape({1, -1, 1})), right);
}

}  // namespace

// Initialize from three measured rotations: fit constant angular velocity and
// acceleration with three Gauss-Newton iterations, then propagate the two
// interval covariances through the CA model.
Estimate rotation_bootstrap(const Tensor& measured, const Tensor& variances,
                            const Tensor& velocity_noise, const Tensor& acceleration_noise,
                            double first_dt, double last_dt) {
    auto first_increment = rotation_difference(measured[1], measured[0]);
    auto last_increment = rotation_difference(measured[2], measured[1]);
    auto duration = first_dt + last_dt;
    auto acceleration = 2 * (last_increment / last_dt - first_increment / first_dt) / duration;
    auto velocity = last_increment / last_dt + (last_dt / 2) * acceleration;
    auto identity = at::eye(3, measured.options()).expand({measured.size(1), 3, 3});
    auto zero = at::zeros_like(identity);
    auto scales = tensor(measured, {1, 1, 1, 1 / duration, 1 / duration, 1 / duration});
    auto first_factor = first_dt * first_dt / 12;
    auto last_factor = last_dt * last_dt / 12;
    auto equations = [&](const Tensor& omega, const Tensor& alpha) {
        auto cross = at::linalg_cross(omega, alpha, -1);
        auto skew_velocity = skew(omega);
        auto skew_acceleration = skew(alpha);
        return Estimate{
            cat({omega - (last_dt + first_dt / 2) * alpha - first_factor * cross,
                 omega - last_dt / 2 * alpha - last_factor * cross}, -1),
            cat({cat({identity + first_factor * skew_acceleration,
                      -(last_dt + first_dt / 2) * identity - first_factor * skew_velocity}, -1),
                 cat({identity + last_factor * skew_acceleration,
                      -last_dt / 2 * identity - last_factor * skew_velocity}, -1)}, -2)
        };
    };
    auto observed = cat({first_increment / first_dt, last_increment / last_dt}, -1);
    for (int iteration = 0; iteration < 3; ++iteration) {
        auto [fitted, derivative] = equations(velocity, acceleration);
        auto correction = scales * at::linalg_solve(derivative * scales, (observed - fitted).unsqueeze(-1)).squeeze(-1);
        velocity = velocity + first(correction, 3);
        acceleration = acceleration + rest(correction, 3);
    }
    auto [fitted, derivative] = equations(velocity, acceleration);
    auto first_jacobian = left_jacobian(first_increment, true) / first_dt;
    auto last_jacobian = left_jacobian(last_increment, true) / last_dt;
    auto observed_jacobian = cat({
        cat({-matmul(first_jacobian, rotation_matrix(rotation_exp(first_increment))), first_jacobian, zero}, -1),
        cat({zero, -matmul(last_jacobian, rotation_matrix(rotation_exp(last_increment))), last_jacobian}, -1)
    }, -2);
    auto derivative_jacobian = scales.unsqueeze(-1) * at::linalg_solve(derivative * scales, observed_jacobian);
    auto jacobian = cat({cat({zero, zero, identity}, -1), derivative_jacobian}, -2);
    auto last_velocity = velocity - last_dt * acceleration;
    auto first_process = process_covariance(velocity - duration * acceleration, acceleration,
                                            first_dt, velocity_noise[0], acceleration_noise[0]);
    auto last_process = process_covariance(last_velocity, acceleration,
                                           last_dt, velocity_noise[1], acceleration_noise[1]);
    auto [increment, transfer] = transition(last_velocity, acceleration, constant(measured, last_dt));
    auto covariance = bootstrap_covariance(
        jacobian, at::repeat_interleave(variances.t(), 3, -1), transfer, first_process, last_process
    );
    return {cat({measured[2], velocity, acceleration}, -1), covariance};
}

// Predict one interval. EKF uses the closed-form left-Jacobian transition; UKF
// propagates sigma points. The third returned tensor is the smoother link.
Prediction rotation_predict(const Tensor& state, const Tensor& covariance, double dt,
                            const Tensor& velocity_noise, const Tensor& acceleration_noise,
                            bool unscented) {
    auto velocity = state.slice(-1, 4, 7);
    auto acceleration = rest(state, 7);
    auto process = process_covariance(velocity, acceleration, dt, velocity_noise, acceleration_noise);
    auto interval = constant(state, dt);
    if (!unscented) {
        auto [increment, transfer] = transition(velocity, acceleration, interval);
        auto mean = cat({normalize(quaternion_product(increment, first(state, 4))),
                         velocity + dt * acceleration, acceleration}, -1);
        return {mean, symmetrize(matmul(matmul(transfer, covariance), transpose(transfer)) + process), transfer};
    }
    auto sigma = sigma_points(state, covariance);
    auto point_velocity = sigma.states.slice(-1, 4, 7);
    auto point_acceleration = rest(sigma.states, 7);
    auto propagated = cat({
        rotate_by(first(sigma.states, 4), magnus(point_velocity, point_acceleration, interval)),
        point_velocity + dt * point_acceleration, point_acceleration
    }, -1);
    auto mean = mean_state(propagated, sigma.mean_weights);
    auto residual = state_difference(propagated, mean.unsqueeze(1));
    auto prior = moments(sigma.covariance_weights, residual, residual) + process;
    return {mean, symmetrize(prior), moments(sigma.covariance_weights, sigma.errors, residual)};
}

// Measurement update. EKF and UKF share the Joseph-form posterior and the chart
// transport; only the gain and innovation construction differ.
Estimate rotation_update(const Tensor& measurement, const Tensor& predicted,
                         const Tensor& covariance, const Tensor& noise, bool unscented) {
    auto identity = at::eye(9, predicted.options());
    auto measurement_covariance = noise.reshape({-1, 1, 1}) * identity.slice(0, 0, 3).slice(1, 0, 3);
    Tensor correction, posterior;
    if (unscented) {
        auto sigma = sigma_points(predicted, covariance);
        auto center = first(mean_state(sigma.states, sigma.mean_weights), 4);
        auto residual = rotation_difference(first(sigma.states, 4), center.unsqueeze(1));
        auto innovation = moments(sigma.covariance_weights, residual, residual) + measurement_covariance;
        auto cross = moments(sigma.covariance_weights, sigma.errors, residual);
        auto gain = transpose(solve_spd(innovation, transpose(cross)));
        correction = matmul(gain, rotation_difference(measurement, center).unsqueeze(-1)).squeeze(-1);
        auto conditional = sigma.errors - matmul(residual, transpose(gain));
        posterior = moments(sigma.covariance_weights, conditional, conditional)
                  + matmul(matmul(gain, measurement_covariance), transpose(gain));
    } else {
        auto cross = rows(covariance, 0, 3);
        auto gain = transpose(solve_spd(first(cross, 3) + measurement_covariance, cross));
        correction = matmul(gain, rotation_difference(measurement, first(predicted, 4)).unsqueeze(-1)).squeeze(-1);
        auto factor = identity - cat({gain, at::zeros_like(rest(covariance, 3))}, -1);
        posterior = matmul(matmul(factor, covariance), transpose(factor))
                  + matmul(matmul(gain, measurement_covariance), transpose(gain));
    }
    return {compose(predicted, correction), symmetrize(transport_covariance(posterior, first(correction, 3)))};
}

// RTS smoothing step. UKF uses the forward cross-covariance link; EKF uses the
// transition matrix applied to the filtered covariance.
Estimate rotation_smooth(const Tensor& filtered, const Tensor& covariance,
                         const Tensor& predicted, const Tensor& prior, const Tensor& link,
                         const Tensor& next_state, const Tensor& next_covariance, bool unscented) {
    auto right = unscented ? transpose(link) : matmul(link, covariance);
    auto gain = transpose(solve_spd(prior, right));
    auto delta = state_difference(next_state, predicted);
    auto next_in_prediction = transport_covariance(next_covariance, first(delta, 3), true);
    auto correction = matmul(gain, delta.unsqueeze(-1)).squeeze(-1);
    auto posterior = covariance + matmul(matmul(gain, next_in_prediction - prior), transpose(gain));
    return {compose(filtered, correction), symmetrize(transport_covariance(posterior, first(correction, 3)))};
}

}  // namespace filtering
