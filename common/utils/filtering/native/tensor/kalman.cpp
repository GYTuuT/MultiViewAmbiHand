#include "tensor/kalman_model.h"
#include "tensor/timeline.h"
#include "tensor/dispatch.h"
#include "fused/trajectory.h"
#include <ATen/Parallel.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <utility>
#include <vector>

// Kalman schemas and implementations. Position uses a constant-acceleration
// model; rotation uses the SO(3) error-state model in tensor/rotation.cpp.
// The fused operators mirror the fixed/ drivers; the Composite operators remain
// differentiable and support EKF.
namespace filtering {

namespace {

using Data = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;

// Status codes come from fixed/Status; 2 is a non-converged sigma-point mean,
// 1 is a non-positive-definite covariance, 0 is success.
void check_kalman_status(const Tensor& status) {
    auto error = status.numel() ? static_cast<fixed::Status>(status.max().item<int>())
                                : fixed::Status::Ok;
    TORCH_CHECK_VALUE(error != fixed::Status::MeanDiverged,
                      "SO(3) sigma-point mean did not converge in its local chart");
    TORCH_CHECK_LINALG(error == fixed::Status::Ok,
                       "Kalman Cholesky factorization failed for a non-positive-definite covariance");
}

// CPU implementation of the fused single-step operator. One parallel task owns
// four tracks; each track is sequential in time.
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> kalman_step_cpu(
    const Tensor& state, const Tensor& covariance, const OptionalTensor& observed, const OptionalTensor& noise,
    const Tensor& velocity, const Tensor& acceleration, double dt, bool rotation
) {
    StepInputs inputs(state, covariance, observed, noise, velocity, acceleration, rotation);
    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "filtering_kalman_step_cpu", [&] {
        auto data = inputs.pointers<scalar_t>(dt);
        at::parallel_for(0, state.size(0), 4, [&](int64_t begin, int64_t end) {
            for (auto track = begin; track < end; ++track) {
                if (rotation) {
                    data.run_rotation(track);
                } else {
                    data.run_position(track);
                }
            }
        });
    });
    return {inputs.next, inputs.posterior, inputs.predicted, inputs.prior, inputs.link, inputs.status};
}

// CPU implementation of the fused trajectory operator. The smoothing history is
// task-local scratch memory sized by the number of frames.
std::tuple<Tensor, Tensor, Tensor> kalman_fused_cpu(
    const Tensor& measurements, const Tensor& seconds, const Tensor& steps, const Tensor& noise,
    const Tensor& velocity, const Tensor& acceleration, double initial_velocity,
    double initial_acceleration, bool smooth, bool rotation
) {
    TrajectoryInputs inputs(measurements, seconds, steps, noise, velocity, acceleration, rotation);
    auto status = inputs.status.mutable_data_ptr<int>();
    AT_DISPATCH_FLOATING_TYPES(measurements.scalar_type(), "filtering_kalman_cpu", [&] {
        auto data = inputs.pointers<scalar_t>(initial_velocity, initial_acceleration);
        at::parallel_for(0, data.tracks, 4, [&](int64_t begin, int64_t end) {
            if (rotation) {
                std::vector<fixed::RotationFrame<scalar_t>> history(smooth ? data.frames : 0);
                for (auto track = begin; track < end; ++track) {
                    status[track] = static_cast<int>(
                        fixed::rotation_track(data, track, smooth ? history.data() : nullptr)
                    );
                }
            } else {
                std::vector<fixed::PositionFrame<scalar_t>> history(smooth ? data.frames : 0);
                for (auto track = begin; track < end; ++track) {
                    status[track] = static_cast<int>(
                        fixed::position_track(data, track, smooth ? history.data() : nullptr)
                    );
                }
            }
        });
    });
    return {inputs.output, inputs.variance, inputs.status};
}

// Initial derivative variances must be finite and positive; they are priors, not
// measurement noise.
void validate_prior(double velocity, double acceleration) {
    TORCH_CHECK_VALUE(std::isfinite(velocity) && velocity > 0,
                      "initial velocity variance must be finite and positive");
    TORCH_CHECK_VALUE(std::isfinite(acceleration) && acceleration > 0,
                      "initial acceleration variance must be finite and positive");
}

Tensor output_of(const Tensor& state, Model kind) {
    return kind == Model::Position ? state.select(1, 0) : first(state, 4);
}

Tensor uncertainty_of(const Tensor& covariance, Model kind) {
    return kind == Model::Position ? covariance.select(1, 0).select(1, 0)
                                   : first(rows(covariance, 0, 3), 3);
}

Tensor noise_for(const Tensor& measurements, const OptionalTensor& supplied,
                 int64_t count, double fallback, const char* name, const char* shape) {
    if (!supplied) {
        return at::full({count, measurements.size(1)}, fallback, measurements.options());
    }
    TORCH_CHECK_VALUE(supplied->sizes() == at::IntArrayRef({count, measurements.size(1)}),
                      name, " must have shape ", shape);
    return supplied->to(measurements.options());
}

void check_noise(const Tensor& noise, const char* message) {
    TORCH_CHECK_VALUE((at::isfinite(noise) & (noise > 0)).all().item<bool>(), message);
}

// Three-observation bootstrap for the position model: solve the constant-
// acceleration state from the measured rows, then propagate the measurement and
// process covariances through the same model.
Estimate position_bootstrap(const Tensor& measured, const Tensor& variances,
                            const Tensor& velocity_noise, const Tensor& acceleration_noise,
                            double first_dt, double last_dt) {
    auto duration = first_dt + last_dt;
    auto acceleration = tensor(measured, {
        2 / (first_dt * duration), -2 / (first_dt * last_dt), 2 / (last_dt * duration)
    });
    auto velocity = tensor(measured, {0, -1 / last_dt, 1 / last_dt}) + last_dt / 2 * acceleration;
    auto jacobian = stack({tensor(measured, {0, 0, 1}), velocity, acceleration});
    auto [first_transfer, first_velocity, first_acceleration] = ca_model(measured, first_dt);
    auto [last_transfer, last_velocity, last_acceleration] = ca_model(measured, last_dt);
    auto covariance = bootstrap_covariance(
        jacobian, variances.t(), last_transfer,
        ca_process(velocity_noise[0], acceleration_noise[0], first_velocity, first_acceleration),
        ca_process(velocity_noise[1], acceleration_noise[1], last_velocity, last_acceleration)
    );
    return {matmul(jacobian, measured.transpose(0, 1)), covariance};
}

Estimate bootstrap(const Tensor& measured, const Tensor& variances,
                   const Tensor& velocity_noise, const Tensor& acceleration_noise,
                   double first_dt, double last_dt, bool rotation) {
    if (rotation) {
        return rotation_bootstrap(measured, variances, velocity_noise, acceleration_noise, first_dt, last_dt);
    }
    return position_bootstrap(measured, variances, velocity_noise, acceleration_noise, first_dt, last_dt);
}

// Initialize from one observation: the measured value is the state center, the
// derivative means are zero, and the caller supplies the derivative variances.
Estimate initialize(const Tensor& measurement, const Tensor& noise, double velocity, double acceleration,
                    bool rotation) {
    validate_prior(velocity, acceleration);
    auto count = measurement.size(0);
    auto measurement_noise = noise.expand({count});
    if (rotation) {
        auto diagonal = cat({measurement_noise.unsqueeze(-1).expand({count, 3}),
                             at::full({count, 3}, velocity, measurement.options()),
                             at::full({count, 3}, acceleration, measurement.options())}, -1);
        return {cat({normalize(measurement), at::zeros({count, 6}, measurement.options())}, -1),
                at::diag_embed(diagonal)};
    }
    auto zero = at::zeros_like(measurement);
    auto diagonal = stack({measurement_noise, at::full_like(measurement_noise, velocity),
                           at::full_like(measurement_noise, acceleration)}, -1);
    return {stack({measurement, zero, zero}, 1), at::diag_embed(diagonal)};
}

Prediction predict(const Tensor& state, const Tensor& covariance, double dt,
                   const Tensor& velocity_noise, const Tensor& acceleration_noise, Model kind) {
    if (kind != Model::Position) {
        return rotation_predict(state, covariance, dt, velocity_noise, acceleration_noise, kind == Model::Ukf);
    }
    auto [transfer, velocity, acceleration] = ca_model(state, dt);
    auto process = ca_process(velocity_noise, acceleration_noise, velocity, acceleration);
    return {matmul(transfer, state),
            symmetrize(matmul(matmul(transfer, covariance), transpose(transfer)) + process),
            transfer};
}

Estimate update(const Tensor& measurement, const Tensor& predicted, const Tensor& covariance,
                const Tensor& noise, Model kind) {
    if (kind != Model::Position) {
        return rotation_update(measurement, predicted, covariance, noise, kind == Model::Ukf);
    }
    auto residual = measurement - output_of(predicted, Model::Position);
    auto column = covariance.select(-1, 0);
    auto gain = column / (column.select(-1, 0) + noise).unsqueeze(-1);
    auto state = predicted + outer_product(gain, residual);
    auto factor = at::eye(3, predicted.options())
                - cat({gain.unsqueeze(-1), at::zeros_like(rest(covariance, 1))}, -1);
    auto posterior = matmul(matmul(factor, covariance), transpose(factor))
                   + noise.unsqueeze(-1).unsqueeze(-1) * outer_product(gain, gain);
    return {state, symmetrize(posterior)};
}

struct Frame {
    Tensor state;
    Tensor covariance;
    Tensor predicted;
    Tensor prior;
    Tensor link;
};

Frame step(const Tensor& state, const Tensor& covariance, const OptionalTensor& measurement,
           const OptionalTensor& noise, const Tensor& velocity, const Tensor& acceleration,
           double dt, Model kind) {
    auto [predicted, prior, link] = predict(state, covariance, dt, velocity, acceleration, kind);
    auto [next, posterior] = measurement ? update(*measurement, predicted, prior, *noise, kind)
                                         : Estimate{predicted, prior};
    return {next, posterior, predicted, prior, link};
}

// One stream step. The fused operator is used only for position or UKF with
// matching layout/dtype and no autograd, vmap, or autocast; EKF always takes the
// composed transition.
Data stream_step(const Tensor& state, const Tensor& covariance, const OptionalTensor& measurement,
                 const OptionalTensor& noise, const Tensor& velocity, const Tensor& acceleration,
                 double dt, int64_t kind) {
    const auto model = static_cast<Model>(kind);
    auto same_layout = [&](const Tensor& value) {
        return value.scalar_type() == state.scalar_type() && value.device() == state.device();
    };
    auto matching_measurement = !measurement ||
        (measurement->sizes() == at::IntArrayRef({state.size(0), model == Model::Position ? 3 : 4}) &&
         same_layout(*measurement) && same_layout(*noise));
    if (model != Model::Ekf && state.size(0) && matching_measurement &&
        (state.scalar_type() == at::kFloat || state.scalar_type() == at::kDouble) &&
        !at::autocast::is_autocast_enabled(state.device().type()) &&
        can_fuse({state, covariance, velocity, acceleration, measurement.value_or(state), noise.value_or(state)})) {
        static auto implementation = c10::Dispatcher::singleton()
            .findSchemaOrThrow("temporal_filtering::kalman_step_fused", "").typed<FusedStep>();
        auto [next, posterior, predicted, prior, link, status] = implementation.call(
            state, covariance, measurement, noise, velocity, acceleration, dt, model == Model::Ukf
        );
        check_kalman_status(status);
        return {next, posterior, predicted, prior, link};
    }
    auto observed = measurement && model != Model::Position ? OptionalTensor(normalize(*measurement)) : measurement;
    auto result = step(state, covariance, observed, noise, velocity, acceleration, dt, model);
    return {result.state, result.covariance, result.predicted, result.prior, result.link};
}

Tensor ca_transition(const Tensor& reference, double dt) {
    return std::get<0>(ca_model(reference, dt));
}

Tensor warm_measurement(const Tensor& measurement, bool rotation) {
    return rotation ? normalize(measurement) : measurement.clone();
}

Estimate backward(const Frame& current, const Frame& next, const Tensor& state,
                  const Tensor& covariance, Model kind) {
    if (kind != Model::Position) {
        return rotation_smooth(current.state, current.covariance, next.predicted, next.prior,
                               next.link, state, covariance, kind == Model::Ukf);
    }
    auto gain = transpose(solve_spd(next.prior, matmul(next.link, current.covariance)));
    return {current.state + matmul(gain, state - next.predicted),
            symmetrize(current.covariance + matmul(matmul(gain, covariance - next.prior), transpose(gain)))};
}

// RTS pass over a contiguous run [start, end). The history holds forward frames;
// the first smoothed state is the last filtered state.
void smooth_run(const std::vector<Frame>& history, int64_t start, int64_t end,
                Tensor& output, Tensor& variance, Model kind) {
    if (end - start < 2) {
        return;
    }
    auto state = history[end - 1].state;
    auto covariance = history[end - 1].covariance;
    for (auto row = end - 2; row >= start; --row) {
        std::tie(state, covariance) = backward(history[row], history[row + 1], state, covariance, kind);
        output[row].copy_(output_of(state, kind));
        if (variance.defined()) {
            variance[row].copy_(uncertainty_of(covariance, kind));
        }
    }
}

void check_measurements(const Tensor& measurements, bool rotation) {
    TORCH_CHECK_VALUE(measurements.dim() == 3 && measurements.size(-1) == (rotation ? 4 : 3),
                      "measurements must have shape (T,J,", rotation ? 4 : 3, ")");
}

// Legacy complete/masked batch API. The first three real observations bootstrap
// the state; later real rows are steps and missing rows are skipped. Optional
// smoothing revisits only the initialized suffix.
std::tuple<Tensor, Tensor, Tensor> legacy(
    const Tensor& measurements, const OptionalTensor& seconds, const OptionalTensor& observed,
    const OptionalTensor& measurement_noise, const OptionalTensor& process_velocity,
    const OptionalTensor& process_acceleration, double default_noise, double default_velocity,
    double default_acceleration, double dt, bool smooth, bool rotation
) {
    check_measurements(measurements, rotation);
    auto count = measurements.size(0);
    TORCH_CHECK_VALUE(rotation || observed || count >= 3, "measurements must contain at least three frames");
    TORCH_CHECK_VALUE(!seconds || seconds->dim() != 1 || seconds->size(0) == count,
                      "timestamps must have one value per observation");
    auto clock = seconds ? *seconds : at::arange(count, at::kDouble) * dt;
    auto mask = observed ? *observed : at::ones({count}, at::kBool);
    Timeline timeline(clock, mask, count);
    auto noise = noise_for(measurements, measurement_noise, count, default_noise,
                           "measurement_noise", "(T,J)");
    auto velocity = noise_for(measurements, process_velocity, std::max<int64_t>(count - 1, 0),
                              default_velocity, "process_noise tensors", "(T-1,J)");
    auto acceleration = noise_for(measurements, process_acceleration, std::max<int64_t>(count - 1, 0),
                                  default_acceleration, "process_noise tensors", "(T-1,J)");
    auto kind = rotation ? Model::Ekf : Model::Position;
    auto output = at::full_like(measurements, nan);
    auto variance = observed ? at::full_like(measurement_noise.value_or(noise), nan) : Tensor();
    std::vector<int64_t> valid(count, 0);
    std::vector<Frame> history(smooth ? count : 0);
    std::vector<Tensor> warm_measurements, warm_noise, warm_velocity, warm_acceleration;
    std::vector<double> warm_times;
    Frame state;
    int64_t initialized = count;
    for (int64_t row = 0; row < count; ++row) {
        auto time = timeline.seconds[row];
        bool real = timeline.observed[row];
        if (!state.state.defined()) {
            if (!real) {
                continue;
            }
            auto measured = rotation ? normalize(measurements[row]) : measurements[row];
            output[row].copy_(measured);
            valid[row] = 1;
            warm_measurements.push_back(measured);
            warm_noise.push_back(noise[row]);
            if (!warm_times.empty()) {
                warm_velocity.push_back(velocity[row - 1]);
                warm_acceleration.push_back(acceleration[row - 1]);
            }
            warm_times.push_back(time);
            if (variance.defined()) {
                variance[row].copy_(measurement_noise.value_or(noise)[row]);
            }
            if (warm_times.size() == 3) {
                std::tie(state.state, state.covariance) = bootstrap(
                    stack(warm_measurements), stack(warm_noise), stack(warm_velocity), stack(warm_acceleration),
                    warm_times[1] - warm_times[0], time - warm_times[1], rotation
                );
                initialized = row;
            }
        } else {
            OptionalTensor measured = real
                ? OptionalTensor(rotation ? normalize(measurements[row]) : measurements[row]) : std::nullopt;
            state = step(state.state, state.covariance, measured, real ? OptionalTensor(noise[row]) : std::nullopt,
                         velocity[row - 1], acceleration[row - 1], time - timeline.seconds[row - 1], kind);
            output[row].copy_(output_of(state.state, kind));
            valid[row] = 1;
        }
        if (state.state.defined()) {
            if (variance.defined()) {
                variance[row].copy_(uncertainty_of(state.covariance, kind));
            }
            if (smooth) {
                history[row] = state;
            }
        }
    }
    if (smooth) {
        smooth_run(history, initialized, count, output, variance, kind);
    }
    auto validity = indices(observed.value_or(output), valid).to(at::kBool);
    return {output, variance.defined() ? variance : at::empty({0}, output.options()), validity};
}

// Settings shared by the planning and execution helpers of `trajectory`.
struct TrajectorySpec {
    double max_age;
    std::optional<double> max_span;
    bool rotation;
};

// Measurement rows and the per-row schedule produced by the planning pass.
struct PreparedTrajectory {
    Tensor values;
    Tensor used_noise;
    std::vector<int64_t> schedule;
    bool has_real;
};

// Planning pass: assign each row a Step, synthesize interpolated measurements
// for short gaps, and derive the variance used for those pseudo-observations.
// `plan.source` is rewritten when max_span is disabled because that mode reports
// observed/predicted provenance without interpolation.
PreparedTrajectory prepare_trajectory(
    const Tensor& measurements, const Tensor& seconds, const Tensor& noise,
    const Tensor& velocity, const Tensor& acceleration,
    const OptionalTensor& interpolation_noise, const Timeline& timeline,
    GapPlan& plan, const TrajectorySpec& spec
) {
    auto count = measurements.size(0);
    auto values = measurements;
    auto used_noise = noise;
    std::vector<int64_t> schedule(count, static_cast<int64_t>(fixed::Step::Unavailable));
    std::vector<int64_t> missing, pseudo;
    int64_t last_real = -1;
    int64_t last_gap = -1;
    Tensor gap_variance;
    Tensor differentiable_clock;
    Tensor override;
    if (spec.max_span && interpolation_noise) {
        TORCH_CHECK_VALUE(interpolation_noise->sizes() == noise.sizes(),
                          "interpolation_noise must have shape (T,J)");
        override = interpolation_noise->to(noise.options());
    }
    for (int64_t row = 0; row < count; ++row) {
        auto time = timeline.seconds[row];
        auto source = plan.source[row];
        bool initialize_row = last_real < 0;
        if (!spec.max_span) {
            initialize_row = initialize_row || time - timeline.seconds[last_real] > spec.max_age + time_tolerance;
            source = timeline.observed[row] ? static_cast<int64_t>(fixed::Step::Measured)
                   : initialize_row ? static_cast<int64_t>(fixed::Step::Unavailable)
                   : static_cast<int64_t>(fixed::Step::Predicted);
            plan.source[row] = source;
        } else {
            initialize_row = initialize_row || (source == static_cast<int64_t>(fixed::Step::Measured) &&
                time - timeline.seconds[last_real] > *spec.max_span + time_tolerance);
        }
        if (source == static_cast<int64_t>(fixed::Step::Unavailable) ||
            source == static_cast<int64_t>(fixed::Step::Predicted)) {
            missing.push_back(row);
            schedule[row] = source;
            continue;
        }
        schedule[row] = initialize_row ? static_cast<int64_t>(fixed::Step::FirstObservation) : source;
        if (source == static_cast<int64_t>(fixed::Step::Measured)) {
            last_real = row;
        } else {
            auto left = plan.left[row];
            auto right = plan.right[row];
            auto fraction = plan.fraction[row];
            if (pseudo.empty()) {
                values = measurements.clone();
                used_noise = noise.clone();
                if (!can_fuse({seconds})) {
                    differentiable_clock = seconds.to(measurements.device());
                }
            }
            pseudo.push_back(row);
            auto weight = differentiable_clock.defined()
                ? ((differentiable_clock[row] - differentiable_clock[left]) /
                   (differentiable_clock[right] - differentiable_clock[left])).to(measurements.scalar_type())
                : constant(measurements, fraction);
            if (spec.rotation) {
                auto start = normalize(measurements[left]);
                values[row].copy_(rotate_by(start, weight * rotation_difference(normalize(measurements[right]), start)));
            } else {
                values[row].copy_((1 - weight) * measurements[left] + weight * measurements[right]);
            }
            if (override.defined()) {
                used_noise[row].copy_(override[row]);
            } else {
                if (last_gap != left) {
                    auto covariance = at::zeros({measurements.size(1), 3, 3}, measurements.options());
                    for (auto interval = left; interval < right; ++interval) {
                        auto [transfer, velocity_basis, acceleration_basis] = ca_model(
                            measurements, timeline.seconds[interval + 1] - timeline.seconds[interval]
                        );
                        covariance = matmul(matmul(transfer, covariance), transpose(transfer)) +
                            ca_process(velocity[interval], acceleration[interval], velocity_basis, acceleration_basis);
                    }
                    gap_variance = covariance.select(1, 0).select(1, 0);
                    last_gap = left;
                }
                used_noise[row].copy_(at::maximum(noise[left], noise[right]) + 4 * weight * (1 - weight) * gap_variance);
            }
        }
    }
    if (!pseudo.empty()) {
        check_noise(used_noise.index_select(0, indices(noise, pseudo)),
                    "consumed observation variances must be finite and positive");
    }
    used_noise = missing.empty() ? used_noise.clone() : used_noise.index_fill(0, indices(noise, missing), nan);
    return {values, used_noise, std::move(schedule), last_real >= 0};
}

// Fused execution: one dispatcher call for the whole scheduled trajectory.
std::tuple<Tensor, Tensor, Tensor> run_fused_trajectory(
    const PreparedTrajectory& prepared, const Tensor& clock, const Tensor& velocity,
    const Tensor& acceleration, double initial_velocity, double initial_acceleration,
    const TrajectorySpec& spec
) {
    static auto implementation = c10::Dispatcher::singleton()
        .findSchemaOrThrow("temporal_filtering::kalman_fused", "").typed<FusedTrajectory>();
    return implementation.call(
        prepared.values, clock, indices(prepared.values, prepared.schedule), prepared.used_noise,
        velocity, acceleration, initial_velocity, initial_acceleration, spec.max_span.has_value(),
        spec.rotation
    );
}

// Composed execution: per-row prediction/update, followed by an RTS pass over
// each contiguous run when smoothing is requested.
std::pair<Tensor, Tensor> run_composite_trajectory(
    const PreparedTrajectory& prepared, const Timeline& timeline, const Tensor& velocity,
    const Tensor& acceleration, double initial_velocity, double initial_acceleration,
    const TrajectorySpec& spec
) {
    auto count = prepared.values.size(0);
    auto output = at::full_like(prepared.values, nan);
    auto variance = spec.rotation
        ? at::full({count, prepared.values.size(1), 3, 3}, nan, prepared.values.options())
        : at::full_like(prepared.used_noise, nan);
    auto kind = spec.rotation ? Model::Ukf : Model::Position;
    std::vector<Frame> history(spec.max_span ? count : 0);
    Frame state;
    int64_t run_start = -1;
    for (int64_t row = 0; row < count; ++row) {
        auto action = prepared.schedule[row];
        if (spec.max_span && run_start >= 0 &&
            (action == static_cast<int64_t>(fixed::Step::Unavailable) ||
             action == static_cast<int64_t>(fixed::Step::FirstObservation))) {
            smooth_run(history, run_start, row, output, variance, kind);
            run_start = -1;
        }
        if (action == static_cast<int64_t>(fixed::Step::Unavailable)) {
            continue;
        }
        if (action == static_cast<int64_t>(fixed::Step::FirstObservation)) {
            std::tie(state.state, state.covariance) = initialize(
                prepared.values[row], prepared.used_noise[row], initial_velocity, initial_acceleration,
                spec.rotation
            );
            run_start = row;
        } else {
            OptionalTensor measured, measurement_variance;
            if (action != static_cast<int64_t>(fixed::Step::Predicted)) {
                measured = spec.rotation ? normalize(prepared.values[row]) : prepared.values[row];
                measurement_variance = prepared.used_noise[row];
            }
            state = step(state.state, state.covariance, measured, measurement_variance, velocity[row - 1],
                         acceleration[row - 1], timeline.seconds[row] - timeline.seconds[row - 1], kind);
        }
        output[row].copy_(output_of(state.state, kind));
        variance[row].copy_(uncertainty_of(state.covariance, kind));
        if (spec.max_span) {
            history[row] = state;
        }
    }
    if (spec.max_span && run_start >= 0) {
        smooth_run(history, run_start, count, output, variance, kind);
    }
    return {output, variance};
}

// Full-timeline entry: validate inputs, plan gaps, select the fused or composed
// execution, and return output, variance, provenance, used noise, and anchors.
Data trajectory(
    const Tensor& measurements, const Tensor& seconds, const Tensor& observed,
    const OptionalTensor& measurement_noise, const OptionalTensor& process_velocity,
    const OptionalTensor& process_acceleration, const OptionalTensor& interpolation_noise,
    double default_noise, double default_velocity, double default_acceleration,
    double initial_velocity, double initial_acceleration, double max_age,
    std::optional<double> max_span, bool rotation
) {
    check_measurements(measurements, rotation);
    auto count = measurements.size(0);
    Timeline timeline(seconds, observed, count);
    auto noise = noise_for(measurements, measurement_noise, count, default_noise,
                           "measurement_noise", "(T,J)");
    auto velocity = noise_for(measurements, process_velocity, std::max<int64_t>(count - 1, 0),
                              default_velocity, "process_noise tensors", "(T-1,J)");
    auto acceleration = noise_for(measurements, process_acceleration, std::max<int64_t>(count - 1, 0),
                                  default_acceleration, "process_noise tensors", "(T-1,J)");
    check_noise(noise.index({timeline.mask.to(noise.device())}), "real observation variances must be finite and positive");
    auto plan = plan_gaps(timeline, max_span.value_or(0), max_age);
    TrajectorySpec spec{max_age, max_span, rotation};
    auto prepared = prepare_trajectory(measurements, seconds, noise, velocity, acceleration,
                                       interpolation_noise, timeline, plan, spec);
    auto source = indices(measurements, plan.source);
    auto anchors = max_span ? endpoints(measurements, plan)
                            : at::full({count, 2}, -1, measurements.options().dtype(at::kLong));
    if (prepared.has_real) {
        validate_prior(initial_velocity, initial_acceleration);
    }
    auto fused = (measurements.scalar_type() == at::kFloat || measurements.scalar_type() == at::kDouble) &&
                 !at::autocast::is_autocast_enabled(measurements.device().type()) &&
                 can_fuse({prepared.values, prepared.used_noise, velocity, acceleration});
    if (fused) {
        auto [output, variance, status] = run_fused_trajectory(
            prepared, timeline.clock.to(prepared.values.device()), velocity, acceleration,
            initial_velocity, initial_acceleration, spec
        );
        check_kalman_status(status);
        return {output, variance, source, prepared.used_noise, anchors};
    }
    auto [output, variance] = run_composite_trajectory(
        prepared, timeline, velocity, acceleration, initial_velocity, initial_acceleration, spec
    );
    return {output, variance, source, prepared.used_noise, anchors};
}

}  // namespace

}  // namespace filtering

TORCH_LIBRARY_FRAGMENT(temporal_filtering, library) {
    using c10::DispatchKey;
    library.def("kalman_fused(Tensor measurements, Tensor seconds, Tensor steps, Tensor noise, "
                "Tensor velocity, Tensor acceleration, float initial_velocity, float initial_acceleration, "
                "bool smooth, bool rotation) -> (Tensor, Tensor, Tensor)");
    library.def("kalman_step_fused(Tensor state, Tensor covariance, Tensor? observed, Tensor? noise, "
                "Tensor velocity, Tensor acceleration, float dt, bool rotation) "
                "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    library.def("kalman_initialize(Tensor measurement, Tensor noise, float velocity, float acceleration, "
                "bool rotation) -> (Tensor, Tensor)",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::initialize)));
    library.def("kalman_bootstrap(Tensor measured, Tensor variances, Tensor velocity_noise, "
                "Tensor acceleration_noise, float first_dt, float last_dt, bool rotation) -> (Tensor, Tensor)",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::bootstrap)));
    library.def("kalman_step(Tensor state, Tensor covariance, Tensor? measurement, Tensor? noise, "
                "Tensor velocity, Tensor acceleration, float dt, int kind) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::stream_step)));
    library.def("kalman_warm_measurement(Tensor measurement, bool rotation) -> Tensor",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::warm_measurement)));
    library.def("kalman_ca_transition(Tensor reference, float dt) -> Tensor",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::ca_transition)));
    library.def("kalman_legacy(Tensor measurements, Tensor? seconds, Tensor? observed, Tensor? measurement_noise, "
                "Tensor? process_velocity, Tensor? process_acceleration, float default_noise, float default_velocity, "
                "float default_acceleration, float dt, bool smooth, bool rotation) -> (Tensor, Tensor, Tensor)",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::legacy)));
    library.def("kalman_trajectory(Tensor measurements, Tensor seconds, Tensor observed, Tensor? measurement_noise, "
                "Tensor? process_velocity, Tensor? process_acceleration, Tensor? interpolation_noise, float default_noise, "
                "float default_velocity, float default_acceleration, float initial_velocity, float initial_acceleration, "
                "float max_age, float? max_span, bool rotation) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
                torch::dispatch(DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::trajectory)));
}

TORCH_LIBRARY_IMPL(temporal_filtering, CPU, library) {
    library.impl("kalman_fused", TORCH_FN(filtering::kalman_fused_cpu));
    library.impl("kalman_step_fused", TORCH_FN(filtering::kalman_step_cpu));
}
