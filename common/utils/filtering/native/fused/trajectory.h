#pragma once

#include <tuple>
#include <vector>

#include "fixed/kalman_step.h"
#include "fixed/trajectory.h"
#include "types.h"

namespace filtering {

// Dispatcher signatures of the two fused Kalman operators.
using FusedTrajectory = std::tuple<Tensor, Tensor, Tensor>(
    const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
    const Tensor&, double, double, bool, bool);

using FusedStep = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>(
    const Tensor&, const Tensor&, const OptionalTensor&, const OptionalTensor&,
    const Tensor&, const Tensor&, double, bool);

// Host-side binding for temporal_filtering::kalman_fused. Measurements are
// (frames, tracks, 3|4), steps are the per-row schedule as int64, noise is
// (frames, tracks), and velocity/acceleration are (frames-1, tracks). Output
// mirrors measurements; variance is (frames, tracks) for position and
// (frames, tracks, 3, 3) for rotation.
struct TrajectoryInputs {
    Tensor measurements;
    Tensor seconds;
    Tensor steps;
    Tensor noise;
    Tensor velocity;
    Tensor acceleration;
    Tensor output;
    Tensor variance;
    Tensor status;

    TrajectoryInputs(const Tensor& values, const Tensor& clock, const Tensor& schedule,
                     const Tensor& measurement_noise, const Tensor& qv, const Tensor& qa, bool rotation)
        : measurements(values.contiguous()), seconds(clock.contiguous()), steps(schedule.contiguous()),
          noise(measurement_noise.contiguous()), velocity(qv.contiguous()), acceleration(qa.contiguous()),
          output(at::full_like(measurements, nan)),
          variance(at::full(rotation ? std::vector<int64_t>{values.size(0), values.size(1), 3, 3}
                                     : std::vector<int64_t>{values.size(0), values.size(1)},
                            nan, values.options())),
          status(at::zeros({values.size(1)}, values.options().dtype(at::kInt))) {}

    template <typename S>
    fixed::Trajectory<S> pointers(double initial_velocity, double initial_acceleration) {
        return {
            measurements.const_data_ptr<S>(), seconds.const_data_ptr<double>(),
            steps.const_data_ptr<int64_t>(), noise.const_data_ptr<S>(),
            velocity.const_data_ptr<S>(), acceleration.const_data_ptr<S>(),
            output.mutable_data_ptr<S>(), variance.mutable_data_ptr<S>(),
            measurements.size(0), measurements.size(1), S(initial_velocity), S(initial_acceleration)
        };
    }
};

// Host-side binding for temporal_filtering::kalman_step_fused. State is
// (tracks, 9|10), covariance is (tracks, 3, 3) or (tracks, 9, 9), and the
// optional observation/noise are (tracks, 3|4) and (tracks,).
struct StepInputs {
    Tensor state;
    Tensor covariance;
    OptionalTensor observed;
    OptionalTensor noise;
    Tensor velocity;
    Tensor acceleration;
    Tensor next;
    Tensor posterior;
    Tensor predicted;
    Tensor prior;
    Tensor link;
    Tensor status;

    StepInputs(const Tensor& means, const Tensor& cov, const OptionalTensor& measurement,
               const OptionalTensor& variance, const Tensor& qv, const Tensor& qa, bool rotation)
        : state(means.contiguous()), covariance(cov.contiguous()),
          observed(measurement ? OptionalTensor(measurement->contiguous()) : std::nullopt),
          noise(variance ? OptionalTensor(variance->expand({means.size(0)}).contiguous()) : std::nullopt),
          velocity(qv.expand({means.size(0)}).contiguous()), acceleration(qa.expand({means.size(0)}).contiguous()),
          next(at::empty_like(state)), posterior(at::empty_like(covariance)),
          predicted(at::empty_like(state)), prior(at::empty_like(covariance)),
          link(rotation ? at::empty_like(covariance) : at::empty({3, 3}, means.options())),
          status(at::empty({rotation ? means.size(0) : 0}, means.options().dtype(at::kInt))) {}

    template <typename S>
    fixed::KalmanStepPointers<S> pointers(double dt) {
        return {
            state.const_data_ptr<S>(), covariance.const_data_ptr<S>(),
            observed ? observed->const_data_ptr<S>() : nullptr,
            noise ? noise->const_data_ptr<S>() : nullptr,
            velocity.const_data_ptr<S>(), acceleration.const_data_ptr<S>(),
            next.mutable_data_ptr<S>(), posterior.mutable_data_ptr<S>(), predicted.mutable_data_ptr<S>(),
            prior.mutable_data_ptr<S>(), link.mutable_data_ptr<S>(), status.mutable_data_ptr<int>(), dt
        };
    }
};

}  // namespace filtering
