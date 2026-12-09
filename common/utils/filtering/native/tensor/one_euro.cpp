#include "fused/one_euro.h"
#include "tensor/dispatch.h"
#include "tensor/tensor_math.h"
#include <ATen/Parallel.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

// One Euro schemas and implementations. `one_euro_fused` is the single-pass
// CPU/CUDA kernel; `one_euro_step` and `one_euro_sequence` are
// CompositeImplicitAutograd and remain differentiable.
namespace filtering {

// CPU implementation of the fused operator: one task owns a contiguous range of
// independent tracks.
std::tuple<Tensor, Tensor> one_euro_fused_cpu(
    const Tensor& measurements, const Tensor& intervals, const OptionalTensor& previous,
    const OptionalTensor& derivative, double cutoff, double beta, double derivative_cutoff
) {
    OneEuroInputs inputs(measurements, intervals, previous, derivative);
    bool rotation = measurements.size(-1) == 4;
    AT_DISPATCH_FLOATING_TYPES(measurements.scalar_type(), "filtering_one_euro_cpu", [&] {
        auto data = inputs.pointers<scalar_t>(cutoff, beta, derivative_cutoff);
        at::parallel_for(0, data.tracks, 32, [&](int64_t begin, int64_t end) {
            for (auto track = begin; track < end; ++track) {
                if (rotation) {
                    data.run<true>(track);
                } else {
                    data.run<false>(track);
                }
            }
        });
    });
    return {inputs.output, inputs.velocity};
}

// Route the fused call to the registered CPU or CUDA implementation. Intervals
// are converted to a float64 device tensor because the kernels read seconds.
std::tuple<Tensor, Tensor> one_euro_fused(
    const Tensor& measurements, at::ArrayRef<double> intervals, const OptionalTensor& previous,
    const OptionalTensor& velocity, double cutoff, double beta, double derivative_cutoff
) {
    static auto implementation = c10::Dispatcher::singleton()
        .findSchemaOrThrow("temporal_filtering::one_euro_fused", "").typed<FusedEuro>();
    return implementation.call(
        measurements, at::tensor(intervals, at::kDouble).to(measurements.device()),
        previous, velocity, cutoff, beta, derivative_cutoff
    );
}

// Fused kernels only accept float/double inputs outside autocast; everything
// else takes the composed path.
bool one_euro_can_fuse(const Tensor& measurement) {
    return (measurement.scalar_type() == at::kFloat || measurement.scalar_type() == at::kDouble)
        && !at::autocast::is_autocast_enabled(measurement.device().type());
}

// Stream update. The first call seeds the estimate and a zero derivative; later
// calls low-pass the derivative, then apply an adaptive-cutoff fraction of the
// residual. The rotation residual is a full-angle SO(3) Log in the output frame.
std::tuple<Tensor, Tensor> one_euro_step(
    const Tensor& measurement, const OptionalTensor& previous, const OptionalTensor& velocity,
    double seconds, std::optional<double> previous_seconds, double cutoff, double beta,
    double derivative_cutoff, bool rotation
) {
    TORCH_CHECK_VALUE(measurement.dim() == 2 && measurement.size(-1) == (rotation ? 4 : 3),
                      "measurement must have shape (J, ", rotation ? 4 : 3, ")");
    TORCH_CHECK_VALUE(std::isfinite(seconds), "One Euro stream seconds must be finite");
    auto observed = rotation ? normalize(measurement) : measurement;
    if (!previous) {
        return {observed.clone(), at::zeros_like(first(observed, 3))};
    }
    auto dt = seconds - *previous_seconds;
    TORCH_CHECK_VALUE(dt > 0, "One Euro stream seconds must be strictly increasing");
    TORCH_CHECK_VALUE(measurement.sizes() == previous->sizes(),
                      "measurement must retain its track shape until reset");
    TORCH_CHECK_VALUE(measurement.scalar_type() == previous->scalar_type(),
                      "measurement must retain its dtype until reset");
    if (one_euro_can_fuse(measurement) && measurement.device() == previous->device() &&
        can_fuse({measurement, *previous, *velocity})) {
        auto [result, derivative] = one_euro_fused(measurement.unsqueeze(0), {dt}, previous, velocity,
                                                   cutoff, beta, derivative_cutoff);
        return {result[0], derivative};
    }
    auto residual = rotation ? rotation_difference(observed, *previous) : observed - *previous;
    constexpr double tau = 6.28318530717958647692;
    auto factor = tau * dt * derivative_cutoff;
    auto filtered_velocity = *velocity + (factor / (1 + factor)) * (residual / dt - *velocity);
    auto scaled_cutoff = (tau * dt) * (cutoff + beta * vector_norm(filtered_velocity));
    auto increment = (scaled_cutoff / (1 + scaled_cutoff)) * residual;
    return {rotation ? rotate_by(*previous, increment) : *previous + increment, filtered_velocity};
}

// Filter one complete segment. The fused path is used when the inputs are
// eligible; otherwise the per-frame composite recurrence runs in order.
Tensor one_euro_sequence(
    const Tensor& measurements, const Tensor& seconds, double cutoff, double beta,
    double derivative_cutoff, bool rotation
) {
    TORCH_CHECK_VALUE(measurements.dim() == 3 && measurements.size(-1) == (rotation ? 4 : 3),
                      "measurements must have shape (T, J, ", rotation ? 4 : 3, ")");
    TORCH_CHECK_VALUE(seconds.dim() == 1 && seconds.size(0) == measurements.size(0),
                      "seconds must have shape (T,) matching measurements");
    if (measurements.size(0) == 0) {
        return measurements.clone();
    }
    auto clock = seconds_cpu(seconds);
    auto times = at::ArrayRef<double>(clock.const_data_ptr<double>(), clock.numel());
    validate_seconds(times);
    if (one_euro_can_fuse(measurements) && can_fuse({measurements})) {
        std::vector<double> intervals(times.size(), 0);
        for (size_t row = 1; row < times.size(); ++row) {
            intervals[row] = times[row] - times[row - 1];
        }
        return std::get<0>(one_euro_fused(measurements, intervals, std::nullopt, std::nullopt,
                                          cutoff, beta, derivative_cutoff));
    }
    std::vector<Tensor> outputs;
    outputs.reserve(times.size());
    OptionalTensor velocity;
    for (size_t row = 0; row < times.size(); ++row) {
        auto [value, next_velocity] = one_euro_step(
            measurements[row], row ? OptionalTensor(outputs.back()) : std::nullopt, velocity,
            times[row], row ? std::optional(times[row - 1]) : std::nullopt,
            cutoff, beta, derivative_cutoff, rotation
        );
        outputs.push_back(value);
        velocity = next_velocity;
    }
    return stack(outputs);
}

}  // namespace filtering

TORCH_LIBRARY_FRAGMENT(temporal_filtering, library) {
    library.def("one_euro_fused(Tensor measurements, Tensor intervals, Tensor? previous, Tensor? derivative, "
                "float cutoff, float beta, float derivative_cutoff) -> (Tensor, Tensor)");
    library.def("one_euro_step(Tensor measurement, Tensor? previous, Tensor? velocity, float seconds, "
                "float? previous_seconds, float cutoff, float beta, float derivative_cutoff, bool rotation) "
                "-> (Tensor, Tensor)",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::one_euro_step)));
    library.def("one_euro_sequence(Tensor measurements, Tensor seconds, float cutoff, float beta, "
                "float derivative_cutoff, bool rotation) -> Tensor",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::one_euro_sequence)));
}

TORCH_LIBRARY_IMPL(temporal_filtering, CPU, library) {
    library.impl("one_euro_fused", TORCH_FN(filtering::one_euro_fused_cpu));
}
