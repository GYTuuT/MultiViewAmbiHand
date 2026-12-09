#include "tensor/timeline.h"
#include "fixed/gaussian.h"
#include "tensor/dispatch.h"
#include <algorithm>
#include <ATen/Parallel.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

// Gaussian averaging schemas and implementations. The composed path keeps
// gradients through value and clock tensors; the fused window operator is used
// only when the inputs are outside autograd/autocast.
namespace filtering {

using Window = Tensor(const Tensor&, const Tensor&, const Tensor&, double, double, int64_t, bool);

Tensor gaussian_windows_cpu(const Tensor& values, const Tensor& clock, const Tensor& bounds,
                            double sigma, double uniform_step, int64_t offset, bool rotation) {
    auto contiguous = values.contiguous();
    auto tracks = values.size(1);
    auto width = values.size(2);
    auto output = at::empty({bounds.size(0), tracks, width}, values.options());
    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "filtering_gaussian_cpu", [&] {
        const auto* samples = contiguous.const_data_ptr<scalar_t>();
        const auto* times = clock.const_data_ptr<double>();
        const auto* ranges = bounds.const_data_ptr<int64_t>();
        auto* result = output.mutable_data_ptr<scalar_t>();
        at::parallel_for(0, output.size(0) * tracks, 128, [&](int64_t begin, int64_t end) {
            for (auto index = begin; index < end; ++index) {
                auto row = index / tracks;
                auto track = index % tracks;
                if (rotation) {
                    fixed::gaussian_window<scalar_t, true>(samples, times, ranges + 2 * row,
                        result + index * width, tracks, track, offset + row, sigma, uniform_step);
                } else {
                    fixed::gaussian_window<scalar_t, false>(samples, times, ranges + 2 * row,
                        result + index * width, tracks, track, offset + row, sigma, uniform_step);
                }
            }
        });
    });
    return output;
}

// Host-side window bounds. A regular grid uses a fixed sample radius; an
// irregular clock falls back to lower/upper_bound on the real times. `step` is
// the uniform spacing, or 0 for irregular clocks. `latest` emits only the last
// row and therefore skips leading windows.
Tensor gaussian_windows(const Tensor& values, at::ArrayRef<double> seconds, double sigma,
                        bool causal, bool rotation, bool latest) {
    auto count = values.size(0);
    auto offset = latest ? count - 1 : 0;
    auto tolerance = 4 * std::numeric_limits<double>::epsilon()
                   * std::max(std::abs(seconds.front()), std::abs(seconds.back()));
    auto step = count > 1 ? (seconds.back() - seconds.front()) / (count - 1) : 0;
    for (int64_t row = 1; row < count; ++row) {
        if (std::abs((seconds[row] - seconds.front()) - row * step) > tolerance) {
            step = 0;
            break;
        }
    }
    std::vector<int64_t> bounds;
    bounds.reserve(2 * (count - offset));
    auto radius = step == 0 ? 0 : static_cast<int64_t>(
        std::min<double>(count - 1, std::floor((3 * sigma + tolerance) / step))
    );
    for (auto row = offset; row < count; ++row) {
        if (step > 0) {
            bounds.push_back(std::max<int64_t>(0, row - radius));
            bounds.push_back(causal ? row + 1 : std::min(count, row + radius + 1));
        } else {
            bounds.push_back(std::lower_bound(
                seconds.begin(), seconds.end(), seconds[row] - 3 * sigma - tolerance
            ) - seconds.begin());
            bounds.push_back(causal ? row + 1 : std::upper_bound(
                seconds.begin(), seconds.end(), seconds[row] + 3 * sigma + tolerance
            ) - seconds.begin());
        }
    }
    static auto implementation = c10::Dispatcher::singleton()
        .findSchemaOrThrow("temporal_filtering::gaussian_windows", "").typed<Window>();
    return implementation.call(values, at::tensor(seconds, at::kDouble).to(values.device()),
                               indices(values, bounds).reshape({-1, 2}), sigma, step, offset, rotation);
}

// Composed averaging path. Regular, non-latest grids use a conv1d kernel;
// otherwise each output gathers its support and applies normalized weights.
// Rotation inputs arrive as outer products q q^T; the caller extracts the
// principal eigenvector afterwards.
Tensor gaussian_average(const Tensor& values, const Tensor& clock, at::ArrayRef<double> seconds,
                        double sigma, bool causal, bool latest) {
    auto count = values.size(0);
    auto output_count = latest ? 1 : count;
    if (count < 2 || sigma == 0) {
        return values.slice(0, count - output_count).clone();
    }
    auto scale = std::max(std::abs(seconds.front()), std::abs(seconds.back()));
    auto tolerance = 4 * std::numeric_limits<double>::epsilon() * scale;
    auto step = (seconds.back() - seconds.front()) / (count - 1);
    auto flat = values.flatten(1);
    bool uniform = true;
    for (int64_t row = 1; row < count; ++row) {
        uniform &= std::abs((seconds[row] - seconds.front()) - row * step) <= tolerance;
    }
    if (uniform && !latest) {
        auto radius = static_cast<int64_t>(
            std::min<double>(count - 1, std::floor((3 * sigma + tolerance) / step))
        );
        auto offsets = at::arange(-radius, causal ? 1 : radius + 1, values.options());
        auto step_tensor = ((clock.select(0, count - 1) - clock.select(0, 0)) / (count - 1))
            .to(values.scalar_type());
        auto kernel = (-(offsets * step_tensor).square() / (2 * sigma * sigma)).exp().reshape({1, 1, -1});
        auto pad = [radius, causal](const Tensor& data) {
            return at::constant_pad_nd(data, {radius, causal ? 0 : radius});
        };
        auto denominator = at::conv1d(pad(at::ones({1, 1, count}, values.options())), kernel);
        return (at::conv1d(pad(flat.t().unsqueeze(1)), kernel) / denominator)
            .squeeze(1).t().reshape_as(values);
    }
    std::vector<int64_t> left, right;
    int64_t width = 0;
    for (int64_t row = count - output_count; row < count; ++row) {
        auto left_edge = std::lower_bound(seconds.begin(), seconds.end(), seconds[row] - 3 * sigma - tolerance);
        auto right_edge = causal ? seconds.begin() + row + 1
            : std::upper_bound(seconds.begin(), seconds.end(), seconds[row] + 3 * sigma + tolerance);
        left.push_back(left_edge - seconds.begin());
        right.push_back(right_edge - seconds.begin());
        width = std::max(width, right.back() - left.back());
    }
    auto samples = indices(values, left).unsqueeze(1)
        + at::arange(width, values.options().dtype(at::kLong));
    auto supported = samples < indices(values, right).unsqueeze(1);
    samples = samples.clamp_max(count - 1);
    auto gaps = (clock.slice(0, count - output_count).unsqueeze(1) - clock.index({samples}))
                    .to(values.scalar_type());
    auto weights = (-gaps.square() / (2 * sigma * sigma)).exp() * supported;
    weights = weights / weights.sum(-1, true);
    auto shape = values.sizes().vec();
    shape[0] = output_count;
    return at::einsum("tw,twc->tc", {weights, flat.index({samples})}).reshape(shape);
}

// Full timeline path: normalize measured rotations, interpolate short internal
// gaps, split the timeline at long gaps/disabled rows, average each run, then
// apply the causal mask. `latest` returns only the last output row.
std::tuple<Tensor, Tensor, Tensor> gaussian(
    const Tensor& measurements, const Tensor& seconds, const Tensor& observed,
    double sigma, double max_span, bool causal, bool rotation, bool latest
) {
    auto count = measurements.size(0);
    Timeline timeline(seconds, observed, count);
    auto plan = plan_gaps(timeline, max_span, 0);
    auto values = measurements;
    std::vector<int64_t> real_rows, gap_rows, left, right;
    for (int64_t row = 0; row < count; ++row) {
        if (plan.source[row] == static_cast<int64_t>(fixed::Step::Measured)) {
            real_rows.push_back(row);
        } else if (plan.source[row] == static_cast<int64_t>(fixed::Step::Interpolated)) {
            gap_rows.push_back(row);
            left.push_back(plan.left[row]);
            right.push_back(plan.right[row]);
        }
    }
    if (rotation && !real_rows.empty()) {
        auto rows = indices(values, real_rows);
        values = values.index_copy(0, rows, normalize(values.index_select(0, rows)));
    }
    if (!gap_rows.empty()) {
        auto clock = seconds.to(values.device(), at::kDouble);
        auto gap_index = indices(values, gap_rows);
        auto left_index = indices(values, left);
        auto right_index = indices(values, right);
        auto left_time = clock.index_select(0, left_index);
        auto fractions = (clock.index_select(0, gap_index) - left_time) /
                         (clock.index_select(0, right_index) - left_time);
        values = values.index_copy(
            0, gap_index,
            interpolate(values.index_select(0, left_index), values.index_select(0, right_index),
                        fractions.to(values.scalar_type()).reshape({-1, 1, 1}), rotation)
        );
    }
    auto output = at::full_like(latest ? values.slice(0, count - 1) : values, nan);
    for (int64_t start = 0; start < count;) {
        if (!plan.source[start]) {
            ++start;
            continue;
        }
        auto end = start + 1;
        while (end < count && plan.source[end] &&
               (plan.source[end] != static_cast<int64_t>(fixed::Step::Measured) ||
                timeline.seconds[end] - timeline.seconds[end - 1] <= max_span + time_tolerance)) {
            ++end;
        }
        if (!latest || end == count) {
            auto current = values.slice(0, start, end);
            auto reference = latest ? current.slice(0, current.size(0) - 1) : current;
            auto mean = reference;
            if (sigma != 0 && values.size(1) != 0) {
                auto clock = timeline.seconds.slice(start, end - start);
                auto fused = current.dim() == 3 && current.size(-1) == (rotation ? 4 : 3) &&
                             (current.scalar_type() == at::kFloat || current.scalar_type() == at::kDouble) &&
                             !at::autocast::is_autocast_enabled(current.device().type()) &&
                             can_fuse({current, seconds});
                if (fused) {
                    mean = gaussian_windows(current, clock, sigma, causal, rotation, latest);
                } else {
                    mean = gaussian_average(rotation ? outer_product(current, current) : current,
                                            seconds.slice(0, start, end).to(values.device(), at::kDouble),
                                            clock, sigma, causal, latest);
                    if (rotation) {
                        mean = std::get<1>(at::linalg_eigh(mean)).select(-1, -1);
                        mean = at::where((mean * reference).sum(-1, true) < 0, -mean, mean);
                    }
                }
            }
            if (latest) {
                output = mean;
            } else {
                output.slice(0, start, end).copy_(mean);
            }
        }
        start = end;
    }
    if (causal && !latest) {
        output = at::where(observed.to(values.device()).reshape({-1, 1, 1}), output, nan);
        for (auto row : gap_rows) {
            plan.source[row] = static_cast<int64_t>(fixed::Step::Unavailable);
            plan.left[row] = plan.right[row] = -1;
        }
    }
    return {output, indices(values, plan.source), endpoints(values, plan)};
}

// Streaming advance: keep only the finite kernel/history horizon, append the new
// sample, and emit an output only for a real observation. A short gap is filled
// for later real outputs; already emitted rows are never revised.
std::tuple<OptionalTensor, OptionalTensor, Tensor, Tensor> gaussian_advance(
    const OptionalTensor& measurement, const OptionalTensor& history, const Tensor& clock,
    const Tensor& mask, double seconds, double sigma, double max_span, bool rotation
) {
    auto times = clock.const_data_ptr<double>();
    auto count = clock.numel();
    TORCH_CHECK_VALUE(!count || seconds > times[count - 1],
                      "Gaussian stream seconds must be strictly increasing");
    auto cutoff = seconds - std::max(3 * sigma, max_span);
    int64_t begin = 0;
    while (begin + 1 < count && times[begin + 1] < cutoff) {
        ++begin;
    }
    auto next_clock = cat({clock.slice(0, begin), constant(clock, seconds).reshape({1})});
    auto next_mask = cat({mask.slice(0, begin), constant(mask, measurement.has_value()).reshape({1})});
    if (!measurement && !history) {
        return {std::nullopt, std::nullopt, next_clock, next_mask};
    }
    auto sample = measurement ? *measurement : at::full_like((*history)[0], nan);
    auto previous = history ? history->slice(0, begin)
        : at::full({count - begin, sample.size(0), sample.size(1)}, nan, sample.options());
    auto next_history = cat({previous, sample.unsqueeze(0)});
    if (!measurement) {
        return {std::nullopt, next_history, next_clock, next_mask};
    }
    auto [output, source, anchors] = gaussian(
        next_history, next_clock, next_mask, sigma, max_span, true, rotation, true
    );
    return {output[0].clone(), next_history, next_clock, next_mask};
}

}  // namespace filtering

TORCH_LIBRARY_FRAGMENT(temporal_filtering, library) {
    library.def("gaussian_windows(Tensor values, Tensor clock, Tensor bounds, float sigma, "
                "float uniform_step, int offset, bool rotation) -> Tensor");
    library.def("gaussian(Tensor measurements, Tensor seconds, Tensor observed, float sigma, "
                "float max_span, bool causal, bool rotation, bool latest=False) -> (Tensor, Tensor, Tensor)",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::gaussian)));
    library.def("gaussian_advance(Tensor? measurement, Tensor? history, Tensor clock, Tensor mask, "
                "float seconds, float sigma, float max_span, bool rotation) -> (Tensor?, Tensor?, Tensor, Tensor)",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(filtering::gaussian_advance)));
}

TORCH_LIBRARY_IMPL(temporal_filtering, CPU, library) {
    library.impl("gaussian_windows", TORCH_FN(filtering::gaussian_windows_cpu));
}
