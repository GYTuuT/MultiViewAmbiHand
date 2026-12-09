#pragma once

#include <vector>

#include "fixed/schedule.h"
#include "tensor/dispatch.h"
#include "tensor/tensor_math.h"

namespace filtering {

constexpr double time_tolerance = 1e-10;

// Host view of one acquisition timeline. The struct owns the CPU copies of the
// clock and observation mask; `seconds` and `observed` are views into those
// members and must not outlive them. Device kernels receive the clock tensor
// separately.
struct Timeline {
    Tensor clock;
    Tensor mask;
    at::ArrayRef<double> seconds;
    const bool* observed;

    Timeline(const Tensor& times, const Tensor& real, int64_t count)
        : clock(seconds_cpu(times)), mask(real.to(at::kCPU, at::kBool).contiguous()),
          seconds(clock.const_data_ptr<double>(), clock.numel()),
          observed(mask.const_data_ptr<bool>()) {
        TORCH_CHECK_VALUE(clock.size(0) == count && mask.dim() == 1 && mask.size(0) == count,
                          "time and observation mask must have one entry per frame");
        validate_seconds(seconds);
    }
};

// Row provenance and short-gap interpolation anchors. `source` uses Step values;
// `left`/`right` are input rows with -1 marking "no anchor"; `fraction` is the
// time position of a gap row between its two anchors.
struct GapPlan {
    std::vector<int64_t> source;
    std::vector<int64_t> left;
    std::vector<int64_t> right;
    std::vector<double> fraction;
};

// Mark measured rows, fill internal gaps whose real endpoints are within
// max_span, then mark the tail predicted while it stays within max_age of the
// last measured row. max_span == 0 disables interpolation.
inline GapPlan plan_gaps(const Timeline& timeline, double max_span, double max_age) {
    auto count = timeline.seconds.size();
    GapPlan plan{
        std::vector<int64_t>(count, static_cast<int64_t>(fixed::Step::Unavailable)),
        std::vector<int64_t>(count, -1),
        std::vector<int64_t>(count, -1),
        std::vector<double>(count, 0)
    };
    int64_t last = -1;
    for (int64_t row = 0; row < static_cast<int64_t>(count); ++row) {
        if (!timeline.observed[row]) {
            continue;
        }
        plan.source[row] = static_cast<int64_t>(fixed::Step::Measured);
        if (last >= 0) {
            auto span = timeline.seconds[row] - timeline.seconds[last];
            if (span <= max_span + time_tolerance) {
                for (auto gap = last + 1; gap < row; ++gap) {
                    plan.source[gap] = static_cast<int64_t>(fixed::Step::Interpolated);
                    plan.left[gap] = last;
                    plan.right[gap] = row;
                    plan.fraction[gap] = (timeline.seconds[gap] - timeline.seconds[last]) / span;
                }
            }
        }
        last = row;
    }
    if (last >= 0) {
        for (int64_t row = last + 1; row < static_cast<int64_t>(count); ++row) {
            if (timeline.seconds[row] - timeline.seconds[last] > max_age + time_tolerance) {
                break;
            }
            plan.source[row] = static_cast<int64_t>(fixed::Step::Predicted);
        }
    }
    return plan;
}

// Move host row indices to the reference device.
inline Tensor indices(const Tensor& reference, at::ArrayRef<int64_t> values) {
    return at::tensor(values, at::kLong).to(reference.device());
}

// Stack the interpolation anchors into (count, 2) row indices.
inline Tensor endpoints(const Tensor& reference, const GapPlan& plan) {
    return stack({indices(reference, plan.left), indices(reference, plan.right)}, -1);
}

// Linear interpolation for positions, shortest-arc SLERP for quaternions. The
// angle is stored in half-turns so sinc() supplies the zero-angle limit.
inline Tensor interpolate(const Tensor& left, const Tensor& right, const Tensor& fraction,
                          bool rotation) {
    if (!rotation) {
        return left + fraction * (right - left);
    }
    constexpr double pi = 3.14159265358979323846;
    auto dot = (left * right).sum(-1, true);
    auto aligned = at::where(dot < 0, -right, right);
    auto angle = dot.abs().clamp_max(1).acos() / pi;
    auto left_fraction = 1 - fraction;
    auto denominator = angle.sinc();
    return normalize(
        (left_fraction * (left_fraction * angle).sinc() / denominator) * left +
        (fraction * (fraction * angle).sinc() / denominator) * aligned
    );
}

}  // namespace filtering
