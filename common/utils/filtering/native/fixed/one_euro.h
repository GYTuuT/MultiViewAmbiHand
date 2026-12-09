#pragma once

#include <cstdint>

#include "fixed/rotation.h"

namespace filtering::fixed {

// Device-side arguments for one One Euro pass over one track. `measurements` is
// (frames, tracks, width) with width 3 for xyz and 4 for wxyz; `intervals` is
// (frames,) in seconds; `previous` and `derivative` are the optional stream
// state with shapes (tracks, width) and (tracks, 3). `output` mirrors
// `measurements`; `velocity` is (tracks, 3).
template <typename S>
struct OneEuroPointers {
    const S* measurements;
    const double* intervals;
    const S* previous;
    const S* derivative;
    S* output;
    S* velocity;
    int64_t frames;
    int64_t tracks;
    double min_cutoff;
    double beta;
    double derivative_cutoff;

    template <bool Rotation>
    FILTER_MATH void run(int64_t track) const {
        constexpr int width = Rotation ? 4 : 3;
        // tau converts the Hz cutoffs into per-second time constants.
        constexpr double tau = 6.28318530717958647692;
        auto filtered = previous ? read<width, 1>(previous + track * width)
                                 : Matrix<S, width>{};
        auto speed = derivative ? read<3, 1>(derivative + track * 3)
                                : Matrix<S, 3>{};
        for (int64_t row = 0; row < frames; ++row) {
            auto index = (row * tracks + track) * width;
            auto observed = read<width, 1>(measurements + index);
            if constexpr (Rotation) {
                observed = normalize(observed);
            }
            auto dt = intervals[row];
            if (!row && !previous) {
                filtered = observed;
            } else {
                Angle<S> residual;
                if constexpr (Rotation) {
                    residual = rotation_difference(observed, filtered);
                } else {
                    residual = observed - filtered;
                }
                auto factor = tau * dt * derivative_cutoff;
                auto alpha = S(factor / (1 + factor));
                for (int axis = 0; axis < 3; ++axis) {
                    speed[axis][0] += alpha * (residual[axis][0] / S(dt) - speed[axis][0]);
                }
                auto cutoff = S(min_cutoff) + S(beta) * length(speed);
                auto scaled_cutoff = S(tau * dt) * cutoff;
                Angle<S> increment;
                accumulate(increment, residual, scaled_cutoff / (1 + scaled_cutoff));
                if constexpr (Rotation) {
                    filtered = normalize(quaternion_product(rotation_exp(increment), filtered));
                } else {
                    filtered = filtered + increment;
                }
            }
            write(output + index, filtered);
        }
        write(velocity + track * 3, speed);
    }
};

}  // namespace filtering::fixed
