#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "fixed/matrix.h"

namespace filtering::fixed {

// Jacobi eigen-decomposition of a symmetric 4x4 second-moment matrix. The
// column of the largest eigenvalue is the principal quaternion; `reference`
// selects the q/-q sign that stays in the same hemisphere as the center sample.
// The upper triangle of `moment` is accumulated by the caller; the lower
// triangle is mirrored before the sweeps.
template <typename Scalar>
FILTER_MATH void dominant_quaternion(Scalar (&moment)[4][4], const Scalar* reference, Scalar* output) {
    Scalar vectors[4][4]{};
    Scalar trace = 0;
    for (int axis = 0; axis < 4; ++axis) {
        trace += moment[axis][axis];
        vectors[axis][axis] = 1;
        for (int other = 0; other < axis; ++other) {
            moment[axis][other] = moment[other][axis];
        }
    }
    const auto tolerance = std::numeric_limits<Scalar>::epsilon() * trace;
    for (int sweep = 0; sweep < 12; ++sweep) {
        bool rotated = false;
        for (int axis = 0; axis < 3; ++axis) {
            for (int other = axis + 1; other < 4; ++other) {
                auto off_diagonal = moment[axis][other];
                if (std::abs(off_diagonal) <= tolerance) {
                    continue;
                }
                rotated = true;
                auto half_difference = (moment[other][other] - moment[axis][axis]) / 2;
                auto tangent = off_diagonal / (half_difference + std::copysign(
                    std::hypot(half_difference, off_diagonal), half_difference
                ));
                auto cosine = 1 / std::sqrt(1 + tangent * tangent);
                auto sine = tangent * cosine;
                moment[axis][axis] -= tangent * off_diagonal;
                moment[other][other] += tangent * off_diagonal;
                moment[axis][other] = moment[other][axis] = 0;
                for (int component = 0; component < 4; ++component) {
                    if (component != axis && component != other) {
                        auto left = moment[component][axis];
                        auto right = moment[component][other];
                        moment[axis][component] = moment[component][axis] = cosine * left - sine * right;
                        moment[other][component] = moment[component][other] = sine * left + cosine * right;
                    }
                    auto left = vectors[component][axis];
                    auto right = vectors[component][other];
                    vectors[component][axis] = cosine * left - sine * right;
                    vectors[component][other] = sine * left + cosine * right;
                }
            }
        }
        if (!rotated) {
            break;
        }
    }
    int principal = 0;
    for (int axis = 1; axis < 4; ++axis) {
        if (moment[axis][axis] > moment[principal][principal]) {
            principal = axis;
        }
    }
    Scalar alignment = 0;
    for (int axis = 0; axis < 4; ++axis) {
        alignment += reference[axis] * vectors[axis][principal];
    }
    for (int axis = 0; axis < 4; ++axis) {
        output[axis] = alignment < 0 ? -vectors[axis][principal] : vectors[axis][principal];
    }
}

// Weighted Gaussian window over rows [bounds[0], bounds[1]). `values` is
// (frames, tracks, width); `uniform_step > 0` uses sample offsets for a regular
// grid, otherwise real seconds. The host planner already truncates at 3 sigma
// and renormalizes at the boundaries. Rotation accumulates q q^T and returns the
// principal eigenvector; position returns the weighted mean.
template <typename Scalar, bool Rotation>
FILTER_MATH void gaussian_window(const Scalar* values, const double* seconds, const int64_t* bounds,
                                 Scalar* output, int64_t tracks, int64_t track, int64_t center,
                                 double sigma, double uniform_step) {
    constexpr int width = Rotation ? 4 : 3;
    auto value_at = [&](int64_t row) { return values + (row * tracks + track) * width; };
    Scalar total = 0;
    Scalar position[3]{};
    Scalar moment[4][4]{};
    for (auto sample = bounds[0]; sample < bounds[1]; ++sample) {
        Scalar dt = uniform_step > 0 ? (center - sample) * uniform_step
                                     : seconds[center] - seconds[sample];
        Scalar scaled = dt / static_cast<Scalar>(sigma);
        Scalar weight = std::exp(Scalar(-0.5) * scaled * scaled);
        auto value = value_at(sample);
        if constexpr (Rotation) {
            for (int axis = 0; axis < 4; ++axis) {
                for (int other = axis; other < 4; ++other) {
                    moment[axis][other] += weight * (value[axis] * value[other]);
                }
            }
        } else {
            total += weight;
            for (int axis = 0; axis < 3; ++axis) {
                position[axis] += weight * value[axis];
            }
        }
    }
    if constexpr (Rotation) {
        dominant_quaternion(moment, value_at(center), output);
    } else {
        for (int axis = 0; axis < 3; ++axis) {
            output[axis] = position[axis] / total;
        }
    }
}

}  // namespace filtering::fixed
