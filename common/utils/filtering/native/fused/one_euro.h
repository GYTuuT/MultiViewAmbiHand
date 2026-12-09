#pragma once

#include <tuple>

#include "fixed/one_euro.h"
#include "types.h"

namespace filtering {

// Dispatcher signature of temporal_filtering::one_euro_fused.
using FusedEuro = std::tuple<Tensor, Tensor>(
    const Tensor&, const Tensor&, const OptionalTensor&, const OptionalTensor&, double, double, double);

// Host-side binding for the fused One Euro kernel. Measurements are
// (frames, tracks, 3|4); intervals are (frames,) seconds; previous/derivative
// carry the optional per-track stream state. Output mirrors measurements and
// velocity is (tracks, 3).
struct OneEuroInputs {
    Tensor measurements;
    Tensor intervals;
    OptionalTensor previous;
    OptionalTensor derivative;
    Tensor output;
    Tensor velocity;

    OneEuroInputs(const Tensor& values, const Tensor& elapsed, const OptionalTensor& prior,
                  const OptionalTensor& prior_derivative)
        : measurements(values.contiguous()), intervals(elapsed.contiguous()),
          previous(prior ? OptionalTensor(prior->contiguous()) : std::nullopt),
          derivative(prior_derivative ? OptionalTensor(prior_derivative->contiguous()) : std::nullopt),
          output(at::empty_like(measurements)), velocity(at::empty({values.size(1), 3}, values.options())) {}

    template <typename S>
    fixed::OneEuroPointers<S> pointers(double cutoff, double beta, double derivative_cutoff) {
        return {
            measurements.const_data_ptr<S>(), intervals.const_data_ptr<double>(),
            previous ? previous->const_data_ptr<S>() : nullptr,
            derivative ? derivative->const_data_ptr<S>() : nullptr,
            output.mutable_data_ptr<S>(), velocity.mutable_data_ptr<S>(),
            measurements.size(0), measurements.size(1), cutoff, beta, derivative_cutoff
        };
    }
};

}  // namespace filtering
