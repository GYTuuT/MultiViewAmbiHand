#pragma once

#include <cstdint>

namespace filtering::fixed {

// Per-row action consumed by the fixed-size trajectory driver. Unavailable,
// Measured, Interpolated, and Predicted are also the provenance codes returned
// to Python as the `source` field, so their numeric values are a public
// contract. FirstObservation is an internal warm-up step and is never emitted.
enum class Step : int64_t {
    Unavailable = 0,
    Measured = 1,
    Interpolated = 2,
    Predicted = 3,
    FirstObservation = 4,
};

}  // namespace filtering::fixed
