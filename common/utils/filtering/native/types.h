#pragma once

#include <ATen/ATen.h>
#include <limits>
#include <optional>

namespace filtering {

using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;

// Sentinel written into rows that no filter path produced.
inline constexpr double nan = std::numeric_limits<double>::quiet_NaN();

}  // namespace filtering
