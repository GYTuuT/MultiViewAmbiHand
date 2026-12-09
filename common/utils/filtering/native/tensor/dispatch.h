#pragma once

#include <ATen/ATen.h>
#include <c10/core/GradMode.h>
#include <cmath>
#include <initializer_list>
#include <limits>

#include "types.h"

namespace filtering {

// Move acquisition times to the host once per call for gap planning. The
// returned tensor owns the storage that Timeline borrows from.
inline Tensor seconds_cpu(const Tensor& seconds) {
    TORCH_CHECK_VALUE(seconds.dim() == 1, "seconds must have shape (T,)");
    return seconds.to(at::kCPU, at::kDouble).contiguous();
}

// Host-side planning requires finite, strictly increasing times.
inline void validate_seconds(at::ArrayRef<double> seconds) {
    double previous = -std::numeric_limits<double>::infinity();
    for (auto time : seconds) {
        TORCH_CHECK_VALUE(std::isfinite(time) && time > previous,
                          "seconds must be finite and strictly increasing");
        previous = time;
    }
}

// Fused operators run outside autograd and vmap. Any input participating in
// those transforms falls back to the composed, differentiable path.
inline bool can_fuse(std::initializer_list<Tensor> inputs) {
    for (const auto& value : inputs) {
        if ((c10::GradMode::is_enabled() && value.requires_grad()) ||
            value._fw_grad(0).defined() ||
            value.key_set().has(c10::DispatchKey::FuncTorchBatched)) {
            return false;
        }
    }
    return true;
}

}  // namespace filtering
