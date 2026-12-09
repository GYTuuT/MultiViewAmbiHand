#pragma once

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <torch/library.h>

#include "kernels.h"

namespace rotation_native {

// Parses a three-letter uppercase convention such as "XYZ" into the product
// order. Letters map to 0 = X, 1 = Y, 2 = Z; the middle axis must differ from
// both neighbours.
inline Axes parse_axes(std::string_view order) {
    TORCH_CHECK_VALUE(order.size() == 3, "Convention must have 3 letters.");
    TORCH_CHECK_VALUE(order[1] != order[0] && order[1] != order[2], "Invalid convention ", order);
    for (char axis : order) {
        TORCH_CHECK_VALUE(axis >= 'X' && axis <= 'Z', "Invalid letter ", axis, " in convention string.");
    }
    return {order[0]-'X', order[1]-'X', order[2]-'X'};
}

// Input and Output are flat widths; width 9 is a row-major 3x3 matrix and
// occupies two trailing dimensions.
template <Operation Op, int Input, int Output, typename Launch>
at::Tensor evaluate(const at::Tensor& input, std::string_view order, double eps, Launch launch) {
    constexpr bool matrix_input = Input == 9;
    constexpr bool matrix_output = Output == 9;
    constexpr int trailing = matrix_input ? 2 : 1;
    if constexpr (matrix_input) {
        TORCH_CHECK_VALUE(input.dim() >= 2 && input.size(-2) == 3 && input.size(-1) == 3,
                          "Expected a (..., 3, 3) matrix, got ", input.sizes());
    } else {
        TORCH_CHECK_VALUE(input.dim() >= 1 && input.size(-1) == Input,
                          "Expected final dimension ", Input, ", got ", input.sizes());
    }
    Axes axes{};
    if constexpr (Op == Operation::euler_angles_to_matrix || Op == Operation::matrix_to_euler_angles) {
        axes = parse_axes(order);
    }
    const auto batch_shape = input.sizes().slice(0, input.dim() - trailing);
    at::DimVector shape(batch_shape.begin(), batch_shape.end());
    if constexpr (matrix_output) {
        shape.push_back(3);
        shape.push_back(3);
    } else {
        shape.push_back(Output);
    }
    auto output = at::empty(shape, input.options());
    // Resolve negative views and materialize contiguous storage because the
    // kernels address one rotation per flat row offset.
    const auto data = input.resolve_neg().contiguous();
    const auto rotation_count = input.numel() / Input;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), "rotation_conversions", [&] {
        if (rotation_count) {
            launch.template operator()<Op, Input, Output>(
                data.const_data_ptr<scalar_t>(), output.mutable_data_ptr<scalar_t>(),
                rotation_count, axes, static_cast<scalar_t>(eps));
        }
    });
    return output;
}

// Maps the Python-facing operation name to the compile-time Operation and
// widths from ROTATION_OPERATIONS.
template <typename Launch>
at::Tensor dispatch(std::string_view operation, const at::Tensor& input,
                    std::string_view order, double eps, Launch launch) {
#define ROTATION_CASE(name, in, out) \
    if (operation == #name) return evaluate<Operation::name, in, out>(input, order, eps, launch);
    ROTATION_OPERATIONS(ROTATION_CASE)
#undef ROTATION_CASE
    TORCH_CHECK(false, "Unknown rotation conversion ", operation);
}

}  // namespace rotation_native
