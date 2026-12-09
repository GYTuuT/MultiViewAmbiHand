#pragma once

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <torch/library.h>

#include <optional>
#include <string_view>

#include "kernels.h"

namespace quaternion_native {

// Executes a fixed-width operation over leading broadcast axes.
//
// Launch must be callable as launch(left, right, out, rows, epsilon), where
// left and right hold contiguous row storage (right is undefined for
// single-input operations), out receives rows * Width<Op>::output values, and
// rows is the broadcast batch size. Row widths and the input count come from
// Width<Op>.
template <Operation Op, typename Launch>
at::Tensor evaluate(const at::Tensor& a, const std::optional<at::Tensor>& b,
                    double epsilon, Launch launch) {
    using Shape = Width<Op>;

    // The fixed-width kernels read raw storage, so validate at the tensor boundary.
    TORCH_CHECK(a.dim() && a.size(-1) == Shape::left,
                "Expected first input ending in ", Shape::left, ", got ", a.sizes());
    TORCH_CHECK(a.scalar_type() == at::kFloat || a.scalar_type() == at::kDouble,
                "Expected float32 or float64, got ", a.scalar_type());
    TORCH_CHECK(b.has_value() == (Shape::right != 0),
                Shape::right != 0 ? "Expected two tensor inputs"
                                  : "Expected one tensor input");

    const auto a_batch = a.sizes().slice(0, a.dim() - 1);
    at::DimVector shape(a_batch.begin(), a_batch.end());
    at::Tensor left = a;
    at::Tensor right;
    if constexpr (Shape::right != 0) {
        TORCH_CHECK(b->dim() && b->size(-1) == Shape::right,
                    "Expected second input ending in ", Shape::right, ", got ", b->sizes());
        TORCH_CHECK(a.device() == b->device() && a.scalar_type() == b->scalar_type(),
                    "Inputs must share device and dtype");
        shape = at::infer_size_dimvector(a_batch, b->sizes().slice(0, b->dim() - 1));
        // Reuse the last dimension for both expansions, then restore the batch shape.
        shape.push_back(Shape::left);
        left = a.expand(shape);
        shape.back() = Shape::right;
        right = b->expand(shape);
        shape.pop_back();
    }

    if constexpr (Shape::output == 9) {
        shape.push_back(3);  // 3x3 matrix
        shape.push_back(3);
    } else if constexpr (Shape::output != 1) {
        shape.push_back(Shape::output);
    }
    auto out = at::empty(shape, a.options());
    if (out.numel() != 0) {
        // resolve_neg preserves the values of PyTorch lazy negative views.
        left = left.resolve_neg().contiguous();
        if constexpr (Shape::right != 0) right = right.resolve_neg().contiguous();
        launch(left, right, out, out.numel() / Shape::output, epsilon);
    }
    return out;
}

// Resolves a runtime operation name to its compile-time Operation and calls
// evaluate() with the launch returned by launch_factory:
//     launch_factory.template operator()<Op>()
// The factory keeps the backend launch in a single place while the operation
// table stays the only list of names and widths. The stringified names are
// the native ABI used by quaternion_ops_native.py.
template <typename LaunchFactory>
at::Tensor dispatch(std::string_view operation, const at::Tensor& a,
                    const std::optional<at::Tensor>& b, double epsilon,
                    LaunchFactory launch_factory) {
#define QUAT_DISPATCH(name, left, right, output)                          \
    if (operation == #name) {                                             \
        return evaluate<Operation::name>(                                 \
            a, b, epsilon,                                                \
            launch_factory.template operator()<Operation::name>());       \
    }
    QUATERNION_OPERATIONS(QUAT_DISPATCH)
#undef QUAT_DISPATCH
    TORCH_CHECK(false, "Unknown quaternion operation ", operation);
}

}  // namespace quaternion_native
