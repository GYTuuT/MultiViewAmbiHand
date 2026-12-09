#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>

#include "dispatch.h"

namespace quaternion_native {
namespace {

at::Tensor evaluate_cpu(std::string_view operation, const at::Tensor& a,
                        const std::optional<at::Tensor>& b, double epsilon) {
    // The factory turns the runtime operation resolved by dispatch() into the
    // compile-time Operation used by the shared row loop.
    return dispatch(operation, a, b, epsilon, []<Operation Op>() {
        return [](const at::Tensor& left, const at::Tensor& right, at::Tensor& out,
                  int64_t rows, double raw_epsilon) {
            AT_DISPATCH_FLOATING_TYPES(left.scalar_type(), "quaternion_cpu", [&] {
                const auto* left_data = left.const_data_ptr<scalar_t>();
                const auto* right_data =
                    right.defined() ? right.const_data_ptr<scalar_t>() : nullptr;
                auto* output = out.mutable_data_ptr<scalar_t>();
                const auto eps = effective_epsilon<scalar_t>(raw_epsilon);
                at::parallel_for(0, rows, 4096, [&](int64_t start, int64_t end) {
                    for (int64_t row = start; row < end; ++row) {
                        evaluate_row<Op>(left_data, right_data, output, row, eps);
                    }
                });
            });
        };
    });
}

}  // namespace
}  // namespace quaternion_native

TORCH_LIBRARY(quaternion_ops, m) {
    m.def("evaluate(str operation, Tensor a, Tensor? b, float epsilon) -> Tensor");
}

TORCH_LIBRARY_IMPL(quaternion_ops, CPU, m) {
    m.impl("evaluate", quaternion_native::evaluate_cpu);
}
