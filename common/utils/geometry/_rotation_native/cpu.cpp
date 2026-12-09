#include "dispatch.h"

#include <ATen/Parallel.h>

#include <cstdint>

namespace rotation_native {
namespace {

// Each worker converts a contiguous range of rotations. 4096 keeps the range
// large enough to amortize the parallel_for scheduling overhead.
constexpr int64_t kParallelGrain = 4096;

template <Operation Op, int Input, int Output, typename T>
void convert_rows(const T* input, T* output, int64_t count, Axes axes, T eps) {
    at::parallel_for(0, count, kParallelGrain, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            convert<Op>(input + row*Input, output + row*Output, axes, eps);
        }
    });
}

}  // namespace

at::Tensor evaluate_cpu(std::string_view operation, const at::Tensor& input,
                        std::string_view order, double eps) {
    return dispatch(operation, input, order, eps,
        []<Operation Op, int Input, int Output, typename T>(
            const T* data, T* result, int64_t count, Axes axes, T epsilon) {
            convert_rows<Op, Input, Output>(data, result, count, axes, epsilon);
        });
}

}  // namespace rotation_native

TORCH_LIBRARY(rotation_conversions, m) {
    m.def("evaluate(str operation, Tensor input, str convention, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(rotation_conversions, CPU, m) {
    m.impl("evaluate", rotation_native::evaluate_cpu);
}
