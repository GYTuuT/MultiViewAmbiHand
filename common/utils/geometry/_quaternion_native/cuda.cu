#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "dispatch.h"

namespace quaternion_native {
namespace {

template <Operation Op, typename T>
__global__ void evaluate_cuda_rows(const T* left, const T* right, T* output,
                                   int64_t rows, T epsilon) {
    const auto step = int64_t(gridDim.x) * blockDim.x;
    for (auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += step) {
        evaluate_row<Op>(left, right, output, row, epsilon);
    }
}

at::Tensor evaluate_cuda(std::string_view operation, const at::Tensor& a,
                         const std::optional<at::Tensor>& b, double epsilon) {
    const c10::cuda::CUDAGuard guard(a.device());
    // The factory turns the runtime operation resolved by dispatch() into the
    // compile-time Operation used by the shared row loop.
    return dispatch(operation, a, b, epsilon, []<Operation Op>() {
        return [](const at::Tensor& left, const at::Tensor& right, at::Tensor& out,
                  int64_t rows, double raw_epsilon) {
            const auto stream = c10::cuda::getCurrentCUDAStream(left.get_device());
            constexpr int threads = 256;
            const auto blocks =
                static_cast<int>(std::min<int64_t>((rows - 1) / threads + 1, 65535));
            AT_DISPATCH_FLOATING_TYPES(left.scalar_type(), "quaternion_cuda", [&] {
                const auto eps = effective_epsilon<scalar_t>(raw_epsilon);
                evaluate_cuda_rows<Op><<<blocks, threads, 0, stream>>>(
                    left.const_data_ptr<scalar_t>(),
                    right.defined() ? right.const_data_ptr<scalar_t>() : nullptr,
                    out.mutable_data_ptr<scalar_t>(), rows, eps);
            });
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
    });
}

}  // namespace
}  // namespace quaternion_native

TORCH_LIBRARY_IMPL(quaternion_ops, CUDA, m) {
    m.impl("evaluate", quaternion_native::evaluate_cuda);
}
