#include "dispatch.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>

namespace rotation_native {
namespace {

constexpr int kCudaThreads = 256;
// Cap the launch at 65535 blocks. The grid-stride loop covers any remaining rows.
constexpr int64_t kMaxGridBlocks = 65535;

template <Operation Op, int Input, int Output, typename T>
__global__ void convert_rows_kernel(const T* input, T* output, int64_t count,
                                    Axes axes, T eps) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < count; row += step) {
        convert<Op>(input + row*Input, output + row*Output, axes, eps);
    }
}

template <Operation Op, int Input, int Output, typename T>
void launch_convert_rows(const T* input, T* output, int64_t count, Axes axes,
                         T eps, const c10::cuda::CUDAStream& stream) {
    const int blocks = static_cast<int>(
        std::min<int64_t>((count - 1) / kCudaThreads + 1, kMaxGridBlocks));
    convert_rows_kernel<Op, Input, Output><<<blocks, kCudaThreads, 0, stream>>>(
        input, output, count, axes, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

at::Tensor evaluate_cuda(std::string_view operation, const at::Tensor& input,
                         std::string_view order, double eps) {
    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    return dispatch(operation, input, order, eps,
        [stream]<Operation Op, int Input, int Output, typename T>(
            const T* data, T* result, int64_t count, Axes axes, T epsilon) {
            launch_convert_rows<Op, Input, Output>(
                data, result, count, axes, epsilon, stream);
        });
}

}  // namespace rotation_native

TORCH_LIBRARY_IMPL(rotation_conversions, CUDA, m) {
    m.impl("evaluate", rotation_native::evaluate_cuda);
}
