#include "fixed/gaussian.h"
#include "fused/one_euro.h"
#include "fused/trajectory.h"
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

// CUDA launch and CUDA registration for the fused operators. One thread owns one
// track because every filter is sequential in time; frames are never
// parallelized within a track.
namespace filtering {

template <typename S, bool Rotation>
__global__ void one_euro_kernel(fixed::OneEuroPointers<S> input) {
    auto track = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (track < input.tracks) {
        input.template run<Rotation>(track);
    }
}

std::tuple<Tensor, Tensor> one_euro_fused_cuda(
    const Tensor& measurements, const Tensor& intervals, const OptionalTensor& previous,
    const OptionalTensor& derivative, double cutoff, double beta, double derivative_cutoff
) {
    const c10::cuda::CUDAGuard guard(measurements.device());
    OneEuroInputs inputs(measurements, intervals, previous, derivative);
    auto tracks = measurements.size(1);
    if (!tracks) {
        return {inputs.output, inputs.velocity};
    }
    auto stream = c10::cuda::getCurrentCUDAStream(measurements.get_device());
    constexpr int threads = 64;
    auto blocks = (tracks + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(measurements.scalar_type(), "filtering_one_euro_cuda", [&] {
        auto input = inputs.pointers<scalar_t>(cutoff, beta, derivative_cutoff);
        if (measurements.size(-1) == 4) {
            one_euro_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(input);
        } else {
            one_euro_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(input);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {inputs.output, inputs.velocity};
}

template <typename Scalar, bool Rotation>
__global__ void kalman_step_kernel(fixed::KalmanStepPointers<Scalar> input, int64_t tracks) {
    auto track = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (track < tracks) {
        if constexpr (Rotation) {
            input.run_rotation(track);
        } else {
            input.run_position(track);
        }
    }
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> kalman_step_cuda(
    const Tensor& state, const Tensor& covariance, const OptionalTensor& observed,
    const OptionalTensor& noise, const Tensor& velocity, const Tensor& acceleration,
    double dt, bool rotation
) {
    const c10::cuda::CUDAGuard guard(state.device());
    StepInputs inputs(state, covariance, observed, noise, velocity, acceleration, rotation);
    auto tracks = state.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream(state.get_device());
    constexpr int threads = 32;
    auto blocks = (tracks + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "filtering_kalman_step_cuda", [&] {
        auto input = inputs.pointers<scalar_t>(dt);
        if (rotation) {
            kalman_step_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(input, tracks);
        } else {
            kalman_step_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(input, tracks);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {inputs.next, inputs.posterior, inputs.predicted, inputs.prior, inputs.link, inputs.status};
}

// One thread per track. `workspace` is a byte buffer of
// frames * tracks * sizeof(frame); each track owns a contiguous frames slice and
// the buffer is allocated only when smoothing.
template <typename Scalar, bool Rotation>
__global__ void kalman_kernel(fixed::Trajectory<Scalar> input, void* workspace, int* status) {
    auto track = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (track < input.tracks) {
        if constexpr (Rotation) {
            auto history = workspace ? static_cast<fixed::RotationFrame<Scalar>*>(workspace) +
                                       track * input.frames : nullptr;
            status[track] = static_cast<int>(fixed::rotation_track(input, track, history));
        } else {
            auto history = workspace ? static_cast<fixed::PositionFrame<Scalar>*>(workspace) +
                                       track * input.frames : nullptr;
            status[track] = static_cast<int>(fixed::position_track(input, track, history));
        }
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> kalman_fused_cuda(
    const at::Tensor& measurements, const at::Tensor& seconds, const at::Tensor& steps,
    const at::Tensor& noise, const at::Tensor& velocity, const at::Tensor& acceleration,
    double initial_velocity, double initial_acceleration, bool smooth, bool rotation
) {
    const c10::cuda::CUDAGuard guard(measurements.device());
    TrajectoryInputs inputs(measurements, seconds, steps, noise, velocity, acceleration, rotation);
    auto tracks = measurements.size(1);
    if (!tracks || !measurements.size(0)) {
        return {inputs.output, inputs.variance, inputs.status};
    }
    auto stream = c10::cuda::getCurrentCUDAStream(measurements.get_device());
    constexpr int threads = 32;
    auto blocks = (tracks + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(measurements.scalar_type(), "filtering_kalman_cuda", [&] {
        auto input = inputs.pointers<scalar_t>(initial_velocity, initial_acceleration);
        auto frame_bytes = rotation ? sizeof(fixed::RotationFrame<scalar_t>)
                                    : sizeof(fixed::PositionFrame<scalar_t>);
        auto history = smooth ? at::empty(
            {input.frames, tracks, static_cast<int64_t>(frame_bytes)},
            measurements.options().dtype(at::kByte)
        ) : at::Tensor();
        auto workspace = smooth ? history.mutable_data_ptr() : nullptr;
        auto status = inputs.status.mutable_data_ptr<int>();
        if (rotation) {
            kalman_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(input, workspace, status);
        } else {
            kalman_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(input, workspace, status);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {inputs.output, inputs.variance, inputs.status};
}

// One thread per (output row, track). `bounds + 2 * row` selects the precomputed
// window; the output pitch is the component count.
template <typename Scalar, bool Rotation>
__global__ void gaussian_kernel(const Scalar* values, const double* seconds, const int64_t* bounds,
                                Scalar* output, int64_t tracks, int64_t count, int64_t offset,
                                double sigma, double uniform_step) {
    auto index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        auto row = index / tracks;
        fixed::gaussian_window<Scalar, Rotation>(
            values, seconds, bounds + 2 * row, output + index * (Rotation ? 4 : 3),
            tracks, index % tracks, offset + row, sigma, uniform_step
        );
    }
}

at::Tensor gaussian_windows_cuda(const at::Tensor& values, const at::Tensor& clock,
                                 const at::Tensor& bounds, double sigma, double uniform_step,
                                 int64_t offset, bool rotation) {
    const c10::cuda::CUDAGuard guard(values.device());
    auto contiguous = values.contiguous();
    auto tracks = values.size(1);
    auto count = bounds.size(0) * tracks;
    auto output = at::empty({bounds.size(0), tracks, values.size(2)}, values.options());
    if (!count) {
        return output;
    }
    auto stream = c10::cuda::getCurrentCUDAStream(values.get_device());
    constexpr int threads = 128;
    auto blocks = (count + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "filtering_gaussian_cuda", [&] {
        auto samples = contiguous.const_data_ptr<scalar_t>();
        auto times = clock.const_data_ptr<double>();
        auto ranges = bounds.const_data_ptr<int64_t>();
        auto result = output.mutable_data_ptr<scalar_t>();
        if (rotation) {
            gaussian_kernel<scalar_t, true><<<blocks, threads, 0, stream>>>(
                samples, times, ranges, result, tracks, count, offset, sigma, uniform_step
            );
        } else {
            gaussian_kernel<scalar_t, false><<<blocks, threads, 0, stream>>>(
                samples, times, ranges, result, tracks, count, offset, sigma, uniform_step
            );
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

}  // namespace filtering

TORCH_LIBRARY_IMPL(temporal_filtering, CUDA, library) {
    library.impl("one_euro_fused", TORCH_FN(filtering::one_euro_fused_cuda));
    library.impl("gaussian_windows", TORCH_FN(filtering::gaussian_windows_cuda));
    library.impl("kalman_fused", TORCH_FN(filtering::kalman_fused_cuda));
    library.impl("kalman_step_fused", TORCH_FN(filtering::kalman_step_cuda));
}
