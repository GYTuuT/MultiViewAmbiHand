#include "decode_common.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>
#include <torch/library.h>

#include <tuple>
#include <type_traits>

namespace perview_heatmap {
namespace {

constexpr int kThreads = 128;
// Must match the CUDA input limits in _decode/__init__.py: each side <= 128
// and height * width <= 8192. gaussian_sigma_cells() gives
// max(1.0, 0.04 * max(height, width)), so the 128-cell side limit produces the
// largest support radius. Keep these relations in sync with the loader.
constexpr int kMaxSide = 128;
constexpr float kSigmaFraction = 0.04f;
constexpr int kMaxRadius =
    static_cast<int>(kSupportSigmas * kSigmaFraction * kMaxSide);
constexpr int kMaxWindow = 2 * kMaxRadius + 1;
constexpr int kMaxCellsPerMap = 8192;
static_assert(kMaxWindow <= 32, "one warp handles one marginal profile");
static_assert(
    kMaxCellsPerMap <= 64 * kThreads, "Items=64 must cover the cell limit"
);

struct CombineMoments {
    __device__ Moments operator()(Moments left, Moments right) const {
        return {
            left.mass + right.mass,
            left.sum_x + right.sum_x,
            left.sum_y + right.sum_y,
            left.sum_xx + right.sum_xx,
            left.sum_xy + right.sum_xy,
            left.sum_yy + right.sum_yy,
            left.support_reaches_x_border | right.support_reaches_x_border,
            left.support_reaches_y_border | right.support_reaches_y_border,
        };
    }
};

template <int Items, typename Scalar>
__global__ void decode_kernel(
    const Scalar* batch_responses, int joints, int64_t batch_stride,
    int64_t joint_stride, int64_t row_stride, int64_t column_stride,
    Geometry geometry, EdgeMode mode, float* means_px, float* covariances_px2,
    float* confidence
) {
    using Sort = cub::BlockRadixSort<float, kThreads, Items>;
    using PeakReduce = cub::BlockReduce<Peak, kThreads>;
    using MomentReduce = cub::BlockReduce<Moments, kThreads>;
    // The three collectives run in separate stages, so their temporary storage
    // can share one buffer.
    __shared__ union {
        typename Sort::TempStorage sort;
        typename PeakReduce::TempStorage peak;
        typename MomentReduce::TempStorage moments;
    } shared_storage;
    __shared__ float background;
    __shared__ float noise;
    __shared__ float window_residuals[kMaxWindow * kMaxWindow];
    __shared__ Peak block_peak;
    __shared__ Moments block_moments;
    __shared__ float marginal_profiles[2][kMaxWindow];
    __shared__ EdgeRecovery axis_recoveries[2];

    const int map_index = blockIdx.x;
    const int lane = threadIdx.x;
    const int height = geometry.height;
    const int width = geometry.width;
    const int num_cells = height * width;
    const Scalar* map_responses =
        batch_responses + (map_index / joints) * batch_stride +
        (map_index % joints) * joint_stride;
    const bool dense_spatial = column_stride == 1 && row_stride == width;
    const auto read_cell = [&](int index) {
        const int64_t offset = dense_spatial
                                   ? index
                                   : index / width * row_stride +
                                         index % width * column_stride;
        return static_cast<float>(map_responses[offset]);
    };

    // 1. Load the map, sort all cells and read the background median.
    // BlockRadixSort keeps a blocked arrangement: after sorting, thread t owns
    // global ranks t*Items .. t*Items+Items-1, so the median is element
    // median_rank % Items on lane median_rank / Items. Padding is +inf so it
    // sorts after the real cells.
    float cell_values[Items], sort_keys[Items];
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int index = item * kThreads + lane;
        cell_values[item] = index < num_cells ? read_cell(index) : CUDART_INF_F;
        sort_keys[item] = cell_values[item];
    }
    const int median_rank = (num_cells - 1) / 2;
    Sort(shared_storage.sort).Sort(sort_keys);
    if (lane == median_rank / Items) {
        background = sort_keys[median_rank % Items];
    }
    __syncthreads();

    // 2. Find the peak residual and store absolute residuals in sort_keys.
    Peak local_peak{kNegativeInfinity, kInvalidCellIndex};
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int index = item * kThreads + lane;
        const float residual = cell_values[item] - background;
        sort_keys[item] = fabsf(residual);
        if (index < num_cells) {
            local_peak = SelectPeak{}(local_peak, {residual, index});
        }
    }
    const Peak best =
        PeakReduce(shared_storage.peak).Reduce(local_peak, SelectPeak{});
    if (lane == 0) {
        block_peak = best;
    }
    __syncthreads();

    // 3. Sort absolute residuals and read the scaled median absolute deviation.
    Sort(shared_storage.sort).Sort(sort_keys);
    if (lane == median_rank / Items) {
        noise = kMedianAbsoluteDeviationScale * sort_keys[median_rank % Items];
    }
    __syncthreads();

    // 4. Accumulate moments of residuals above the floor in the support
    // window. support_window is set whenever block_moments has support.
    SupportWindow support_window{};
    Moments thread_moments{};
    if (block_peak.residual > kPeakDetectionNoiseRatio * noise) {
        const int peak_x = block_peak.cell_index % width;
        const int peak_y = block_peak.cell_index / width;
        support_window = make_support_window(peak_x, peak_y, geometry);
        const int window_cells = support_window.width * support_window.height;
        const float floor = fmaxf(
            kMomentFloorNoiseRatio * noise, kPeakFloorRatio * block_peak.residual
        );
        for (int cell = lane; cell < window_cells; cell += kThreads) {
            const int x_cell = support_window.left + cell % support_window.width;
            const int y_cell = support_window.top + cell / support_window.width;
            const float residual = read_cell(y_cell * width + x_cell) - background;
            window_residuals[cell] = residual;
            if (residual > floor) {
                thread_moments.add(
                    residual, x_cell - peak_x, y_cell - peak_y, support_window
                );
            }
        }
    }
    const Moments combined = MomentReduce(shared_storage.moments).Reduce(
        thread_moments, CombineMoments{}
    );
    if (lane == 0) {
        block_moments = combined;
    }
    __syncthreads();

    // 5. Build both marginals and recover clipped axes. Two warps work in
    // parallel, each covering at most 32 cells (asserted above); one lane per
    // axis then runs the serial recovery.
    const bool has_support = block_moments.mass > kMinMass;
    if (has_support &&
        (block_moments.support_reaches_x_border ||
         block_moments.support_reaches_y_border)) {
        const int warp = lane / 32;
        const int lane_in_warp = lane % 32;
        if (warp == 0 && block_moments.support_reaches_x_border &&
            lane_in_warp < support_window.width) {
            float sum = 0.0f;
            for (int row = 0; row < support_window.height; ++row) {
                sum +=
                    window_residuals[row * support_window.width + lane_in_warp];
            }
            marginal_profiles[0][lane_in_warp] = sum;
        }
        if (warp == 1 && block_moments.support_reaches_y_border &&
            lane_in_warp < support_window.height) {
            float sum = 0.0f;
            for (int column = 0; column < support_window.width; ++column) {
                sum += window_residuals[
                    lane_in_warp * support_window.width + column
                ];
            }
            marginal_profiles[1][lane_in_warp] = sum;
        }
        __syncthreads();
        if (lane == 0 && block_moments.support_reaches_x_border) {
            axis_recoveries[0] = recover_edge(
                marginal_profiles[0], support_window.width,
                support_window.first_x_offset_cells,
                noise * sqrtf(support_window.height), geometry, mode
            );
        }
        if (lane == 32 && block_moments.support_reaches_y_border) {
            axis_recoveries[1] = recover_edge(
                marginal_profiles[1], support_window.height,
                support_window.first_y_offset_cells,
                noise * sqrtf(support_window.width), geometry, mode
            );
        }
        __syncthreads();
    }

    // 6. Convert the resolved cell statistics to crop pixels.
    if (lane == 0) {
        const int64_t output_map_index = map_index;
        const auto x_recovery =
            has_support && block_moments.support_reaches_x_border
                ? axis_recoveries[0]
                : EdgeRecovery{};
        const auto y_recovery =
            has_support && block_moments.support_reaches_y_border
                ? axis_recoveries[1]
                : EdgeRecovery{};
        write_map_statistics(
            geometry, block_peak, block_moments, x_recovery, y_recovery,
            means_px + 2 * output_map_index,
            covariances_px2 + 4 * output_map_index,
            confidence + output_map_index
        );
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_cuda(
    const at::Tensor& heatmaps, int64_t image_height, int64_t image_width,
    double sigma_cells, int64_t edge_mode
) {
    const auto batch = heatmaps.size(0);
    const auto joints = heatmaps.size(1);
    const auto height = heatmaps.size(2);
    const auto width = heatmaps.size(3);
    const auto cells = height * width;
    const c10::cuda::CUDAGuard guard(heatmaps.device());
    const auto options = heatmaps.options().dtype(at::kFloat);
    auto means = at::empty({batch, joints, 2}, options);
    auto covariances = at::empty({batch, joints, 2, 2}, options);
    auto confidence = at::empty({batch, joints}, options);
    if (batch * joints != 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream();
        const auto geometry = make_geometry(
            height, width, image_height, image_width, sigma_cells
        );
        const auto mode = static_cast<EdgeMode>(edge_mode);
        const auto launch_kernel = [&](auto scalar, auto items) {
            using Scalar = decltype(scalar);
            decode_kernel<decltype(items)::value>
                <<<batch * joints, kThreads, 0, stream>>>(
                    heatmaps.const_data_ptr<Scalar>(), joints,
                    heatmaps.stride(0), heatmaps.stride(1), heatmaps.stride(2),
                    heatmaps.stride(3), geometry, mode,
                    means.data_ptr<float>(), covariances.data_ptr<float>(),
                    confidence.data_ptr<float>()
                );
        };
        // Items is a compile-time template parameter. The thresholds are
        // Items * kThreads; the loader caps height * width at 8192, which is
        // the 64-item instantiation.
        const auto dispatch_items = [&](auto scalar) {
            if (cells <= 8 * kThreads) {
                launch_kernel(scalar, std::integral_constant<int, 8>{});
            } else if (cells <= 16 * kThreads) {
                launch_kernel(scalar, std::integral_constant<int, 16>{});
            } else if (cells <= 24 * kThreads) {
                launch_kernel(scalar, std::integral_constant<int, 24>{});
            } else if (cells <= 32 * kThreads) {
                launch_kernel(scalar, std::integral_constant<int, 32>{});
            } else {
                launch_kernel(scalar, std::integral_constant<int, 64>{});
            }
        };
        // The loader admits float32, bfloat16 and float16 only.
        const auto dtype = heatmaps.scalar_type();
        if (dtype == at::kFloat) {
            dispatch_items(float{});
        } else if (dtype == at::kBFloat16) {
            dispatch_items(at::BFloat16{});
        } else {
            dispatch_items(at::Half{});
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {means, covariances, confidence};
}

}
}

TORCH_LIBRARY_IMPL(perview_heatmap_decode, CUDA, module) {
    module.impl("decode", &perview_heatmap::decode_cuda);
}
