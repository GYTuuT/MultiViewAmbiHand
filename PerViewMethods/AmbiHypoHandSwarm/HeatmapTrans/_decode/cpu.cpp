#include "decode_common.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace perview_heatmap {
namespace {

// Per-worker buffers reused across maps. cell_values holds the raw values and
// is overwritten with residuals; sort_scratch is the sorting copy used for the
// median and MAD; the marginals are summed support profiles.
struct MapScratch {
    MapScratch(int64_t num_cells, int width, int height, int max_window)
        : cell_values(num_cells),
          sort_scratch(num_cells),
          x_marginal(std::min(width, max_window)),
          y_marginal(std::min(height, max_window)) {}

    std::vector<float> cell_values;
    std::vector<float> sort_scratch;
    std::vector<float> x_marginal;
    std::vector<float> y_marginal;
};

template <typename Scalar>
void decode_map(
    const Scalar* map_responses, int64_t row_stride, int64_t column_stride,
    const Geometry& geometry, EdgeMode mode, float* mean_px,
    float* covariance_px2, float* confidence, MapScratch& scratch
) {
    const int height = geometry.height;
    const int width = geometry.width;
    const int64_t num_cells = static_cast<int64_t>(height) * width;
    const int64_t median_rank = (num_cells - 1) / 2;
    auto& cell_values = scratch.cell_values;
    auto& sort_scratch = scratch.sort_scratch;

    // 1. Read the map and reject NaN responses.
    bool has_nan = false;
    for (int y_cell = 0; y_cell < height; ++y_cell) {
        for (int x_cell = 0; x_cell < width; ++x_cell) {
            const int64_t index = static_cast<int64_t>(y_cell) * width + x_cell;
            const float value = static_cast<float>(
                map_responses[y_cell * row_stride + x_cell * column_stride]
            );
            cell_values[index] = value;
            sort_scratch[index] = value;
            has_nan |= std::isnan(value);
        }
    }
    if (has_nan) {
        write_map_statistics(
            geometry, {}, {}, {}, {}, mean_px, covariance_px2, confidence
        );
        return;
    }

    // 2. Background is the lower median; noise is the scaled median absolute
    // deviation of the residuals. torch.median also returns the lower middle
    // value for an even number of cells, so rank (num_cells - 1) / 2 matches
    // the reference. A non-finite background cannot produce meaningful
    // residuals, so the peak stays unset and the outputs fall back to the grid
    // center.
    std::nth_element(
        sort_scratch.begin(), sort_scratch.begin() + median_rank,
        sort_scratch.end()
    );
    const float background = sort_scratch[median_rank];
    Peak peak{kNegativeInfinity, kInvalidCellIndex};
    if (std::isfinite(background)) {
        for (int64_t cell = 0; cell < num_cells; ++cell) {
            const float residual = cell_values[cell] - background;
            cell_values[cell] = residual;
            sort_scratch[cell] = fabsf(residual);
            if (residual > peak.residual) {
                peak = {residual, cell};
            }
        }
        std::nth_element(
            sort_scratch.begin(), sort_scratch.begin() + median_rank,
            sort_scratch.end()
        );
    }
    const float noise = kMedianAbsoluteDeviationScale * sort_scratch[median_rank];

    // 3. Accumulate first and second moments of residuals above the floor in
    // the support window.
    Moments moments{};
    EdgeRecovery x_recovery{}, y_recovery{};
    if (peak.residual > kPeakDetectionNoiseRatio * noise) {
        const int peak_x = peak.cell_index % width;
        const int peak_y = peak.cell_index / width;
        const SupportWindow support_window =
            make_support_window(peak_x, peak_y, geometry);
        const float floor = fmaxf(
            kMomentFloorNoiseRatio * noise, kPeakFloorRatio * peak.residual
        );
        const int right = support_window.left + support_window.width;
        const int bottom = support_window.top + support_window.height;
        for (int y_cell = support_window.top; y_cell < bottom; ++y_cell) {
            for (int x_cell = support_window.left; x_cell < right; ++x_cell) {
                const float value =
                    cell_values[static_cast<int64_t>(y_cell) * width + x_cell];
                if (value > floor) {
                    moments.add(
                        value, x_cell - peak_x, y_cell - peak_y, support_window
                    );
                }
            }
        }

        // 4. Recover each axis whose significant support reaches a border. The
        // marginal noise is the per-cell noise scaled by sqrt(number of summed
        // cells).
        if (moments.mass > kMinMass &&
            (moments.support_reaches_x_border ||
             moments.support_reaches_y_border)) {
            std::fill_n(scratch.x_marginal.begin(), support_window.width, 0.0f);
            std::fill_n(scratch.y_marginal.begin(), support_window.height, 0.0f);
            for (int y_cell = support_window.top; y_cell < bottom; ++y_cell) {
                for (int x_cell = support_window.left; x_cell < right; ++x_cell) {
                    const float value = cell_values[
                        static_cast<int64_t>(y_cell) * width + x_cell
                    ];
                    scratch.x_marginal[x_cell - support_window.left] += value;
                    scratch.y_marginal[y_cell - support_window.top] += value;
                }
            }
            if (moments.support_reaches_x_border) {
                x_recovery = recover_edge(
                    scratch.x_marginal.data(), support_window.width,
                    support_window.first_x_offset_cells,
                    noise * sqrtf(support_window.height), geometry, mode
                );
            }
            if (moments.support_reaches_y_border) {
                y_recovery = recover_edge(
                    scratch.y_marginal.data(), support_window.height,
                    support_window.first_y_offset_cells,
                    noise * sqrtf(support_window.width), geometry, mode
                );
            }
        }
    }

    // 5. Convert the resolved cell statistics to crop pixels.
    write_map_statistics(
        geometry, peak, moments, x_recovery, y_recovery, mean_px, covariance_px2,
        confidence
    );
}

template <typename Scalar>
void decode_maps(
    const at::Tensor& heatmaps, const Geometry& geometry, EdgeMode mode,
    float* means_px, float* covariances_px2, float* confidence
) {
    const auto joints = heatmaps.size(1);
    const int height = geometry.height;
    const int width = geometry.width;
    const int64_t num_cells = static_cast<int64_t>(height) * width;
    const int max_window = 2 * geometry.support_radius_cells + 1;
    const auto batch_stride = heatmaps.stride(0);
    const auto joint_stride = heatmaps.stride(1);
    const auto row_stride = heatmaps.stride(2);
    const auto column_stride = heatmaps.stride(3);
    const auto* batch_responses = heatmaps.const_data_ptr<Scalar>();

    at::parallel_for(
        0, heatmaps.size(0) * joints, 1, [&](int64_t begin, int64_t end) {
            MapScratch scratch(num_cells, width, height, max_window);
            for (int64_t map = begin; map < end; ++map) {
                const int64_t batch_index = map / joints;
                const int64_t joint_index = map % joints;
                const Scalar* map_responses =
                    batch_responses + batch_index * batch_stride +
                    joint_index * joint_stride;
                decode_map(
                    map_responses, row_stride, column_stride, geometry, mode,
                    means_px + 2 * map, covariances_px2 + 4 * map,
                    confidence + map, scratch
                );
            }
        }
    );
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_cpu(
    const at::Tensor& heatmaps, int64_t image_height, int64_t image_width,
    double sigma_cells, int64_t edge_mode
) {
    const auto batch = heatmaps.size(0);
    const auto joints = heatmaps.size(1);
    const auto geometry = make_geometry(
        heatmaps.size(2), heatmaps.size(3), image_height, image_width, sigma_cells
    );
    const auto options = heatmaps.options().dtype(at::kFloat);
    auto means = at::empty({batch, joints, 2}, options);
    auto covariances = at::empty({batch, joints, 2, 2}, options);
    auto confidence = at::empty({batch, joints}, options);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, heatmaps.scalar_type(), "decode_joint_heatmaps_cpu",
        [&] {
            decode_maps<scalar_t>(
                heatmaps, geometry, static_cast<EdgeMode>(edge_mode),
                means.data_ptr<float>(), covariances.data_ptr<float>(),
                confidence.data_ptr<float>()
            );
        }
    );
    return {means, covariances, confidence};
}

}
}

TORCH_LIBRARY(perview_heatmap_decode, module) {
    module.def(
        "decode(Tensor heatmaps, int image_height, int image_width, float sigma_cells, int edge_mode)"
        " -> (Tensor, Tensor, Tensor)"
    );
}

TORCH_LIBRARY_IMPL(perview_heatmap_decode, CPU, module) {
    module.impl("decode", &perview_heatmap::decode_cpu);
}
