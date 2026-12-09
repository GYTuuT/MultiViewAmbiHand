#pragma once

#include <c10/macros/Macros.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace perview_heatmap {

// Decodes one response peak per heatmap grid into a crop-pixel mean, covariance
// and confidence. The kernels below follow
// HeatmapTrans/joint_heatmaps.py::_decode_heatmaps_reference; keep thresholds,
// fallback rules and unit conversions aligned with it.
//
// Cell coordinates map to crop pixels through the pitch:
//     x_px = x_cells * (image_width / width)
//     y_px = y_cells * (image_height / height)
// Profile offsets are in cells from the peak cell. Covariance outputs are in
// px^2; cell-space values use a _cells or _cells2 suffix where needed.

enum class EdgeMode : int64_t { Analytic = 0, Fit = 1 };

// Shared thresholds and scales. Names mirror the Python reference constants
// where one exists.
constexpr float kMinMass = 1e-8f;                 // minimum usable mass
constexpr float kPeakDetectionNoiseRatio = 5.0f;  // peak > 5 * noise
constexpr float kMomentFloorNoiseRatio = 3.0f;    // support floor: 3 * noise
constexpr float kPeakFloorRatio = 0.02f;          // 2% of the local peak
constexpr float kProfileFloorNoiseRatio = 2.5f;   // marginal floor: 2.5 * noise
constexpr float kPeakResponseThreshold = 0.1f;    // minimum confidence peak
constexpr float kCovarianceDiagonalPx2 = 1e-6f;   // diagonal jitter
constexpr float kMedianAbsoluteDeviationScale = 1.4826f;  // MAD to sigma
constexpr float kSupportSigmas = 3.0f;  // window radius and recovery bound
constexpr float kCurvaturePriorNoiseRatio = 4.0f;  // 4 * noise / profile peak
constexpr float kRecoveredVarianceMin = 0.25f;     // in sigma^2
constexpr float kRecoveredVarianceMax = 4.0f;      // in sigma^2
constexpr int64_t kInvalidCellIndex = -1;
constexpr float kNegativeInfinity = -INFINITY;

struct Geometry {
    int height, width;
    int support_radius_cells;  // floor(kSupportSigmas * sigma)
    float sigma_cells;
    float sigma_cells2;
    float confidence_reference_spread_cells;  // sqrt(2) * sigma
    float x_pitch_px, y_pitch_px;             // crop pixels per cell
    float x_pitch_px2, y_pitch_px2, xy_pitch_px2;
};

inline Geometry make_geometry(
    int height, int width, int64_t image_height, int64_t image_width, double sigma
) {
    const double pitch_x_px = static_cast<double>(image_width) / width;
    const double pitch_y_px = static_cast<double>(image_height) / height;
    return Geometry{
        .height = height,
        .width = width,
        .support_radius_cells = static_cast<int>(kSupportSigmas * sigma),
        .sigma_cells = static_cast<float>(sigma),
        .sigma_cells2 = static_cast<float>(sigma * sigma),
        .confidence_reference_spread_cells =
            static_cast<float>(std::sqrt(2.0) * sigma),
        .x_pitch_px = static_cast<float>(pitch_x_px),
        .y_pitch_px = static_cast<float>(pitch_y_px),
        .x_pitch_px2 = static_cast<float>(pitch_x_px * pitch_x_px),
        .y_pitch_px2 = static_cast<float>(pitch_y_px * pitch_y_px),
        .xy_pitch_px2 = static_cast<float>(pitch_x_px * pitch_y_px),
    };
}

// Support window around a peak, clipped to the grid, plus the distances needed
// to detect and recover a Gaussian truncated by a grid border.
struct SupportWindow {
    int left, top;                // first cell of the window in grid coordinates
    int width, height;            // window extent in cells
    int first_x_offset_cells;     // left - peak_x
    int first_y_offset_cells;     // top - peak_y
    int x_border_distance_cells;  // min(peak_x, width - 1 - peak_x)
    int y_border_distance_cells;
};

C10_HOST_DEVICE inline SupportWindow make_support_window(
    int peak_x, int peak_y, const Geometry& geometry
) {
    const int radius = geometry.support_radius_cells;
    const int left = std::max(peak_x - radius, 0);
    const int top = std::max(peak_y - radius, 0);
    const int right = std::min(peak_x + radius, geometry.width - 1);
    const int bottom = std::min(peak_y + radius, geometry.height - 1);
    return SupportWindow{
        .left = left,
        .top = top,
        .width = right - left + 1,
        .height = bottom - top + 1,
        .first_x_offset_cells = left - peak_x,
        .first_y_offset_cells = top - peak_y,
        .x_border_distance_cells =
            std::min(peak_x, geometry.width - 1 - peak_x),
        .y_border_distance_cells =
            std::min(peak_y, geometry.height - 1 - peak_y),
    };
}

// Background-subtracted response at one cell. SelectPeak prefers the larger
// residual and keeps the smaller cell index on ties. A NaN residual wins the
// comparison, so a NaN map stays NaN through the block reduction.
struct Peak {
    float residual;
    int64_t cell_index;  // row-major cell index, kInvalidCellIndex when unset
};

struct SelectPeak {
    C10_HOST_DEVICE Peak operator()(Peak left, Peak right) const {
        if (right.residual != right.residual) {
            return right;
        }
        return right.residual > left.residual ||
                       (right.residual == left.residual &&
                        right.cell_index < left.cell_index)
                   ? right
                   : left;
    }
};

// First and second moments of support cells, measured relative to the peak
// cell. Second moments are raw, not centered:
//     variance = sum_xx / mass - mean_x^2
//
// A border flag means significant support extends at least as far as the
// nearest border on either side. Like `x_clipped` in the Python reference, this
// is a conservative test: support reaching the far side by the same distance
// also sets the flag.
struct Moments {
    float mass, sum_x, sum_y, sum_xx, sum_xy, sum_yy;
    int support_reaches_x_border, support_reaches_y_border;

    C10_HOST_DEVICE void add(
        float value, int dx, int dy, const SupportWindow& support_window
    ) {
        const float weighted_x = value * dx;
        const float weighted_y = value * dy;
        mass += value;
        sum_x += weighted_x;
        sum_y += weighted_y;
        sum_xx += weighted_x * dx;
        sum_xy += weighted_x * dy;
        sum_yy += weighted_y * dy;
        support_reaches_x_border |=
            dx >= support_window.x_border_distance_cells ||
            dx <= -support_window.x_border_distance_cells;
        support_reaches_y_border |=
            dy >= support_window.y_border_distance_cells ||
            dy <= -support_window.y_border_distance_cells;
    }
};

// Recovered statistics for one axis whose visible Gaussian support reaches a
// grid border. shift_cells is relative to the peak cell, variance_cells2 is in
// cells^2, and usable == false means the caller keeps the visible moments.
struct EdgeRecovery {
    float shift_cells;
    float variance_cells2;
    bool usable;
};

// Solves a 3x3 linear system stored as [A | b] with partial pivoting. Returns
// false when a pivot is exactly zero.
C10_HOST_DEVICE inline bool solve_3x3(
    float (&normal_equations)[3][4], float (&solution)[3]
) {
    for (int column = 0; column < 3; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 3; ++row) {
            if (fabsf(normal_equations[row][column]) >
                fabsf(normal_equations[pivot][column])) {
                pivot = row;
            }
        }
        if (normal_equations[pivot][column] == 0) {
            return false;
        }
        for (int entry = column; entry < 4; ++entry) {
            const float saved = normal_equations[column][entry];
            normal_equations[column][entry] = normal_equations[pivot][entry];
            normal_equations[pivot][entry] = saved;
        }
        for (int row = column + 1; row < 3; ++row) {
            const float factor =
                normal_equations[row][column] / normal_equations[column][column];
            for (int entry = column + 1; entry < 4; ++entry) {
                normal_equations[row][entry] -=
                    factor * normal_equations[column][entry];
            }
        }
    }
    for (int row = 2; row >= 0; --row) {
        float target = normal_equations[row][3];
        for (int column = row + 1; column < 3; ++column) {
            target -= normal_equations[row][column] * solution[column];
        }
        solution[row] = target / normal_equations[row][row];
    }
    return true;
}

// Fits log(I / I_peak) = a + b*p + c*p^2 by weighted least squares, where p is
// the cell offset divided by the nominal sigma and the weight is
// (I / I_peak)^2. In these normalized coordinates, variance = -0.5/c and
// offset = b*variance. The curvature prior favors c = -0.5, which corresponds
// to the nominal Gaussian width. Returns the offset in cells, the variance in
// cells^2, and whether the fit is usable.
C10_HOST_DEVICE inline EdgeRecovery fit_marginal(
    const float* profile, int length, int first_offset_cells, float profile_noise,
    float profile_peak, float floor, const Geometry& geometry
) {
    float normal_equations[3][4] = {};
    int cells_above_floor = 0;
    for (int cell = 0; cell < length; ++cell) {
        if (profile[cell] <= floor) {
            continue;
        }
        ++cells_above_floor;
        const float relative_strength =
            fmaxf(profile[cell] / profile_peak, kMinMass);
        const float weight = relative_strength * relative_strength;
        const float position = (first_offset_cells + cell) / geometry.sigma_cells;
        const float basis[4] = {
            1.0f, position, position * position, logf(relative_strength),
        };
        for (int row = 0; row < 3; ++row) {
            const float weighted = weight * basis[row];
            for (int column = 0; column < 4; ++column) {
                normal_equations[row][column] = fmaf(
                    weighted, basis[column], normal_equations[row][column]
                );
            }
        }
    }
    const float relative_noise =
        kCurvaturePriorNoiseRatio * profile_noise / profile_peak;
    const float curvature_prior_weight = relative_noise * relative_noise;
    normal_equations[2][2] += curvature_prior_weight;
    normal_equations[2][3] -= 0.5f * curvature_prior_weight;
    float solution[3];
    if (cells_above_floor < 3 || !solve_3x3(normal_equations, solution)) {
        return {};
    }
    const float variance = -0.5f / solution[2];
    const float offset = solution[1] * variance;
    return {
        offset * geometry.sigma_cells,
        variance * geometry.sigma_cells2,
        variance >= kRecoveredVarianceMin && variance <= kRecoveredVarianceMax &&
            fabsf(offset) <= kSupportSigmas,
    };
}

// Recovers the mean of a fixed-width Gaussian from a visible marginal profile.
// Window ends receive half weight (trapezoidal integration). For a Gaussian the
// visible first moment is
//     m_visible = mu * mass + sigma^2 * (f_first - f_last)
// so
//     mu = (m_visible - sigma^2 * (f_first - f_last)) / mass.
// Returns the shift relative to the peak in cells and a fixed variance.
C10_HOST_DEVICE inline EdgeRecovery compensate_marginal(
    const float* profile, int length, int first_offset_cells, float floor,
    const Geometry& geometry
) {
    float mass = 0.0f;
    float first_moment_cells = 0.0f;
    int cells_above_floor = 0;
    for (int cell = 0; cell < length; ++cell) {
        cells_above_floor += profile[cell] > floor;
        const float weight = (cell == 0 || cell == length - 1) ? 0.5f : 1.0f;
        const float weighted_response = weight * profile[cell];
        mass += weighted_response;
        first_moment_cells += weighted_response * (first_offset_cells + cell);
    }
    if (cells_above_floor < 3 || mass <= kMinMass) {
        return {};
    }
    const float boundary_density = profile[0] - profile[length - 1];
    const float shift =
        (first_moment_cells - geometry.sigma_cells2 * boundary_density) / mass;
    return {
        shift,
        geometry.sigma_cells2,
        fabsf(shift) <= kSupportSigmas * geometry.sigma_cells,
    };
}

// Selects the edge recovery strategy for one marginal profile. profile_noise is
// the per-cell noise multiplied by sqrt(number of summed cells); the caller
// scales it before calling.
C10_HOST_DEVICE inline EdgeRecovery recover_edge(
    const float* profile, int length, int first_offset_cells, float profile_noise,
    const Geometry& geometry, EdgeMode mode
) {
    float profile_peak = kMinMass;
    for (int cell = 0; cell < length; ++cell) {
        profile_peak = fmaxf(profile_peak, profile[cell]);
    }
    const float floor = fmaxf(
        kPeakFloorRatio * profile_peak, kProfileFloorNoiseRatio * profile_noise
    );
    if (mode == EdgeMode::Analytic) {
        return compensate_marginal(
            profile, length, first_offset_cells, floor, geometry
        );
    }
    return fit_marginal(
        profile, length, first_offset_cells, profile_noise, profile_peak, floor,
        geometry
    );
}

// Ratio of the smaller spread to the larger one, in [0, 1].
C10_HOST_DEVICE inline float spread_similarity(
    float spread_cells, float reference_spread_cells
) {
    return fminf(spread_cells, reference_spread_cells) /
           fmaxf(spread_cells, reference_spread_cells);
}

// Writes one map's decoded statistics in crop pixels. mean_px is (x, y),
// covariance_px2 is a row-major 2x2 matrix, and confidence is a single score.
// When the map has no support, the mean falls back to the grid center and the
// variance to sigma^2. A recovered axis replaces the visible moments; the xy
// covariance is only kept when neither axis was recovered. peak is read only
// when moments.mass > kMinMass.
C10_HOST_DEVICE inline void write_map_statistics(
    const Geometry& geometry, Peak peak, Moments moments,
    EdgeRecovery x_recovery, EdgeRecovery y_recovery, float* mean_px,
    float* covariance_px2, float* confidence
) {
    float x_cells = 0.5f * (geometry.width - 1);
    float y_cells = 0.5f * (geometry.height - 1);
    float var_x_cells2 = geometry.sigma_cells2;
    float var_y_cells2 = geometry.sigma_cells2;
    float cov_xy_cells2 = 0.0f;
    float score = 0.0f;
    if (moments.mass > kMinMass) {
        const float mean_dx = moments.sum_x / moments.mass;
        const float mean_dy = moments.sum_y / moments.mass;
        x_cells = peak.cell_index % geometry.width +
                  (x_recovery.usable ? x_recovery.shift_cells : mean_dx);
        y_cells = peak.cell_index / geometry.width +
                  (y_recovery.usable ? y_recovery.shift_cells : mean_dy);
        var_x_cells2 =
            x_recovery.usable
                ? x_recovery.variance_cells2
                : fmaxf(0.0f, moments.sum_xx / moments.mass - mean_dx * mean_dx);
        var_y_cells2 =
            y_recovery.usable
                ? y_recovery.variance_cells2
                : fmaxf(0.0f, moments.sum_yy / moments.mass - mean_dy * mean_dy);
        if (!x_recovery.usable && !y_recovery.usable) {
            cov_xy_cells2 = moments.sum_xy / moments.mass - mean_dx * mean_dy;
        }
        if (peak.residual > kPeakResponseThreshold &&
            (!moments.support_reaches_x_border || x_recovery.usable) &&
            (!moments.support_reaches_y_border || y_recovery.usable)) {
            const float spread_cells = sqrtf(var_x_cells2 + var_y_cells2);
            score = spread_similarity(
                spread_cells, geometry.confidence_reference_spread_cells
            );
        }
    }
    mean_px[0] = x_cells * geometry.x_pitch_px;
    mean_px[1] = y_cells * geometry.y_pitch_px;
    covariance_px2[0] =
        var_x_cells2 * geometry.x_pitch_px2 + kCovarianceDiagonalPx2;
    covariance_px2[1] = cov_xy_cells2 * geometry.xy_pitch_px2;
    covariance_px2[2] = covariance_px2[1];
    covariance_px2[3] =
        var_y_cells2 * geometry.y_pitch_px2 + kCovarianceDiagonalPx2;
    confidence[0] = score;
}

}
