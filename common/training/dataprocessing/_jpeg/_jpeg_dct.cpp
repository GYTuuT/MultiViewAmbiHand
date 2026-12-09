#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <utility>

extern "C" bool jpeg_dct_supported() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

#pragma GCC push_options
#pragma GCC target("avx2,fma")

namespace {
using Block = __m256[8];
constexpr auto indices = std::make_index_sequence<8>{};

// Transpose in registers so the same transform can process both image axes.
inline void transpose(Block& rows) {
    const __m256 pairs[8] = {
        _mm256_unpacklo_ps(rows[0], rows[1]), _mm256_unpackhi_ps(rows[0], rows[1]),
        _mm256_unpacklo_ps(rows[2], rows[3]), _mm256_unpackhi_ps(rows[2], rows[3]),
        _mm256_unpacklo_ps(rows[4], rows[5]), _mm256_unpackhi_ps(rows[4], rows[5]),
        _mm256_unpacklo_ps(rows[6], rows[7]), _mm256_unpackhi_ps(rows[6], rows[7]),
    };
    const __m256 groups[8] = {
        _mm256_shuffle_ps(pairs[0], pairs[2], 0x44),
        _mm256_shuffle_ps(pairs[0], pairs[2], 0xee),
        _mm256_shuffle_ps(pairs[1], pairs[3], 0x44),
        _mm256_shuffle_ps(pairs[1], pairs[3], 0xee),
        _mm256_shuffle_ps(pairs[4], pairs[6], 0x44),
        _mm256_shuffle_ps(pairs[4], pairs[6], 0xee),
        _mm256_shuffle_ps(pairs[5], pairs[7], 0x44),
        _mm256_shuffle_ps(pairs[5], pairs[7], 0xee),
    };
    for (int i = 0; i < 4; ++i) {
        rows[i] = _mm256_permute2f128_ps(groups[i], groups[i + 4], 0x20);
        rows[i + 4] = _mm256_permute2f128_ps(groups[i], groups[i + 4], 0x31);
    }
}

template <bool inverse, std::size_t frequency, std::size_t... Inputs>
inline __m256 transform_row(const Block& rows, const float* basis,
                            std::index_sequence<Inputs...>) {
    __m256 sum = _mm256_setzero_ps();
    ((sum = _mm256_fmadd_ps(
          rows[Inputs],
          _mm256_set1_ps(basis[inverse ? 8 * Inputs + frequency : 8 * frequency + Inputs]),
          sum)), ...);
    return sum;
}

template <bool inverse, std::size_t... Rows>
inline void transform(Block& block, const float* basis, std::index_sequence<Rows...>) {
    const Block transformed = {transform_row<inverse, Rows>(block, basis, indices)...};
    ((block[Rows] = transformed[Rows]), ...);
}
}  // namespace

// Planes are contiguous and padded to multiples of eight by the RGB adapter.
// The quantization table is transposed to match the frequency block in registers.
extern "C" void jpeg_reconstruct_plane(const std::uint8_t* source,
                                       std::uint8_t* destination,
                                       int height, int width, const float* basis,
                                       const float* steps, const float* inverse_steps) {
    const auto midpoint = _mm256_set1_ps(128.0f);
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            Block block;
            for (int row = 0; row < 8; ++row) {
                const auto* pixels = source + (y + row) * width + x;
                const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pixels));
                block[row] = _mm256_sub_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)), midpoint);
            }
            transform<false>(block, basis, indices);
            transpose(block);
            transform<false>(block, basis, indices);
            for (int row = 0; row < 8; ++row) {
                const auto scaled = _mm256_mul_ps(block[row], _mm256_loadu_ps(inverse_steps + 8 * row));
                const auto bins = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                block[row] = _mm256_mul_ps(bins, _mm256_loadu_ps(steps + 8 * row));
            }
            transform<true>(block, basis, indices);
            transpose(block);
            transform<true>(block, basis, indices);
            for (int row = 0; row < 8; ++row) {
                const auto rounded = _mm256_cvtps_epi32(_mm256_add_ps(block[row], midpoint));
                const auto words = _mm_packs_epi32(
                    _mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1));
                auto* pixels = destination + (y + row) * width + x;
                _mm_storel_epi64(reinterpret_cast<__m128i*>(pixels), _mm_packus_epi16(words, words));
            }
        }
    }
}

#pragma GCC pop_options
