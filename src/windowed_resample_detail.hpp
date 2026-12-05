#pragma once
#include <cstddef>
#include <cstdint>

namespace slimcv::detail {

constexpr int kPrecisionBits = 22;
constexpr std::int64_t kFixedOne = std::int64_t{1} << kPrecisionBits;
constexpr std::int64_t kHalf = kFixedOne / 2;

inline std::uint8_t resample_clip_u8(std::int64_t biased_sum) {
    if (biased_sum <= 0) return 0;
    const auto value = biased_sum >> kPrecisionBits;
    return value >= 255 ? 255 : static_cast<std::uint8_t>(value);
}

#ifdef SLIMCV_AVX2
std::uint8_t resample_horiz_u8_avx2(const std::uint8_t* src, std::size_t stride,
                                   const std::int32_t* weights, std::size_t taps);
std::size_t resample_vert_u8_avx2(const std::uint8_t* src, std::uint8_t* dst,
                                 std::size_t width, const std::int32_t* weights,
                                 std::size_t taps);
std::size_t resample_vert_f32_avx2(const float* src, float* dst, std::size_t width,
                                  const float* weights, std::size_t taps);
#endif

}  // namespace slimcv::detail
