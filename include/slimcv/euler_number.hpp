#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace slimcv::detail {
struct PositiveRows;

// Native C binary storage, already padded with one zero pixel on every side.
// Binary conversion and padding precede Python connectivity callbacks.
struct EulerInput {
    const std::uint8_t* data;
    std::size_t depth, height, width; // depth is 1 for a 2D image.
};
// Caller owns 16 (2D) or 256 (3D) counters; all padded pixels are counted.
void euler_counts(const EulerInput&, bool volume, std::ptrdiff_t* histogram, int workers);
// Exact source LUT values. False leaves result untouched when Snum > 2**53.
// For 3D, integer division by eight matches the source's exact eighth-grid dot.
bool euler_weighted(const std::ptrdiff_t* histogram, const std::int8_t* coefficients,
                    bool volume, std::int64_t& result, int workers);

inline constexpr std::uint64_t euler_budget = UINT64_C(1) << 53;
struct EulerSum {
    std::int64_t numerator = 0;
    std::uint64_t magnitude = 0;
};
// Unpadded, contiguous numeric image. LUTs are the source Euler tables
// (empty configuration has weight zero). An optional second LUT lets Python
// choose connectivity after the last input read even for mutating callbacks.
std::array<EulerSum, 2> euler_sums(const void* image, PositiveRows pixels,
    std::array<std::size_t, 3> shape, bool volume, bool fortran, const std::int8_t* lut,
    const std::int8_t* alternate, int workers);
} // namespace slimcv::detail

namespace slimcv::simd {
std::size_t euler_row(const std::uint8_t* current, const std::uint8_t* above,
                      const std::uint8_t* previous, const std::uint8_t* previous_above,
                      std::size_t width, std::ptrdiff_t histogram[256]);
std::size_t euler_lut_row(const std::uint8_t* current, const std::uint8_t* above,
                          std::size_t count, const std::int8_t* lut, detail::EulerSum& sum);
} // namespace slimcv::simd

namespace slimcv {

using EulerInput = detail::EulerInput;
using EulerSum = detail::EulerSum;
inline constexpr std::uint64_t euler_budget = detail::euler_budget;

inline constexpr std::array<std::int8_t, 16> euler_coefs_2d_4{
    0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0
};
inline constexpr std::array<std::int8_t, 16> euler_coefs_2d_8{
    0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0
};
inline constexpr std::array<std::int8_t, 256> euler_coefs_3d_26{
    0,  1,  1,  0,  1,  0,  -2, -1, 1,  -2, 0,  -1, 0,  -1, -1, 0,  1,  0,  -2, -1, -2, -1, -1, -2, -6, -3,
    -3, -2, -3, -2, 0,  -1, 1,  -2, 0,  -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0,  -2, -1, 0,  -1, -1, 0,
    -3, -2, 0,  -1, -3, 0,  -2, -1, 0,  1,  1,  0,  1,  -2, -6, -3, 0,  -1, -3, -2, -2, -1, -3, 0,  -1, -2,
    -2, -1, 0,  -1, -3, -2, -1, 0,  0,  -1, -3, 0,  0,  1,  -2, -1, 1,  0,  -2, -1, -3, 0,  -3, 0,  0,  1,
    -1, 4,  0,  3,  0,  3,  1,  2,  -1, -2, -2, -1, -2, -1, 1,  0,  0,  3,  1,  2,  1,  2,  2,  1,  1,  -6,
    -2, -3, -2, -3, -1, 0,  0,  -3, -1, -2, -1, -2, -2, -1, -2, -3, -1, 0,  -1, 0,  4,  3,  -3, 0,  0,  1,
    0,  1,  3,  2,  0,  -3, -1, -2, -3, 0,  0,  1,  -1, 0,  0,  -1, -2, 1,  -1, 0,  -1, -2, -2, -1, 0,  1,
    3,  2,  -2, 1,  -1, 0,  1,  2,  2,  1,  0,  -3, -3, 0,  -1, -2, 0,  1,  -1, 0,  -2, 1,  0,  -1, -1, 0,
    -1, -2, 0,  1,  -2, -1, 3,  2,  -2, 1,  1,  2,  -1, 0,  2,  1,  -1, 0,  -2, 1,  -2, 1,  1,  2,  -2, 3,
    -1, 2,  -1, 2,  0,  1,  0,  -1, -1, 0,  -1, 0,  2,  1,  -1, 2,  0,  1,  0,  1,  1,  0
};
inline constexpr auto euler_coefs_3d_6 = [] {
    std::array<std::int8_t, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = euler_coefs_3d_26[255 - i];
    return table;
}();

inline void euler_counts(const EulerInput& input, bool volume, std::ptrdiff_t* histogram, int workers = 1) {
    detail::euler_counts(input, volume, histogram, workers);
}

inline bool euler_weighted(const std::ptrdiff_t* histogram, const std::int8_t* coefficients,
                           bool volume, std::int64_t& result, int workers = 1) {
    return detail::euler_weighted(histogram, coefficients, volume, result, workers);
}

// Compute the Euler characteristic from a 0/1 zero-padded binary input (2D: connectivity 1 or 2;
// 3D: connectivity 1 or 3). Throws std::invalid_argument on unsupported connectivity or
// std::overflow_error if configuration magnitude exceeds 2^53.
inline std::int64_t euler_number(const EulerInput& padded_binary, bool volume,
                                 int connectivity = 0, int workers = 1) {
    if (connectivity == 0) connectivity = volume ? 3 : 2;
    const std::int8_t* lut = nullptr;
    if (!volume) {
        if (connectivity == 1) lut = euler_coefs_2d_4.data();
        else if (connectivity == 2) lut = euler_coefs_2d_8.data();
        else throw std::invalid_argument("2D Euler connectivity must be 1 or 2");
    } else {
        if (connectivity == 1) lut = euler_coefs_3d_6.data();
        else if (connectivity == 3) lut = euler_coefs_3d_26.data();
        else throw std::invalid_argument("3D Euler connectivity must be 1 or 3");
    }
    std::array<std::ptrdiff_t, 256> hist{};
    detail::euler_counts(padded_binary, volume, hist.data(), workers);
    std::int64_t result = 0;
    if (!detail::euler_weighted(hist.data(), lut, volume, result, workers)) {
        throw std::overflow_error("Euler characteristic exceeds integer range");
    }
    return result;
}

} // namespace slimcv
