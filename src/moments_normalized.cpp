#include "moments_normalized.hpp"
#include "slimcv/runtime.hpp"

#include <cmath>
#include <limits>

namespace slimcv::detail {
namespace {

template<class T>
void normalize(const T* input, bool float32_power, T* out) {
    double denominator[7] = {1., 1.};
    if (float32_power) {
        const float m = float(input[0]);
        const float s = std::sqrt(m);
        const float m2 = m * m;
        const float m3 = m2 * m;
        denominator[2] = double(m2);
        denominator[3] = double(m2 * s);
        denominator[4] = double(m3);
        denominator[5] = double(m3 * s);
        denominator[6] = double(m2 * m2);
    } else {
        const double m = double(input[0]);
        const double s = std::sqrt(m);
        const double m2 = m * m;
        const double m3 = m2 * m;
        denominator[2] = m2;
        denominator[3] = m2 * s;
        denominator[4] = m3;
        denominator[5] = m3 * s;
        denominator[6] = m2 * m2;
    }
#ifdef SLIMCV_AVX2
    if (has_avx2()) simd::moments_normalize_default(input, denominator, out);
    else
#endif
    for (int row = 0; row != 4; ++row)
        for (int col = 0; col != 4; ++col)
            out[4 * row + col] = T(double(input[4 * row + col]) / denominator[row + col]);
    // The source first division by scale**degree is division by exactly one.
    // The three extra finite divisions above use denominator one and raise no
    // numerical exception; these source-defined low-degree cells are NaN.
    out[0] = out[1] = out[4] = std::numeric_limits<T>::quiet_NaN();
}

}  // namespace

void moments_normalize_default(const float* input, bool float32_power, float* out) {
    normalize(input, float32_power, out);
}

void moments_normalize_default(const double* input, bool float32_power, double* out) {
    normalize(input, float32_power, out);
}

}  // namespace slimcv::detail
