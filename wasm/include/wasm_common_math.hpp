#pragma once

#include <cmath>

namespace slimcv::wasm::math {

enum class BetaPolicy { corner_subpix, pearson };

template <BetaPolicy P>
inline double beta_continued_fraction(double a, double b, double x) {
    constexpr int max_iter = 200;
    constexpr double eps = P == BetaPolicy::corner_subpix ? 3.0e-14 : 3.0e-15;
    constexpr double fpmin = P == BetaPolicy::corner_subpix ? 1.0e-30 : 1.0e-300;
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= max_iter; ++m) {
        const double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if constexpr (P == BetaPolicy::corner_subpix) {
            if (std::abs(del - 1.0) < eps) break;
        } else {
            if (std::abs(del - 1.0) <= eps) break;
        }
    }
    return h;
}

template <BetaPolicy P>
inline double regularized_beta(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                               a * std::log(x) + b * std::log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * beta_continued_fraction<P>(a, b, x) / a;
    }
    return 1.0 - bt * beta_continued_fraction<P>(b, a, 1.0 - x) / b;
}

} // namespace slimcv::wasm::math
