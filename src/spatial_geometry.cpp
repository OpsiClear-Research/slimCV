#include "slimcv/spatial_geometry.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::spatial {
namespace {

// ============================================================================
// Shewchuk Adaptive Exact Floating-Point Geometric Predicates
// ============================================================================

// FORMAL_PIN_START:EXACT_PREDICATES
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);
constexpr double kEps = std::numeric_limits<double>::epsilon() * 0.5; // 2^-53
constexpr double kSplitter = 134217729.0;                            // 2^27 + 1
constexpr double kResultErrBound = (3.0 + 8.0 * kEps) * kEps;
constexpr double kCcwErrBoundA = (3.0 + 16.0 * kEps) * kEps;
constexpr double kCcwErrBoundB = (2.0 + 12.0 * kEps) * kEps;
constexpr double kCcwErrBoundC = (9.0 + 64.0 * kEps) * kEps * kEps;
constexpr double kO3dErrBoundA = (7.0 + 56.0 * kEps) * kEps;
constexpr double kO3dErrBoundB = (3.0 + 28.0 * kEps) * kEps;
constexpr double kO3dErrBoundC = (26.0 + 288.0 * kEps) * kEps * kEps;
constexpr double kIccErrBoundA = (10.0 + 96.0 * kEps) * kEps;
constexpr double kIccErrBoundB = (4.0 + 48.0 * kEps) * kEps;
constexpr double kIccErrBoundC = (44.0 + 576.0 * kEps) * kEps * kEps;

inline void fast_two_sum(double a, double b, double& x, double& y) noexcept {
    x = a + b;
    const double bvirt = x - a;
    y = b - bvirt;
}

inline void two_sum(double a, double b, double& x, double& y) noexcept {
    x = a + b;
    const double bvirt = x - a;
    const double avirt = x - bvirt;
    const double bround = b - bvirt;
    const double around = a - avirt;
    y = around + bround;
}

inline void two_diff(double a, double b, double& x, double& y) noexcept {
    x = a - b;
    const double bvirt = a - x;
    const double avirt = x + bvirt;
    const double bround = bvirt - b;
    const double around = a - avirt;
    y = around + bround;
}

inline void split_double(double a, double& ahi, double& alo) noexcept {
    const double c = kSplitter * a;
    const double abig = c - a;
    ahi = c - abig;
    alo = a - ahi;
}

inline void two_product(double a, double b, double& x, double& y) noexcept {
    x = a * b;
    double ahi = 0.0, alo = 0.0, bhi = 0.0, blo = 0.0;
    split_double(a, ahi, alo);
    split_double(b, bhi, blo);
    const double err1 = x - (ahi * bhi);
    const double err2 = err1 - (alo * bhi);
    const double err3 = err2 - (ahi * blo);
    y = (alo * blo) - err3;
}

inline void two_one_sum(double a1, double a0, double b, double& x2, double& x1, double& x0) noexcept {
    double _i = 0.0;
    two_sum(a0, b, _i, x0);
    two_sum(a1, _i, x2, x1);
}

inline void two_one_diff(double a1, double a0, double b, double& x2, double& x1, double& x0) noexcept {
    double _i = 0.0;
    two_diff(a0, b, _i, x0);
    two_sum(a1, _i, x2, x1);
}

inline void two_two_sum(double a1, double a0, double b1, double b0,
                        double& x3, double& x2, double& x1, double& x0) noexcept {
    double _j = 0.0, _0 = 0.0;
    two_one_sum(a1, a0, b0, _j, _0, x0);
    two_one_sum(_j, _0, b1, x3, x2, x1);
}

inline void two_two_diff(double a1, double a0, double b1, double b0,
                         double& x3, double& x2, double& x1, double& x0) noexcept {
    double _j = 0.0, _0 = 0.0;
    two_one_diff(a1, a0, b0, _j, _0, x0);
    two_one_diff(_j, _0, b1, x3, x2, x1);
}

inline void two_product_presplit(double a, double b, double bhi, double blo,
                                 double& x, double& y) noexcept {
    x = a * b;
    double ahi = 0.0, alo = 0.0;
    split_double(a, ahi, alo);
    const double err1 = x - (ahi * bhi);
    const double err2 = err1 - (alo * bhi);
    const double err3 = err2 - (ahi * blo);
    y = (alo * blo) - err3;
}

inline double estimate_exp(int elen, const double* e) noexcept {
    double q = e[0];
    for (int i = 1; i < elen; ++i) {
        q += e[i];
    }
    return q;
}

int fast_expansion_sum_zeroelim(int elen, const double* e, int flen, const double* f, double* h) noexcept {
    double q = 0.0, qnew = 0.0, hh = 0.0;
    double enow = e[0];
    double fnow = f[0];
    int eindex = 0;
    int findex = 0;
    if ((fnow > enow) == (fnow > -enow)) {
        q = enow;
        enow = (++eindex < elen) ? e[eindex] : 0.0;
    } else {
        q = fnow;
        fnow = (++findex < flen) ? f[findex] : 0.0;
    }
    int hindex = 0;
    if (eindex < elen && findex < flen) {
        if ((fnow > enow) == (fnow > -enow)) {
            fast_two_sum(enow, q, qnew, hh);
            enow = (++eindex < elen) ? e[eindex] : 0.0;
        } else {
            fast_two_sum(fnow, q, qnew, hh);
            fnow = (++findex < flen) ? f[findex] : 0.0;
        }
        q = qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
        while (eindex < elen && findex < flen) {
            if ((fnow > enow) == (fnow > -enow)) {
                two_sum(q, enow, qnew, hh);
                enow = (++eindex < elen) ? e[eindex] : 0.0;
            } else {
                two_sum(q, fnow, qnew, hh);
                fnow = (++findex < flen) ? f[findex] : 0.0;
            }
            q = qnew;
            if (hh != 0.0) {
                h[hindex++] = hh;
            }
        }
    }
    while (eindex < elen) {
        two_sum(q, enow, qnew, hh);
        enow = (++eindex < elen) ? e[eindex] : 0.0;
        q = qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
    }
    while (findex < flen) {
        two_sum(q, fnow, qnew, hh);
        fnow = (++findex < flen) ? f[findex] : 0.0;
        q = qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
    }
    if (q != 0.0 || hindex == 0) {
        h[hindex++] = q;
    }
    return hindex;
}

int scale_expansion_zeroelim(int elen, const double* e, double b, double* h) noexcept {
    double q = 0.0, sum = 0.0, hh = 0.0, product1 = 0.0, product0 = 0.0;
    double bhi = 0.0, blo = 0.0;
    split_double(b, bhi, blo);
    two_product_presplit(e[0], b, bhi, blo, q, hh);
    int hindex = 0;
    if (hh != 0.0) {
        h[hindex++] = hh;
    }
    for (int i = 1; i < elen; ++i) {
        const double enow = e[i];
        two_product_presplit(enow, b, bhi, blo, product1, product0);
        two_sum(q, product0, sum, hh);
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
        fast_two_sum(product1, sum, q, hh);
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
    }
    if (q != 0.0 || hindex == 0) {
        h[hindex++] = q;
    }
    return hindex;
}

struct Orient2dFilter {
    double det;
    double detsum;
    bool accepted;
};

inline Orient2dFilter orient2d_filter(const double* pa, const double* pb, const double* pc) noexcept {
    const double left = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    const double right = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    const double det = left - right;
    const double detsum = std::abs(left) + std::abs(right);
    // Keep the error bound normal. Even a product rounded to zero is
    // negligible at this scale; strict > also rejects infinity vs infinity.
    return {det, detsum, detsum >= 0x1p-900 && std::abs(det) > kCcwErrBoundA * detsum};
}

// A single scale factor can erase small coordinates before large terms
// cancel. Instead scale *all* binary64 products exactly by 2^2148 and add
// the six shoelace terms in signed base-2^16 digits. Each product needs
// at most 2*(1024+1074) magnitude bits, plus three carry bits for their sum.
double orient2d_extreme(const double* pa, const double* pb, const double* pc) noexcept {
    constexpr int scale = 2 * 1074;
    constexpr int bits = 2 * 1024 + scale + 3;
    std::array<std::int64_t, (bits + 15) / 16> digits{};
    auto add_product = [&](double x, double y) {
        if (x == 0.0 || y == 0.0) {
            return;
        }
        const auto u = std::bit_cast<std::uint64_t>(x);
        const auto v = std::bit_cast<std::uint64_t>(y);
        const bool negative = ((u ^ v) >> 63) != 0;
        const int ex = static_cast<int>((u >> 52) & 0x7ff);
        const int ey = static_cast<int>((v >> 52) & 0x7ff);
        constexpr std::uint64_t hidden = std::uint64_t{1} << 52;
        const auto mx = (u & (hidden - 1)) | (ex == 0 ? 0 : hidden);
        const auto my = (v & (hidden - 1)) | (ey == 0 ? 0 : hidden);
        const int shift = std::max(ex - 1, 0) + std::max(ey - 1, 0);
        // At most 6*4 contributions per digit, each strictly below 2^47.
        for (int i = 0; i < 4; ++i) {
            const auto a = (mx >> (16 * i)) & 0xffff;
            for (int j = 0; j < 4; ++j) {
                const auto b = (my >> (16 * j)) & 0xffff;
                const auto part = static_cast<std::int64_t>((a * b) << (shift % 16));
                digits[shift / 16 + i + j] += negative ? -part : part;
            }
        }
    };
    add_product(pa[0], pb[1]);
    add_product(-pa[1], pb[0]);
    add_product(pb[0], pc[1]);
    add_product(-pb[1], pc[0]);
    add_product(pc[0], pa[1]);
    add_product(-pc[1], pa[0]);

    auto normalize = [&] {
        for (std::size_t i = 0; i + 1 < digits.size(); ++i) {
            digits[i + 1] += digits[i] >> 16;
            digits[i] &= 0xffff;
        }
    };
    normalize();
    const bool negative = digits.back() < 0;
    if (negative) {
        for (auto& d : digits) d = -d;
        normalize();
    }
    int top = static_cast<int>(digits.size()) - 1;
    while (top >= 0 && digits[top] == 0) --top;
    if (top < 0) return 0.0;

    // Only the sign is exact. Preserve the approximate determinant scale
    // for distance consumers, saturating rather than losing a nonzero sign.
    const int low = std::max(top - 4, 0);
    double magnitude = 0.0;
    for (int i = top; i >= low; --i) {
        magnitude = magnitude * 0x1p16 + static_cast<double>(digits[i]);
    }
    magnitude = std::clamp(std::ldexp(magnitude, 16 * low - scale),
                           std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max());
    return negative ? -magnitude : magnitude;
}

// Keep the expansion workspace and coordinate scan off the filter's hot path.
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
double orient2d_adapt(const double* pa, const double* pb, const double* pc, double detsum) noexcept {
    // In this box coordinates are multiples of 2^-452, so products of
    // difference tails are multiples of 2^-904. Even the stage C bound
    // stays normal, and splitting differences <= 2^401 cannot overflow.
    bool regular = true;
    for (const double* point : {pa, pb, pc}) {
        for (int i = 0; i < 2; ++i) {
            const double m = std::abs(point[i]);
            if (!std::isfinite(m)) return std::numeric_limits<double>::quiet_NaN();
            if (m != 0.0 && (m < 0x1p-400 || m > 0x1p400)) regular = false;
        }
    }
    if (!regular) return orient2d_extreme(pa, pb, pc);

    const double acx = pa[0] - pc[0];
    const double bcx = pb[0] - pc[0];
    const double acy = pa[1] - pc[1];
    const double bcy = pb[1] - pc[1];

    double detleft = 0.0, detlefttail = 0.0;
    double detright = 0.0, detrighttail = 0.0;
    two_product(acx, bcy, detleft, detlefttail);
    two_product(acy, bcx, detright, detrighttail);

    double b[4];
    two_two_diff(detleft, detlefttail, detright, detrighttail, b[3], b[2], b[1], b[0]);

    double det = estimate_exp(4, b);
    double errbound = kCcwErrBoundB * detsum;
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    double acxtail = 0.0, acytail = 0.0, bcxtail = 0.0, bcytail = 0.0;
    {
        double tmp = 0.0;
        two_diff(pa[0], pc[0], tmp, acxtail);
        two_diff(pb[0], pc[0], tmp, bcxtail);
        two_diff(pa[1], pc[1], tmp, acytail);
        two_diff(pb[1], pc[1], tmp, bcytail);
    }

    if (acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0) {
        return det;
    }

    errbound = kCcwErrBoundC * detsum + kResultErrBound * std::abs(det);
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    double s1 = 0.0, s0 = 0.0, t1 = 0.0, t0 = 0.0;
    double u[4], c1[8], c2[12], d[16];

    two_product(acxtail, bcy, s1, s0);
    two_product(acytail, bcx, t1, t0);
    two_two_diff(s1, s0, t1, t0, u[3], u[2], u[1], u[0]);
    const int c1len = fast_expansion_sum_zeroelim(4, b, 4, u, c1);

    two_product(acx, bcytail, s1, s0);
    two_product(acy, bcxtail, t1, t0);
    two_two_diff(s1, s0, t1, t0, u[3], u[2], u[1], u[0]);
    const int c2len = fast_expansion_sum_zeroelim(c1len, c1, 4, u, c2);

    two_product(acxtail, bcytail, s1, s0);
    two_product(acytail, bcxtail, t1, t0);
    two_two_diff(s1, s0, t1, t0, u[3], u[2], u[1], u[0]);
    const int dlen = fast_expansion_sum_zeroelim(c2len, c2, 4, u, d);

    return d[dlen - 1];
}

double orient3d_adapt(const double* pa, const double* pb, const double* pc, const double* pd,
                      double permanent) noexcept {
    const double adx = pa[0] - pd[0];
    const double bdx = pb[0] - pd[0];
    const double cdx = pc[0] - pd[0];
    const double ady = pa[1] - pd[1];
    const double bdy = pb[1] - pd[1];
    const double cdy = pc[1] - pd[1];
    const double adz = pa[2] - pd[2];
    const double bdz = pb[2] - pd[2];
    const double cdz = pc[2] - pd[2];

    double bdxcdy1 = 0.0, bdxcdy0 = 0.0, cdxbdy1 = 0.0, cdxbdy0 = 0.0;
    double cdxady1 = 0.0, cdxady0 = 0.0, adxcdy1 = 0.0, adxcdy0 = 0.0;
    double adxbdy1 = 0.0, adxbdy0 = 0.0, bdxady1 = 0.0, bdxady0 = 0.0;
    two_product(bdx, cdy, bdxcdy1, bdxcdy0);
    two_product(cdx, bdy, cdxbdy1, cdxbdy0);
    double bc[4], ca[4], ab[4];
    two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0, bc[3], bc[2], bc[1], bc[0]);

    two_product(cdx, ady, cdxady1, cdxady0);
    two_product(adx, cdy, adxcdy1, adxcdy0);
    two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0, ca[3], ca[2], ca[1], ca[0]);

    two_product(adx, bdy, adxbdy1, adxbdy0);
    two_product(bdx, ady, bdxady1, bdxady0);
    two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0, ab[3], ab[2], ab[1], ab[0]);

    double adet[8], bdet[8], cdet[8], abdet[16], fin1[192];
    const int alen = scale_expansion_zeroelim(4, bc, adz, adet);
    const int blen = scale_expansion_zeroelim(4, ca, bdz, bdet);
    const int clen = scale_expansion_zeroelim(4, ab, cdz, cdet);
    const int ablen = fast_expansion_sum_zeroelim(alen, adet, blen, bdet, abdet);
    int finlen = fast_expansion_sum_zeroelim(ablen, abdet, clen, cdet, fin1);

    double det = estimate_exp(finlen, fin1);
    double errbound = kO3dErrBoundB * permanent;
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    double adxtail = 0.0, bdxtail = 0.0, cdxtail = 0.0;
    double adytail = 0.0, bdytail = 0.0, cdytail = 0.0;
    double adztail = 0.0, bdztail = 0.0, cdztail = 0.0;
    {
        double tmp = 0.0;
        two_diff(pa[0], pd[0], tmp, adxtail);
        two_diff(pb[0], pd[0], tmp, bdxtail);
        two_diff(pc[0], pd[0], tmp, cdxtail);
        two_diff(pa[1], pd[1], tmp, adytail);
        two_diff(pb[1], pd[1], tmp, bdytail);
        two_diff(pc[1], pd[1], tmp, cdytail);
        two_diff(pa[2], pd[2], tmp, adztail);
        two_diff(pb[2], pd[2], tmp, bdztail);
        two_diff(pc[2], pd[2], tmp, cdztail);
    }

    if (adxtail == 0.0 && bdxtail == 0.0 && cdxtail == 0.0 &&
        adytail == 0.0 && bdytail == 0.0 && cdytail == 0.0 &&
        adztail == 0.0 && bdztail == 0.0 && cdztail == 0.0) {
        return det;
    }

    errbound = kO3dErrBoundC * permanent + kResultErrBound * std::abs(det);
    det += (adz * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail)) +
            adztail * (bdx * cdy - bdy * cdx)) +
           (bdz * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail)) +
            bdztail * (cdx * ady - cdy * adx)) +
           (cdz * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail)) +
            cdztail * (adx * bdy - ady * bdx));
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    double fin2[192];
    double* finnow = fin1;
    double* finother = fin2;
    auto fin_add = [&](int addlen, const double* addend) {
        finlen = fast_expansion_sum_zeroelim(finlen, finnow, addlen, addend, finother);
        std::swap(finnow, finother);
    };

    double at_b[4], at_c[4], bt_c[4], bt_a[4], ct_a[4], ct_b[4];
    int at_blen = 0, at_clen = 0, bt_clen = 0, bt_alen = 0, ct_alen = 0, ct_blen = 0;

    if (adxtail == 0.0 && adytail == 0.0) {
        at_b[0] = 0.0; at_blen = 1;
        at_c[0] = 0.0; at_clen = 1;
    } else {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(adxtail, bdy, a1, a0);
        two_product(adytail, bdx, b1, b0);
        two_two_diff(a1, a0, b1, b0, at_b[3], at_b[2], at_b[1], at_b[0]);
        at_blen = 4;

        two_product(adytail, cdx, a1, a0);
        two_product(adxtail, cdy, b1, b0);
        two_two_diff(a1, a0, b1, b0, at_c[3], at_c[2], at_c[1], at_c[0]);
        at_clen = 4;
    }

    if (bdxtail == 0.0 && bdytail == 0.0) {
        bt_c[0] = 0.0; bt_clen = 1;
        bt_a[0] = 0.0; bt_alen = 1;
    } else {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(bdxtail, cdy, a1, a0);
        two_product(bdytail, cdx, b1, b0);
        two_two_diff(a1, a0, b1, b0, bt_c[3], bt_c[2], bt_c[1], bt_c[0]);
        bt_clen = 4;

        two_product(bdytail, adx, a1, a0);
        two_product(bdxtail, ady, b1, b0);
        two_two_diff(a1, a0, b1, b0, bt_a[3], bt_a[2], bt_a[1], bt_a[0]);
        bt_alen = 4;
    }

    if (cdxtail == 0.0 && cdytail == 0.0) {
        ct_a[0] = 0.0; ct_alen = 1;
        ct_b[0] = 0.0; ct_blen = 1;
    } else {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(cdxtail, ady, a1, a0);
        two_product(cdytail, adx, b1, b0);
        two_two_diff(a1, a0, b1, b0, ct_a[3], ct_a[2], ct_a[1], ct_a[0]);
        ct_alen = 4;

        two_product(cdytail, bdx, a1, a0);
        two_product(cdxtail, bdy, b1, b0);
        two_two_diff(a1, a0, b1, b0, ct_b[3], ct_b[2], ct_b[1], ct_b[0]);
        ct_blen = 4;
    }

    double bct[8], w[16], u[4], v[12];
    const int bctlen = fast_expansion_sum_zeroelim(bt_clen, bt_c, ct_blen, ct_b, bct);
    const int wlen1 = scale_expansion_zeroelim(bctlen, bct, adz, w);
    fin_add(wlen1, w);

    double cat[8];
    const int catlen = fast_expansion_sum_zeroelim(ct_alen, ct_a, at_clen, at_c, cat);
    const int wlen2 = scale_expansion_zeroelim(catlen, cat, bdz, w);
    fin_add(wlen2, w);

    double abt[8];
    const int abtlen = fast_expansion_sum_zeroelim(at_blen, at_b, bt_alen, bt_a, abt);
    const int wlen3 = scale_expansion_zeroelim(abtlen, abt, cdz, w);
    fin_add(wlen3, w);

    if (adztail != 0.0) {
        const int vlen = scale_expansion_zeroelim(4, bc, adztail, v);
        fin_add(vlen, v);
    }
    if (bdztail != 0.0) {
        const int vlen = scale_expansion_zeroelim(4, ca, bdztail, v);
        fin_add(vlen, v);
    }
    if (cdztail != 0.0) {
        const int vlen = scale_expansion_zeroelim(4, ab, cdztail, v);
        fin_add(vlen, v);
    }

    if (adxtail != 0.0) {
        if (bdytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(adxtail, bdytail, s1, s0);
            two_one_sum(s1, s0, 0.0, u[2], u[1], u[0]);
            u[3] = 0.0;
            // Use exact 2-elem expansion {s0, s1}
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, cdz, u);
            fin_add(ulen, u);
            if (cdztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, cdztail, v);
                fin_add(vlen, v);
            }
        }
        if (cdytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(-adxtail, cdytail, s1, s0);
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, bdz, u);
            fin_add(ulen, u);
            if (bdztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, bdztail, v);
                fin_add(vlen, v);
            }
        }
    }
    if (bdxtail != 0.0) {
        if (cdytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(bdxtail, cdytail, s1, s0);
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, adz, u);
            fin_add(ulen, u);
            if (adztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, adztail, v);
                fin_add(vlen, v);
            }
        }
        if (adytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(-bdxtail, adytail, s1, s0);
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, cdz, u);
            fin_add(ulen, u);
            if (cdztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, cdztail, v);
                fin_add(vlen, v);
            }
        }
    }
    if (cdxtail != 0.0) {
        if (adytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(cdxtail, adytail, s1, s0);
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, bdz, u);
            fin_add(ulen, u);
            if (bdztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, bdztail, v);
                fin_add(vlen, v);
            }
        }
        if (bdytail != 0.0) {
            double s1 = 0.0, s0 = 0.0;
            two_product(-cdxtail, bdytail, s1, s0);
            const double p[2]{s0, s1};
            const int ulen = scale_expansion_zeroelim(2, p, adz, u);
            fin_add(ulen, u);
            if (adztail != 0.0) {
                const int vlen = scale_expansion_zeroelim(2, p, adztail, v);
                fin_add(vlen, v);
            }
        }
    }
    if (adztail != 0.0) {
        const int wlen = scale_expansion_zeroelim(bctlen, bct, adztail, w);
        fin_add(wlen, w);
    }
    if (bdztail != 0.0) {
        const int wlen = scale_expansion_zeroelim(catlen, cat, bdztail, w);
        fin_add(wlen, w);
    }
    if (cdztail != 0.0) {
        const int wlen = scale_expansion_zeroelim(abtlen, abt, cdztail, w);
        fin_add(wlen, w);
    }

    return finnow[finlen - 1];
}

double incircle_adapt(const double* pa, const double* pb, const double* pc, const double* pd,
                      double permanent) noexcept {
    const double adx = pa[0] - pd[0];
    const double bdx = pb[0] - pd[0];
    const double cdx = pc[0] - pd[0];
    const double ady = pa[1] - pd[1];
    const double bdy = pb[1] - pd[1];
    const double cdy = pc[1] - pd[1];

    double bdxcdy1 = 0.0, bdxcdy0 = 0.0, cdxbdy1 = 0.0, cdxbdy0 = 0.0;
    double cdxady1 = 0.0, cdxady0 = 0.0, adxcdy1 = 0.0, adxcdy0 = 0.0;
    double adxbdy1 = 0.0, adxbdy0 = 0.0, bdxady1 = 0.0, bdxady0 = 0.0;
    two_product(bdx, cdy, bdxcdy1, bdxcdy0);
    two_product(cdx, bdy, cdxbdy1, cdxbdy0);
    double bc[4], ca[4], ab[4];
    two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0, bc[3], bc[2], bc[1], bc[0]);

    two_product(cdx, ady, cdxady1, cdxady0);
    two_product(adx, cdy, adxcdy1, adxcdy0);
    two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0, ca[3], ca[2], ca[1], ca[0]);

    two_product(adx, bdy, adxbdy1, adxbdy0);
    two_product(bdx, ady, bdxady1, bdxady0);
    two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0, ab[3], ab[2], ab[1], ab[0]);

    double axbc[8], axxbc[16], aybc[8], ayybc[16], adet[32];
    const int axbclen = scale_expansion_zeroelim(4, bc, adx, axbc);
    const int axxbclen = scale_expansion_zeroelim(axbclen, axbc, adx, axxbc);
    const int aybclen = scale_expansion_zeroelim(4, bc, ady, aybc);
    const int ayybclen = scale_expansion_zeroelim(aybclen, aybc, ady, ayybc);
    const int alen = fast_expansion_sum_zeroelim(axxbclen, axxbc, ayybclen, ayybc, adet);

    double bxca[8], bxxca[16], byca[8], byyca[16], bdet[32];
    const int bxcalen = scale_expansion_zeroelim(4, ca, bdx, bxca);
    const int bxxcalen = scale_expansion_zeroelim(bxcalen, bxca, bdx, bxxca);
    const int bycalen = scale_expansion_zeroelim(4, ca, bdy, byca);
    const int byycalen = scale_expansion_zeroelim(bycalen, byca, bdy, byyca);
    const int blen = fast_expansion_sum_zeroelim(bxxcalen, bxxca, byycalen, byyca, bdet);

    double cxab[8], cxxab[16], cyab[8], cyyab[16], cdet[32];
    const int cxablen = scale_expansion_zeroelim(4, ab, cdx, cxab);
    const int cxxablen = scale_expansion_zeroelim(cxablen, cxab, cdx, cxxab);
    const int cyablen = scale_expansion_zeroelim(4, ab, cdy, cyab);
    const int cyyablen = scale_expansion_zeroelim(cyablen, cyab, cdy, cyyab);
    const int clen = fast_expansion_sum_zeroelim(cxxablen, cxxab, cyyablen, cyyab, cdet);

    double abdet[64], fin1[1152];
    const int ablen = fast_expansion_sum_zeroelim(alen, adet, blen, bdet, abdet);
    int finlen = fast_expansion_sum_zeroelim(ablen, abdet, clen, cdet, fin1);

    double det = estimate_exp(finlen, fin1);
    double errbound = kIccErrBoundB * permanent;
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    double adxtail = 0.0, bdxtail = 0.0, cdxtail = 0.0;
    double adytail = 0.0, bdytail = 0.0, cdytail = 0.0;
    {
        double tmp = 0.0;
        two_diff(pa[0], pd[0], tmp, adxtail);
        two_diff(pb[0], pd[0], tmp, bdxtail);
        two_diff(pc[0], pd[0], tmp, cdxtail);
        two_diff(pa[1], pd[1], tmp, adytail);
        two_diff(pb[1], pd[1], tmp, bdytail);
        two_diff(pc[1], pd[1], tmp, cdytail);
    }

    if (adxtail == 0.0 && bdxtail == 0.0 && cdxtail == 0.0 &&
        adytail == 0.0 && bdytail == 0.0 && cdytail == 0.0) {
        return det;
    }

    errbound = kIccErrBoundC * permanent + kResultErrBound * std::abs(det);
    det += ((adx * adx + ady * ady) * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail)) +
            2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx)) +
           ((bdx * bdx + bdy * bdy) * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail)) +
            2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx)) +
           ((cdx * cdx + cdy * cdy) * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail)) +
            2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));
    if (det >= errbound || -det >= errbound) {
        return det;
    }

    // Exact expansion computation via exact coordinate differences
    double fin2[1152];
    double* finnow = fin1;
    double* finother = fin2;
    auto fin_add = [&](int addlen, const double* addend) {
        finlen = fast_expansion_sum_zeroelim(finlen, finnow, addlen, addend, finother);
        std::swap(finnow, finother);
    };

    double aa[4], bb[4], cc[4];
    int aalen = 0, bblen = 0, cclen = 0;
    if (bdxtail != 0.0 || bdytail != 0.0 || cdxtail != 0.0 || cdytail != 0.0) {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(adx, adx, a1, a0);
        two_product(ady, ady, b1, b0);
        two_two_sum(a1, a0, b1, b0, aa[3], aa[2], aa[1], aa[0]);
        aalen = 4;
    }
    if (cdxtail != 0.0 || cdytail != 0.0 || adxtail != 0.0 || adytail != 0.0) {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(bdx, bdx, a1, a0);
        two_product(bdy, bdy, b1, b0);
        two_two_sum(a1, a0, b1, b0, bb[3], bb[2], bb[1], bb[0]);
        bblen = 4;
    }
    if (adxtail != 0.0 || adytail != 0.0 || bdxtail != 0.0 || bdytail != 0.0) {
        double a1 = 0.0, a0 = 0.0, b1 = 0.0, b0 = 0.0;
        two_product(cdx, cdx, a1, a0);
        two_product(cdy, cdy, b1, b0);
        two_two_sum(a1, a0, b1, b0, cc[3], cc[2], cc[1], cc[0]);
        cclen = 4;
    }

    auto cross_tail = [](double x, double xt, double y, double yt, double* out) -> int {
        double s1 = 0.0, s0 = 0.0, t1 = 0.0, t0 = 0.0;
        double u[4], v[4];
        two_product(xt, y, s1, s0);
        two_product(x, yt, t1, t0);
        two_two_sum(s1, s0, t1, t0, u[3], u[2], u[1], u[0]);
        two_product(xt, yt, s1, s0);
        v[0] = s0; v[1] = s1;
        return fast_expansion_sum_zeroelim(4, u, 2, v, out);
    };

    double temp8[8], temp16[16], temp32a[32], temp32b[32], temp48[48], temp64[64];
    double xyt1[8], xyt2[8];

    if (adxtail != 0.0) {
        const int xlen = scale_expansion_zeroelim(4, bc, adxtail, temp8);
        const int t16len = scale_expansion_zeroelim(xlen, temp8, 2.0 * adx, temp16);
        const int tlen = scale_expansion_zeroelim(xlen, temp8, adxtail, temp8);
        (void)tlen;
        // Build (2*adx*adxtail + adxtail^2) * bc cleanly:
        const int x2len = scale_expansion_zeroelim(4, bc, adxtail, temp8);
        const int p1len = scale_expansion_zeroelim(x2len, temp8, 2.0 * adx, temp16);
        const int p2len = scale_expansion_zeroelim(x2len, temp8, adxtail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
        (void)t16len;
    }
    if (adytail != 0.0) {
        const int ylen = scale_expansion_zeroelim(4, bc, adytail, temp8);
        const int p1len = scale_expansion_zeroelim(ylen, temp8, 2.0 * ady, temp16);
        const int p2len = scale_expansion_zeroelim(ylen, temp8, adytail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
    }
    if (bdxtail != 0.0) {
        const int xlen = scale_expansion_zeroelim(4, ca, bdxtail, temp8);
        const int p1len = scale_expansion_zeroelim(xlen, temp8, 2.0 * bdx, temp16);
        const int p2len = scale_expansion_zeroelim(xlen, temp8, bdxtail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
    }
    if (bdytail != 0.0) {
        const int ylen = scale_expansion_zeroelim(4, ca, bdytail, temp8);
        const int p1len = scale_expansion_zeroelim(ylen, temp8, 2.0 * bdy, temp16);
        const int p2len = scale_expansion_zeroelim(ylen, temp8, bdytail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
    }
    if (cdxtail != 0.0) {
        const int xlen = scale_expansion_zeroelim(4, ab, cdxtail, temp8);
        const int p1len = scale_expansion_zeroelim(xlen, temp8, 2.0 * cdx, temp16);
        const int p2len = scale_expansion_zeroelim(xlen, temp8, cdxtail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
    }
    if (cdytail != 0.0) {
        const int ylen = scale_expansion_zeroelim(4, ab, cdytail, temp8);
        const int p1len = scale_expansion_zeroelim(ylen, temp8, 2.0 * cdy, temp16);
        const int p2len = scale_expansion_zeroelim(ylen, temp8, cdytail, temp32a);
        const int sumlen = fast_expansion_sum_zeroelim(p1len, temp16, p2len, temp32a, temp48);
        fin_add(sumlen, temp48);
    }

    // Remaining higher-order terms: (aa + 2*adx*adxtail + adxtail^2 + 2*ady*adytail + adytail^2) * bc_tail etc.
    auto make_sq = [](double x, double xt, double y, double yt, double* out, int& outlen) {
        double a2x[4], a2y[4];
        double s1 = 0.0, s0 = 0.0;
        two_product(2.0 * x, xt, s1, s0);
        double p1[2]{s0, s1};
        two_product(xt, xt, s1, s0);
        double p2[2]{s0, s1};
        const int lx = fast_expansion_sum_zeroelim(2, p1, 2, p2, a2x);
        two_product(2.0 * y, yt, s1, s0);
        double p3[2]{s0, s1};
        two_product(yt, yt, s1, s0);
        double p4[2]{s0, s1};
        const int ly = fast_expansion_sum_zeroelim(2, p3, 2, p4, a2y);
        outlen = fast_expansion_sum_zeroelim(lx, a2x, ly, a2y, out);
    };

    double axt[8], bxt[8], cxt[8];
    int axtlen = 0, bxtlen = 0, cxtlen = 0;
    if (adxtail != 0.0 || adytail != 0.0) make_sq(adx, adxtail, ady, adytail, axt, axtlen);
    if (bdxtail != 0.0 || bdytail != 0.0) make_sq(bdx, bdxtail, bdy, bdytail, bxt, bxtlen);
    if (cdxtail != 0.0 || cdytail != 0.0) make_sq(cdx, cdxtail, cdy, cdytail, cxt, cxtlen);

    auto add_prod = [&](int len1, const double* e1, int len2, const double* e2) {
        // Multiply two small expansions cleanly
        double acc[64]{0.0};
        int acclen = 1;
        double acc2[64];
        for (int i = 0; i < len2; ++i) {
            if (e2[i] == 0.0) continue;
            const int sl = scale_expansion_zeroelim(len1, e1, e2[i], temp32b);
            acclen = fast_expansion_sum_zeroelim(acclen, acc, sl, temp32b, acc2);
            std::copy_n(acc2, acclen, acc);
        }
        fin_add(acclen, acc);
    };

    if (bdxtail != 0.0 || bdytail != 0.0 || cdxtail != 0.0 || cdytail != 0.0) {
        // bc_tail = (bdx + bdxtail)*(cdy + cdytail) - (bdy + bdytail)*(cdx + cdxtail) - bc
        // Note: cross_tail computes xt*y + x*yt + xt*yt
        const int l1 = cross_tail(bdx, bdxtail, cdy, cdytail, xyt1);
        const int l2 = cross_tail(-bdy, -bdytail, cdx, cdxtail, xyt2);
        double bc_tail[16];
        const int bctlen = fast_expansion_sum_zeroelim(l1, xyt1, l2, xyt2, bc_tail);
        if (aalen > 0) add_prod(bctlen, bc_tail, aalen, aa);
        if (axtlen > 0) add_prod(bctlen, bc_tail, axtlen, axt);
    }
    if (cdxtail != 0.0 || cdytail != 0.0 || adxtail != 0.0 || adytail != 0.0) {
        const int l1 = cross_tail(cdx, cdxtail, ady, adytail, xyt1);
        const int l2 = cross_tail(-cdy, -cdytail, adx, adxtail, xyt2);
        double ca_tail[16];
        const int catlen = fast_expansion_sum_zeroelim(l1, xyt1, l2, xyt2, ca_tail);
        if (bblen > 0) add_prod(catlen, ca_tail, bblen, bb);
        if (bxtlen > 0) add_prod(catlen, ca_tail, bxtlen, bxt);
    }
    if (adxtail != 0.0 || adytail != 0.0 || bdxtail != 0.0 || bdytail != 0.0) {
        const int l1 = cross_tail(adx, adxtail, bdy, bdytail, xyt1);
        const int l2 = cross_tail(-ady, -adytail, bdx, bdxtail, xyt2);
        double ab_tail[16];
        const int abtlen = fast_expansion_sum_zeroelim(l1, xyt1, l2, xyt2, ab_tail);
        if (cclen > 0) add_prod(abtlen, ab_tail, cclen, cc);
        if (cxtlen > 0) add_prod(abtlen, ab_tail, cxtlen, cxt);
    }
    (void)temp64;

    return finnow[finlen - 1];
}

// ============================================================================
// Delaunay 2D Helpers (Morton order + v_inf + Lawson Edge Flipping + BVH)
// ============================================================================

inline std::uint64_t expand_bits_32(std::uint32_t v) noexcept {
    std::uint64_t x = v;
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
    x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x << 2))  & 0x3333333333333333ULL;
    x = (x | (x << 1))  & 0x5555555555555555ULL;
    return x;
}

inline std::uint64_t morton_2d(double x, double y, double min_x, double min_y, double inv_x, double inv_y) noexcept {
    const double nx = std::clamp((x - min_x) * inv_x, 0.0, 1.0);
    const double ny = std::clamp((y - min_y) * inv_y, 0.0, 1.0);
    const auto ix = static_cast<std::uint32_t>(nx * 4294967295.0);
    const auto iy = static_cast<std::uint32_t>(ny * 4294967295.0);
    return (expand_bits_32(ix) << 1) | expand_bits_32(iy);
}

struct Tri {
    std::int32_t v[3] = {-1, -1, -1}; // v[2] == -1 iff infinite triangle
    std::int32_t n[3] = {-1, -1, -1}; // n[k] is neighbor opposite v[k]
    bool alive = true;
};

inline const double* pt_ptr(const std::vector<double>& pts, std::int32_t idx) noexcept {
    return pts.data() + static_cast<std::size_t>(idx) * 2;
}

inline int find_opp(const Tri& t, std::int32_t u, std::int32_t v) noexcept {
    for (int k = 0; k < 3; ++k) {
        if (t.v[(k + 1) % 3] == u && t.v[(k + 2) % 3] == v) {
            return k;
        }
    }
    return -1;
}

inline void replace_neighbor(std::vector<Tri>& tris, std::int32_t target,
                             std::int32_t old_n, std::int32_t new_n) noexcept {
    if (target < 0) return;
    Tri& t = tris[static_cast<std::size_t>(target)];
    for (int k = 0; k < 3; ++k) {
        if (t.n[k] == old_n) {
            t.n[k] = new_n;
            return;
        }
    }
}

struct DelaunayMeshRaw {
    std::vector<Tri> tris;
    std::int32_t hint_tri = 0;
};

DelaunayMeshRaw build_delaunay_mesh(const std::vector<double>& pts, std::size_t n) {
    if (n < 3) {
        throw std::invalid_argument("Delaunay requires at least 3 points");
    }
    for (std::size_t i = 0; i < 2 * n; ++i) {
        if (!std::isfinite(pts[i])) {
            throw std::invalid_argument("Delaunay input points must be finite");
        }
    }

    // 1. Find initial non-collinear triangle (i0, i1, i2)
    std::int32_t i0 = 0;
    std::int32_t i1 = -1;
    double max_d2 = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double dx = pts[2 * i] - pts[0];
        const double dy = pts[2 * i + 1] - pts[1];
        const double d2 = dx * dx + dy * dy;
        if (d2 > max_d2) {
            max_d2 = d2;
            i1 = static_cast<std::int32_t>(i);
        }
    }
    if (i1 < 0 || max_d2 == 0.0) {
        throw std::invalid_argument("Delaunay points are all identical");
    }

    std::int32_t i2 = -1;
    double max_area = 0.0;
    double best_orient = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (static_cast<std::int32_t>(i) == i0 || static_cast<std::int32_t>(i) == i1) {
            continue;
        }
        const double o = orient2d(pt_ptr(pts, i0), pt_ptr(pts, i1), pt_ptr(pts, static_cast<std::int32_t>(i)));
        const double a = std::abs(o);
        if (a > max_area) {
            max_area = a;
            best_orient = o;
            i2 = static_cast<std::int32_t>(i);
        }
    }
    if (i2 < 0 || max_area == 0.0) {
        throw std::invalid_argument("Input points are collinear; cannot construct 2D Delaunay triangulation");
    }
    if (best_orient < 0.0) {
        std::swap(i1, i2);
    }

    // 2. Build BRIO + Morton order for remaining points
    double min_x = pts[0], max_x = pts[0];
    double min_y = pts[1], max_y = pts[1];
    for (std::size_t i = 1; i < n; ++i) {
        min_x = std::min(min_x, pts[2 * i]);
        max_x = std::max(max_x, pts[2 * i]);
        min_y = std::min(min_y, pts[2 * i + 1]);
        max_y = std::max(max_y, pts[2 * i + 1]);
    }
    const double inv_x = (max_x > min_x) ? (1.0 / (max_x - min_x)) : 0.0;
    const double inv_y = (max_y > min_y) ? (1.0 / (max_y - min_y)) : 0.0;

    std::vector<std::pair<std::uint64_t, std::int32_t>> ordered;
    ordered.reserve(n - 3);
    for (std::size_t i = 0; i < n; ++i) {
        const auto ii = static_cast<std::int32_t>(i);
        if (ii == i0 || ii == i1 || ii == i2) {
            continue;
        }
        ordered.emplace_back(morton_2d(pts[2 * i], pts[2 * i + 1], min_x, min_y, inv_x, inv_y), ii);
    }

    // Deterministic BRIO: split into logarithmic levels, sort each level by Morton code
    // (reverse Hilbert/Morton alternation improves spatial locality)
    std::vector<std::size_t> cuts;
    {
        std::size_t rem = ordered.size();
        while (rem > 64) {
            const std::size_t half = rem / 2;
            cuts.push_back(half);
            rem = half;
        }
        cuts.push_back(0);
    }
    std::size_t prev_end = ordered.size();
    bool flip_dir = false;
    for (std::size_t c : cuts) {
        if (flip_dir) {
            std::sort(ordered.begin() + static_cast<std::ptrdiff_t>(c),
                      ordered.begin() + static_cast<std::ptrdiff_t>(prev_end),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
            std::sort(ordered.begin() + static_cast<std::ptrdiff_t>(c),
                      ordered.begin() + static_cast<std::ptrdiff_t>(prev_end),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        flip_dir = !flip_dir;
        prev_end = c;
    }

    // 3. Initialize 1 finite triangle + 3 infinite hull triangles
    DelaunayMeshRaw mesh;
    auto& tris = mesh.tris;
    tris.reserve(2 * n + 8);

    // tri 0: finite (i0, i1, i2) CCW
    // tri 1: inf (i1, i0, -1) opposite edge (i0, i1) -> n[2] = 0
    // tri 2: inf (i2, i1, -1) opposite edge (i1, i2) -> n[2] = 0
    // tri 3: inf (i0, i2, -1) opposite edge (i2, i0) -> n[2] = 0
    tris.push_back({{i0, i1, i2}, {2, 3, 1}, true});
    tris.push_back({{i1, i0, -1}, {3, 2, 0}, true});
    tris.push_back({{i2, i1, -1}, {1, 3, 0}, true});
    tris.push_back({{i0, i2, -1}, {2, 1, 0}, true});
    mesh.hint_tri = 0;

    std::vector<std::pair<std::int32_t, std::int32_t>> flip_stack;
    flip_stack.reserve(64);
    std::vector<std::int32_t> vis_infs;
    vis_infs.reserve(64);

    auto push_flip = [&](std::int32_t t_idx, std::int32_t opp_slot) {
        flip_stack.emplace_back(t_idx, opp_slot);
    };

    auto run_flips = [&](std::int32_t q) {
        while (!flip_stack.empty()) {
            const auto [t, opp_slot] = flip_stack.back();
            flip_stack.pop_back();
            if (!tris[t].alive || tris[t].v[2] < 0) {
                continue;
            }
            const std::int32_t nb = tris[t].n[opp_slot];
            if (nb < 0 || !tris[nb].alive || tris[nb].v[2] < 0) {
                continue;
            }
            const std::int32_t u = tris[t].v[(opp_slot + 1) % 3];
            const std::int32_t v = tris[t].v[(opp_slot + 2) % 3];
            const std::int32_t w = tris[t].v[opp_slot];
            if (w != q) {
                // Only flip if opp_slot still points to q
                continue;
            }
            const int nb_opp = find_opp(tris[nb], v, u);
            if (nb_opp < 0) {
                continue;
            }
            const std::int32_t z = tris[nb].v[nb_opp];

            if (incircle(pt_ptr(pts, u), pt_ptr(pts, v), pt_ptr(pts, w), pt_ptr(pts, z)) <= 0.0) {
                continue;
            }

            // Flip edge (u, v) -> (w, z):
            // Old t  = (u, v, w) (CCW) with neighbors: n_vw = n[u_slot], n_wu = n[v_slot]
            // Old nb = (v, u, z) (CCW) with neighbors: n_uz = n[v_slot_nb], n_zv = n[u_slot_nb]
            const std::int32_t n_vw = tris[t].n[(opp_slot + 1) % 3];
            const std::int32_t n_wu = tris[t].n[(opp_slot + 2) % 3];
            const std::int32_t n_uz = tris[nb].n[(nb_opp + 1) % 3];
            const std::int32_t n_zv = tris[nb].n[(nb_opp + 2) % 3];

            // New t  = (w, z, v): opp w is n_zv (slot 0), opp z is n_vw (slot 1), opp v is nb (slot 2)
            // New nb = (z, w, u): opp z is n_wu (slot 0), opp w is n_uz (slot 1), opp u is t (slot 2)
            tris[t].v[0] = w; tris[t].v[1] = z; tris[t].v[2] = v;
            tris[t].n[0] = n_zv; tris[t].n[1] = n_vw; tris[t].n[2] = nb;

            tris[nb].v[0] = z; tris[nb].v[1] = w; tris[nb].v[2] = u;
            tris[nb].n[0] = n_wu; tris[nb].n[1] = n_uz; tris[nb].n[2] = t;

            replace_neighbor(tris, n_zv, nb, t);
            replace_neighbor(tris, n_wu, t, nb);

            mesh.hint_tri = t;
            // Push edges opposite q (= w): slot 0 of t (edge z,v) and slot 1 of nb (edge u,z)
            push_flip(t, 0);
            push_flip(nb, 1);
        }
    };

    // 4. Incremental insertion
    for (const auto& entry : ordered) {
        const std::int32_t q = entry.second;
        const double* pq = pt_ptr(pts, q);

        // Visibility walk from finite hint_tri
        std::int32_t curr = mesh.hint_tri;
        enum class Loc { Inside, OnEdge, Outside, Duplicate };
        Loc loc = Loc::Inside;
        int hit_edge = -1;

        while (true) {
            const Tri& t = tris[curr];
            if (t.v[2] < 0) {
                loc = Loc::Outside;
                break;
            }
            bool stepped = false;
            int zero_edge = -1;
            int zero_count = 0;
            for (int k = 0; k < 3; ++k) {
                const std::int32_t a = t.v[(k + 1) % 3];
                const std::int32_t b = t.v[(k + 2) % 3];
                const double o = orient2d(pt_ptr(pts, a), pt_ptr(pts, b), pq);
                if (o < 0.0) {
                    curr = t.n[k];
                    stepped = true;
                    break;
                }
                if (o == 0.0) {
                    zero_edge = k;
                    ++zero_count;
                }
            }
            if (stepped) {
                continue;
            }
            // Check vertex duplicates
            bool is_dup = false;
            for (int k = 0; k < 3; ++k) {
                const double* pv = pt_ptr(pts, t.v[k]);
                if (pv[0] == pq[0] && pv[1] == pq[1]) {
                    is_dup = true;
                    break;
                }
            }
            if (is_dup) {
                loc = Loc::Duplicate;
                break;
            }
            if (zero_count > 0) {
                loc = Loc::OnEdge;
                hit_edge = zero_edge;
                break;
            }
            loc = Loc::Inside;
            break;
        }

        if (loc == Loc::Duplicate) {
            continue;
        }

        flip_stack.clear();

        if (loc == Loc::Inside) {
            const std::int32_t a = tris[curr].v[0];
            const std::int32_t b = tris[curr].v[1];
            const std::int32_t c = tris[curr].v[2];
            const std::int32_t na = tris[curr].n[0];
            const std::int32_t nb = tris[curr].n[1];
            const std::int32_t nc = tris[curr].n[2];

            const auto t1 = static_cast<std::int32_t>(tris.size());
            const auto t2 = t1 + 1;
            tris.push_back({{b, c, q}, {t2, curr, na}, true});
            tris.push_back({{c, a, q}, {curr, t1, nb}, true});
            tris[curr].v[0] = a; tris[curr].v[1] = b; tris[curr].v[2] = q;
            tris[curr].n[0] = t1; tris[curr].n[1] = t2; tris[curr].n[2] = nc;

            replace_neighbor(tris, na, curr, t1);
            replace_neighbor(tris, nb, curr, t2);

            mesh.hint_tri = curr;
            push_flip(curr, 2);
            push_flip(t1, 2);
            push_flip(t2, 2);
            run_flips(q);
        } else if (loc == Loc::OnEdge) {
            const std::int32_t w = tris[curr].v[hit_edge];
            const std::int32_t u = tris[curr].v[(hit_edge + 1) % 3];
            const std::int32_t v = tris[curr].v[(hit_edge + 2) % 3];
            const std::int32_t n_vw = tris[curr].n[(hit_edge + 1) % 3];
            const std::int32_t n_wu = tris[curr].n[(hit_edge + 2) % 3];
            const std::int32_t opp_t = tris[curr].n[hit_edge];

            if (tris[opp_t].v[2] >= 0) {
                const int opp_slot = find_opp(tris[opp_t], v, u);
                const std::int32_t z = tris[opp_t].v[opp_slot];
                const std::int32_t n_uz = tris[opp_t].n[(opp_slot + 1) % 3];
                const std::int32_t n_zv = tris[opp_t].n[(opp_slot + 2) % 3];

                const auto t2 = static_cast<std::int32_t>(tris.size());
                const auto t3 = t2 + 1;
                // curr = (w, u, q), opp_t = (v, w, q), t2 = (u, z, q), t3 = (z, v, q)
                tris.push_back({{u, z, q}, {t3, curr, n_uz}, true});
                tris.push_back({{z, v, q}, {opp_t, t2, n_zv}, true});

                tris[curr].v[0] = w; tris[curr].v[1] = u; tris[curr].v[2] = q;
                tris[curr].n[0] = t2; tris[curr].n[1] = opp_t; tris[curr].n[2] = n_wu;

                tris[opp_t].v[0] = v; tris[opp_t].v[1] = w; tris[opp_t].v[2] = q;
                tris[opp_t].n[0] = curr; tris[opp_t].n[1] = t3; tris[opp_t].n[2] = n_vw;

                replace_neighbor(tris, n_vw, curr, opp_t);
                replace_neighbor(tris, n_uz, opp_t, t2);
                replace_neighbor(tris, n_zv, opp_t, t3);

                mesh.hint_tri = curr;
                push_flip(curr, 2);
                push_flip(opp_t, 2);
                push_flip(t2, 2);
                push_flip(t3, 2);
                run_flips(q);
            } else {
                // Edge (u, v) is on the convex hull; opp_t = (v, u, -1)
                const std::int32_t prev_inf = tris[opp_t].n[0];
                const std::int32_t next_inf = tris[opp_t].n[1];
                const auto new_inf = static_cast<std::int32_t>(tris.size());
                const auto t2 = new_inf + 1;

                // Split finite curr (u,v,w) -> curr=(w,u,q), t2=(v,w,q)
                // Split inf opp_t (v,u,-1) -> opp_t=(q,u,-1), new_inf=(v,q,-1)
                tris.push_back({{v, q, -1}, {opp_t, next_inf, t2}, true});
                tris.push_back({{v, w, q}, {curr, new_inf, n_vw}, true});

                tris[curr].v[0] = w; tris[curr].v[1] = u; tris[curr].v[2] = q;
                tris[curr].n[0] = opp_t; tris[curr].n[1] = t2; tris[curr].n[2] = n_wu;

                tris[opp_t].v[0] = q; tris[opp_t].v[1] = u; tris[opp_t].v[2] = -1;
                tris[opp_t].n[0] = prev_inf; tris[opp_t].n[1] = new_inf; tris[opp_t].n[2] = curr;

                replace_neighbor(tris, n_vw, curr, t2);
                replace_neighbor(tris, next_inf, opp_t, new_inf);

                mesh.hint_tri = curr;
                push_flip(curr, 2);
                push_flip(t2, 2);
                run_flips(q);
            }
        } else {
            // Outside: curr is an infinite triangle (b, a, -1) strictly visible from q
            auto is_vis = [&](std::int32_t inf_t) {
                const std::int32_t b_i = tris[inf_t].v[0];
                const std::int32_t a_i = tris[inf_t].v[1];
                return orient2d(pt_ptr(pts, a_i), pt_ptr(pts, b_i), pq) < 0.0;
            };

            std::int32_t first_vis = curr;
            while (true) {
                const std::int32_t prev_t = tris[first_vis].n[0];
                if (!is_vis(prev_t)) break;
                first_vis = prev_t;
            }
            std::int32_t last_vis = curr;
            while (true) {
                const std::int32_t next_t = tris[last_vis].n[1];
                if (!is_vis(next_t)) break;
                last_vis = next_t;
            }

            vis_infs.clear();
            for (std::int32_t it = first_vis;; it = tris[it].n[1]) {
                vis_infs.push_back(it);
                if (it == last_vis) break;
            }

            const std::int32_t prev_unvis = tris[first_vis].n[0];
            const std::int32_t next_unvis = tris[last_vis].n[1];
            const std::int32_t left_v = tris[first_vis].v[1];
            const std::int32_t right_v = tris[last_vis].v[0];

            // Convert each visible infinite triangle (b_i, a_i, -1) in place to finite (b_i, a_i, q)
            const auto inf_left = static_cast<std::int32_t>(tris.size());
            const auto inf_right = inf_left + 1;
            tris.push_back({{q, left_v, -1}, {prev_unvis, inf_right, first_vis}, true});
            tris.push_back({{right_v, q, -1}, {inf_left, next_unvis, last_vis}, true});

            replace_neighbor(tris, prev_unvis, first_vis, inf_left);
            replace_neighbor(tris, next_unvis, last_vis, inf_right);

            const std::size_t m = vis_infs.size();
            for (std::size_t k = 0; k < m; ++k) {
                const std::int32_t t_idx = vis_infs[k];
                tris[t_idx].v[2] = q;
                // v[0] = b_k, v[1] = a_k, v[2] = q
                // n[0] is across (a_k, q) -> prev finite (or inf_left if k==0)
                // n[1] is across (q, b_k) -> next finite (or inf_right if k+1==m)
                // n[2] is across (b_k, a_k) -> already interior finite neighbor!
                tris[t_idx].n[0] = (k == 0) ? inf_left : vis_infs[k - 1];
                tris[t_idx].n[1] = (k + 1 == m) ? inf_right : vis_infs[k + 1];
                push_flip(t_idx, 2);
            }

            mesh.hint_tri = first_vis;
            run_flips(q);
        }
    }

    return mesh;
}

} // namespace

// ============================================================================
// Public Exact Predicates
// ============================================================================

double orient2d(const double* pa, const double* pb, const double* pc) noexcept {
    const auto filtered = orient2d_filter(pa, pb, pc);
    if (filtered.accepted) [[likely]] return filtered.det;
    return orient2d_adapt(pa, pb, pc, filtered.detsum);
}
// FORMAL_PIN_END:EXACT_PREDICATES

double incircle(const double* pa, const double* pb, const double* pc, const double* pd) noexcept {
    const double adx = pa[0] - pd[0];
    const double bdx = pb[0] - pd[0];
    const double cdx = pc[0] - pd[0];
    const double ady = pa[1] - pd[1];
    const double bdy = pb[1] - pd[1];
    const double cdy = pc[1] - pd[1];

    const double bdxcdy = bdx * cdy;
    const double cdxbdy = cdx * bdy;
    const double alift = adx * adx + ady * ady;

    const double cdxady = cdx * ady;
    const double adxcdy = adx * cdy;
    const double blift = bdx * bdx + bdy * bdy;

    const double adxbdy = adx * bdy;
    const double bdxady = bdx * ady;
    const double clift = cdx * cdx + cdy * cdy;

    const double det = alift * (bdxcdy - cdxbdy) +
                       blift * (cdxady - adxcdy) +
                       clift * (adxbdy - bdxady);

    const double permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * alift +
                             (std::abs(cdxady) + std::abs(adxcdy)) * blift +
                             (std::abs(adxbdy) + std::abs(bdxady)) * clift;
    const double errbound = kIccErrBoundA * permanent;
    if (det > errbound || -det > errbound) {
        return det;
    }
    return incircle_adapt(pa, pb, pc, pd, permanent);
}

double orient3d(const double* pa, const double* pb, const double* pc, const double* pd) noexcept {
    const double adx = pa[0] - pd[0];
    const double bdx = pb[0] - pd[0];
    const double cdx = pc[0] - pd[0];
    const double ady = pa[1] - pd[1];
    const double bdy = pb[1] - pd[1];
    const double cdy = pc[1] - pd[1];
    const double adz = pa[2] - pd[2];
    const double bdz = pb[2] - pd[2];
    const double cdz = pc[2] - pd[2];

    const double bdxcdy = bdx * cdy;
    const double cdxbdy = cdx * bdy;

    const double cdxady = cdx * ady;
    const double adxcdy = adx * cdy;

    const double adxbdy = adx * bdy;
    const double bdxady = bdx * ady;

    const double det = adz * (bdxcdy - cdxbdy) +
                       bdz * (cdxady - adxcdy) +
                       cdz * (adxbdy - bdxady);

    const double permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * std::abs(adz) +
                             (std::abs(cdxady) + std::abs(adxcdy)) * std::abs(bdz) +
                             (std::abs(adxbdy) + std::abs(bdxady)) * std::abs(cdz);
    const double errbound = kO3dErrBoundA * permanent;
    if (det > errbound || -det > errbound) {
        return det;
    }
    return orient3d_adapt(pa, pb, pc, pd, permanent);
}

std::vector<std::array<std::int32_t, 3>> delaunay_2d_fast(
    const double* points,
    std::size_t num_points) {
    if (!points || num_points < 3) {
        return {};
    }
    try {
        std::vector<double> pts(points, points + 2 * num_points);
        const DelaunayMeshRaw raw = build_delaunay_mesh(pts, num_points);
        std::vector<std::array<std::int32_t, 3>> out;
        out.reserve(raw.tris.size());
        for (const auto& t : raw.tris) {
            if (t.alive && t.v[2] >= 0) {
                out.push_back({t.v[0], t.v[1], t.v[2]});
            }
        }
        return out;
    } catch (...) {
        return {};
    }
}

// ============================================================================
// Delaunay2D Implementation
// ============================================================================

Delaunay2D::Delaunay2D(const double* points, std::size_t num_points)
    : num_points_(num_points) {
    if (num_points < 3) {
        throw std::invalid_argument("Delaunay requires at least 3 points");
    }
    if (!points) {
        throw std::invalid_argument("Delaunay points pointer must be nonnull");
    }
    points_.assign(points, points + 2 * num_points);

    const DelaunayMeshRaw raw = build_delaunay_mesh(points_, num_points_);
    std::vector<std::int32_t> remap(raw.tris.size(), -1);
    std::size_t num_finite = 0;
    for (std::size_t i = 0; i < raw.tris.size(); ++i) {
        if (raw.tris[i].alive && raw.tris[i].v[2] >= 0) {
            remap[i] = static_cast<std::int32_t>(num_finite++);
        }
    }

    simplices_.resize(num_finite * 3);
    neighbors_.resize(num_finite * 3);
    for (std::size_t i = 0; i < raw.tris.size(); ++i) {
        if (remap[i] < 0) continue;
        const auto dst = static_cast<std::size_t>(remap[i]);
        const auto& t = raw.tris[i];
        for (int k = 0; k < 3; ++k) {
            simplices_[dst * 3 + k] = static_cast<std::int64_t>(t.v[k]);
            const std::int32_t nb = t.n[k];
            neighbors_[dst * 3 + k] = (nb >= 0 && remap[nb] >= 0)
                ? static_cast<std::int64_t>(remap[nb])
                : std::int64_t{-1};
        }
    }

    build_bvh();
}

void Delaunay2D::build_bvh() {
    const std::size_t m = num_simplices();
    if (m == 0) {
        return;
    }
    struct TriBox {
        double min_x, min_y, max_x, max_y, cx, cy;
        std::int64_t tri_id;
    };
    std::vector<TriBox> boxes(m);
    for (std::size_t i = 0; i < m; ++i) {
        const auto v0 = simplices_[3 * i];
        const auto v1 = simplices_[3 * i + 1];
        const auto v2 = simplices_[3 * i + 2];
        const double x0 = points_[2 * v0], y0 = points_[2 * v0 + 1];
        const double x1 = points_[2 * v1], y1 = points_[2 * v1 + 1];
        const double x2 = points_[2 * v2], y2 = points_[2 * v2 + 1];
        boxes[i] = {
            std::min({x0, x1, x2}),
            std::min({y0, y1, y2}),
            std::max({x0, x1, x2}),
            std::max({y0, y1, y2}),
            (x0 + x1 + x2) / 3.0,
            (y0 + y1 + y2) / 3.0,
            static_cast<std::int64_t>(i)
        };
    }

    bvh_nodes_.reserve(2 * m);
    bvh_tri_ids_.resize(m);

    auto build_rec = [&](auto& self, std::uint32_t start, std::uint32_t end) -> std::int32_t {
        const auto node_idx = static_cast<std::int32_t>(bvh_nodes_.size());
        bvh_nodes_.emplace_back();

        double min_x = boxes[start].min_x, min_y = boxes[start].min_y;
        double max_x = boxes[start].max_x, max_y = boxes[start].max_y;
        double cmin_x = boxes[start].cx, cmin_y = boxes[start].cy;
        double cmax_x = boxes[start].cx, cmax_y = boxes[start].cy;
        for (std::uint32_t i = start + 1; i < end; ++i) {
            min_x = std::min(min_x, boxes[i].min_x);
            min_y = std::min(min_y, boxes[i].min_y);
            max_x = std::max(max_x, boxes[i].max_x);
            max_y = std::max(max_y, boxes[i].max_y);
            cmin_x = std::min(cmin_x, boxes[i].cx);
            cmin_y = std::min(cmin_y, boxes[i].cy);
            cmax_x = std::max(cmax_x, boxes[i].cx);
            cmax_y = std::max(cmax_y, boxes[i].cy);
        }

        const std::uint32_t count = end - start;
        if (count <= 4) {
            for (std::uint32_t i = start; i < end; ++i) {
                bvh_tri_ids_[i] = boxes[i].tri_id;
            }
            bvh_nodes_[node_idx] = {min_x, min_y, max_x, max_y, -1, -1, start, count};
            return node_idx;
        }

        const bool split_x = (cmax_x - cmin_x) >= (cmax_y - cmin_y);
        const std::uint32_t mid = start + count / 2;
        std::nth_element(
            boxes.begin() + start,
            boxes.begin() + mid,
            boxes.begin() + end,
            [split_x](const TriBox& a, const TriBox& b) {
                return split_x ? (a.cx < b.cx) : (a.cy < b.cy);
            });

        const std::int32_t left = self(self, start, mid);
        const std::int32_t right = self(self, mid, end);
        bvh_nodes_[node_idx] = {min_x, min_y, max_x, max_y, left, right, 0, 0};
        return node_idx;
    };

    build_rec(build_rec, 0, static_cast<std::uint32_t>(m));
}

std::int64_t Delaunay2D::find_simplex_one(double x, double y) const noexcept {
    if (bvh_nodes_.empty() || !std::isfinite(x) || !std::isfinite(y)) {
        return -1;
    }
    const double q[2]{x, y};
    std::int32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = bvh_nodes_[static_cast<std::size_t>(stack[--sp])];
        if (x < node.min_x || x > node.max_x || y < node.min_y || y > node.max_y) {
            continue;
        }
        if (node.count > 0) {
            for (std::uint32_t i = 0; i < node.count; ++i) {
                const std::int64_t tid = bvh_tri_ids_[node.start + i];
                const double* p0 = points_.data() + static_cast<std::size_t>(simplices_[3 * tid]) * 2;
                const double* p1 = points_.data() + static_cast<std::size_t>(simplices_[3 * tid + 1]) * 2;
                const double* p2 = points_.data() + static_cast<std::size_t>(simplices_[3 * tid + 2]) * 2;
                if (orient2d(p0, p1, q) >= 0.0 &&
                    orient2d(p1, p2, q) >= 0.0 &&
                    orient2d(p2, p0, q) >= 0.0) {
                    return tid;
                }
            }
        } else {
            if (node.right >= 0) stack[sp++] = node.right;
            if (node.left >= 0) stack[sp++] = node.left;
        }
    }
    return -1;
}

void Delaunay2D::find_simplex(const double* queries, std::size_t num_queries, std::int64_t* out_simplices) const {
    if (num_queries == 0) {
        return;
    }
    if (!queries || !out_simplices) {
        throw std::invalid_argument("find_simplex queries and output must be nonnull");
    }
    const int workers = detail::active_workers(num_queries);
    detail::partition(num_queries, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            out_simplices[i] = find_simplex_one(queries[2 * i], queries[2 * i + 1]);
        }
    });
}

// ============================================================================
// Voronoi2D Implementation
// ============================================================================

Voronoi2D::Voronoi2D(const double* points, std::size_t num_points)
    : num_points_(num_points) {
    const Delaunay2D del(points, num_points);
    points_ = del.points();

    const std::size_t m = del.num_simplices();
    const auto& simps = del.simplices();
    const auto& nbs = del.neighbors();

    // 1. Circumcenters of each Delaunay triangle
    vertices_.resize(m * 2);
    for (std::size_t t = 0; t < m; ++t) {
        const auto i0 = simps[3 * t];
        const auto i1 = simps[3 * t + 1];
        const auto i2 = simps[3 * t + 2];
        const double ax = points_[2 * i0], ay = points_[2 * i0 + 1];
        const double bx = points_[2 * i1] - ax, by = points_[2 * i1 + 1] - ay;
        const double cx = points_[2 * i2] - ax, cy = points_[2 * i2 + 1] - ay;
        const double d = 2.0 * (bx * cy - by * cx);
        const double b2 = bx * bx + by * by;
        const double c2 = cx * cx + cy * cy;
        vertices_[2 * t]     = ax + (cy * b2 - by * c2) / d;
        vertices_[2 * t + 1] = ay + (bx * c2 - cx * b2) / d;
    }

    // 2. Ridges: each internal edge once (t < nb), plus each hull edge (nb < 0)
    for (std::size_t t = 0; t < m; ++t) {
        for (int k = 0; k < 3; ++k) {
            const std::int64_t nb = nbs[3 * t + k];
            if (nb >= 0 && static_cast<std::size_t>(nb) < t) {
                continue;
            }
            const std::int64_t u = simps[3 * t + (k + 1) % 3];
            const std::int64_t v = simps[3 * t + (k + 2) % 3];
            ridge_points_.push_back(u);
            ridge_points_.push_back(v);
            if (nb < 0) {
                ridge_vertices_.push_back({-1, static_cast<std::int64_t>(t)});
            } else {
                ridge_vertices_.push_back({static_cast<std::int64_t>(t), nb});
            }
        }
    }

    // 3. Regions per input point in cyclic CCW order around each site
    std::vector<std::int64_t> tri_for_pt(num_points_, -1);
    for (std::size_t t = 0; t < m; ++t) {
        for (int k = 0; k < 3; ++k) {
            const auto v = simps[3 * t + k];
            if (tri_for_pt[static_cast<std::size_t>(v)] < 0) {
                tri_for_pt[static_cast<std::size_t>(v)] = static_cast<std::int64_t>(t);
            }
        }
    }

    auto find_local = [&](std::int64_t t, std::int64_t v) -> int {
        for (int k = 0; k < 3; ++k) {
            if (simps[static_cast<std::size_t>(t) * 3 + k] == v) return k;
        }
        return -1;
    };

    regions_.resize(num_points_);
    for (std::size_t p = 0; p < num_points_; ++p) {
        std::int64_t start_t = tri_for_pt[p];
        if (start_t < 0) {
            continue;
        }
        const auto vp = static_cast<std::int64_t>(p);
        // Walk CW (edge (v, prev) is opposite (k+1)%3) to detect hull boundary
        std::int64_t cur = start_t;
        bool unbounded = false;
        while (true) {
            const int k = find_local(cur, vp);
            const std::int64_t cw_nb = nbs[static_cast<std::size_t>(cur) * 3 + (k + 1) % 3];
            if (cw_nb < 0) {
                unbounded = true;
                break;
            }
            if (cw_nb == start_t) {
                break;
            }
            cur = cw_nb;
        }

        // Walk CCW (edge (v, next) is opposite (k+2)%3)
        auto& reg = regions_[p];
        if (unbounded) {
            reg.push_back(-1);
        }
        const std::int64_t first = cur;
        while (true) {
            reg.push_back(cur);
            const int k = find_local(cur, vp);
            const std::int64_t ccw_nb = nbs[static_cast<std::size_t>(cur) * 3 + (k + 2) % 3];
            if (ccw_nb < 0 || ccw_nb == first) {
                break;
            }
            cur = ccw_nb;
        }
    }
}

// ============================================================================
// ConvexHullND Implementation (2D Andrew + 3D Quickhull with exact orient3d)
// ============================================================================

ConvexHullND::ConvexHullND(const double* points, std::size_t num_points, std::size_t dim)
    : num_points_(num_points), dim_(dim) {
    if (dim != 2 && dim != 3) {
        throw std::invalid_argument("ConvexHull only supports 2D and 3D point clouds");
    }
    if (num_points < dim + 1) {
        throw std::invalid_argument("Need at least dim + 1 points for ConvexHull");
    }
    if (!points) {
        throw std::invalid_argument("ConvexHull points pointer must be nonnull");
    }
    points_.assign(points, points + num_points * dim);
    for (double v : points_) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("ConvexHull input points must be finite");
        }
    }
    if (dim_ == 2) {
        build_2d();
    } else {
        build_3d();
    }
}

namespace {

std::vector<std::int64_t> convex_cycle_2d(const double* points, std::size_t n) {
    // Strict turns alone admit stars. A single lexicographic minimum splits
    // the cycle into two monotone chains between the extremes. Consistent
    // strict turns put these chains on opposite sides of the joining chord.
    const auto before = [](const double* a, const double* b) {
        return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
    };
    const double* a = points + 2 * (n - 2);
    const double* b = a + 2;
    bool rising = before(a, b);
    bool ccw = false;
    std::size_t first = n;
    for (std::size_t i = 0; i < n; ++i) {
        const double* c = points + 2 * i;
        const double turn = orient2d(a, b, c);
        if (turn == 0.0 || (i != 0 && ccw != (turn > 0.0))) return {};
        ccw = turn > 0.0;
        const bool next_rising = before(b, c);
        if (!rising && next_rising) {
            if (first != n) return {};
            first = i == 0 ? n - 1 : i - 1;
        }
        rising = next_rising;
        a = b;
        b = c;
    }

    std::vector<std::int64_t> hull(n);
    const auto fill = [n](auto begin, auto end, std::size_t start) {
        const auto wrap = begin + static_cast<std::ptrdiff_t>(n - start);
        std::iota(begin, wrap, static_cast<std::int64_t>(start));
        std::iota(wrap, end, std::int64_t{0});
    };
    // When filling backwards, the minimum must be the last index written.
    if (ccw) fill(hull.begin(), hull.end(), first);
    else fill(hull.rbegin(), hull.rend(), first + 1);
    return hull;
}

std::vector<std::int64_t> hull_candidates_2d(const double* points, std::size_t n) {
    std::vector<std::int64_t> idx;
    // Skip the two extra scans for small clouds.
    if (n >= 64) {
        // Seek four corners along the diagonals. Half-sums avoid overflow;
        // rounding in these projections can only affect pruning efficiency.
        const double *sw = points, *se = points, *nw = points, *ne = points;
        double min_sum = std::numeric_limits<double>::infinity(), max_sum = -min_sum;
        double min_diff = min_sum, max_diff = max_sum;
        for (std::size_t i = 0; i < n; ++i) {
            const double* p = points + 2 * i;
            const double x = 0.5 * p[0], y = 0.5 * p[1];
            const double sum = x + y, diff = x - y;
            if (sum < min_sum) { min_sum = sum; sw = p; }
            if (sum > max_sum) { max_sum = sum; ne = p; }
            if (diff < min_diff) { min_diff = diff; nw = p; }
            if (diff > max_diff) { max_diff = diff; se = p; }
        }

        // Each point in this open box has an input point strictly in each
        // quadrant around it, so no supporting line can pass through it.
        // Only comparisons of the original coordinates decide membership.
        const double left = std::max(sw[0], nw[0]), right = std::min(se[0], ne[0]);
        const double bottom = std::max(sw[1], se[1]), top = std::min(nw[1], ne[1]);
        if (left < right && bottom < top) {
            const auto outside = [&](std::size_t i) {
                const double* p = points + 2 * i;
                return p[0] <= left || p[0] >= right || p[1] <= bottom || p[1] >= top;
            };
            // Avoid a second box scan on shuffled boundary points. Missing
            // an interior point in this sample only skips pruning.
            std::size_t probe = 0;
            while (probe < n && outside(probe)) probe += n / 16 + 1;
            if (probe < n) {
                idx.reserve(n);
                for (std::size_t i = 0; i < n; ++i) {
                    if (outside(i)) idx.push_back(static_cast<std::int64_t>(i));
                }
                return idx;
            }
        }
    }
    idx.resize(n);
    std::iota(idx.begin(), idx.end(), std::int64_t{0});
    return idx;
}

std::vector<std::int64_t> hull_vertices_2d(const double* points, std::size_t n) {
    auto hull = convex_cycle_2d(points, n);
    if (!hull.empty()) return hull;

    auto idx = hull_candidates_2d(points, n);
    std::sort(idx.begin(), idx.end(), [&](std::int64_t a, std::int64_t b) {
        const double ax = points[2 * a], ay = points[2 * a + 1];
        const double bx = points[2 * b], by = points[2 * b + 1];
        if (ax != bx) return ax < bx;
        if (ay != by) return ay < by;
        return a < b;
    });

    // The index tie-break keeps the first occurrence of each coordinate.
    idx.erase(std::unique(idx.begin(), idx.end(), [&](std::int64_t a, std::int64_t b) {
        return points[2 * a] == points[2 * b] && points[2 * a + 1] == points[2 * b + 1];
    }), idx.end());
    if (idx.size() < 3) {
        throw std::invalid_argument("Input points are degenerate/collinear for 2D ConvexHull");
    }

    hull.reserve(idx.size() + 1);
    for (std::int64_t id : idx) {
        while (hull.size() >= 2 &&
               orient2d(&points[2 * hull[hull.size() - 2]],
                        &points[2 * hull.back()],
                        &points[2 * id]) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(id);
    }
    const std::size_t lower_sz = hull.size();
    for (std::size_t k = idx.size() - 1; k-- > 0;) {
        const std::int64_t id = idx[k];
        while (hull.size() > lower_sz &&
               orient2d(&points[2 * hull[hull.size() - 2]],
                        &points[2 * hull.back()],
                        &points[2 * id]) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(id);
    }
    hull.pop_back();

    if (hull.size() < 3) {
        throw std::invalid_argument("Input points are collinear; cannot construct 2D ConvexHull");
    }

    return hull;
}

} // namespace

void ConvexHullND::build_2d() {
    vertices_ = hull_vertices_2d(points_.data(), num_points_);
    const std::size_t m = vertices_.size();
    simplices_.resize(m * 2);
    double perim = 0.0;
    double area2 = 0.0;
    const double ox = points_[2 * vertices_[0]];
    const double oy = points_[2 * vertices_[0] + 1];

    for (std::size_t i = 0; i < m; ++i) {
        const std::int64_t u = vertices_[i];
        const std::int64_t v = vertices_[i + 1 == m ? 0 : i + 1];
        simplices_[2 * i] = u;
        simplices_[2 * i + 1] = v;
        const double ux = points_[2 * u], uy = points_[2 * u + 1];
        const double vx = points_[2 * v], vy = points_[2 * v + 1];
        perim += std::hypot(vx - ux, vy - uy);
        area2 += (ux - ox) * (vy - oy) - (uy - oy) * (vx - ox);
    }
    area_ = perim;
    volume_ = 0.5 * std::abs(area2);
}

void ConvexHullND::build_3d() {
    auto pt3 = [&](std::int64_t id) -> const double* {
        return points_.data() + static_cast<std::size_t>(id) * 3;
    };

    // 1. Find initial non-coplanar tetrahedron
    std::int64_t i0 = 0;
    for (std::size_t i = 1; i < num_points_; ++i) {
        const auto ii = static_cast<std::int64_t>(i);
        const double* p = pt3(ii);
        const double* q = pt3(i0);
        if (p[0] < q[0] || (p[0] == q[0] && (p[1] < q[1] || (p[1] == q[1] && p[2] < q[2])))) {
            i0 = ii;
        }
    }

    std::int64_t i1 = -1;
    double max_d2 = 0.0;
    for (std::size_t i = 0; i < num_points_; ++i) {
        const auto ii = static_cast<std::int64_t>(i);
        const double dx = pt3(ii)[0] - pt3(i0)[0];
        const double dy = pt3(ii)[1] - pt3(i0)[1];
        const double dz = pt3(ii)[2] - pt3(i0)[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_d2) {
            max_d2 = d2;
            i1 = ii;
        }
    }
    if (i1 < 0 || max_d2 == 0.0) {
        throw std::invalid_argument("ConvexHull points are all identical");
    }

    std::int64_t i2 = -1;
    double max_cross2 = 0.0;
    const double e1x = pt3(i1)[0] - pt3(i0)[0];
    const double e1y = pt3(i1)[1] - pt3(i0)[1];
    const double e1z = pt3(i1)[2] - pt3(i0)[2];
    for (std::size_t i = 0; i < num_points_; ++i) {
        const auto ii = static_cast<std::int64_t>(i);
        if (ii == i0 || ii == i1) continue;
        const double dx = pt3(ii)[0] - pt3(i0)[0];
        const double dy = pt3(ii)[1] - pt3(i0)[1];
        const double dz = pt3(ii)[2] - pt3(i0)[2];
        const double cx = e1y * dz - e1z * dy;
        const double cy = e1z * dx - e1x * dz;
        const double cz = e1x * dy - e1y * dx;
        const double c2 = cx * cx + cy * cy + cz * cz;
        if (c2 > max_cross2) {
            max_cross2 = c2;
            i2 = ii;
        }
    }
    if (i2 < 0 || max_cross2 == 0.0) {
        throw std::invalid_argument("Input points are collinear; cannot construct 3D ConvexHull");
    }

    std::int64_t i3 = -1;
    double max_vol = 0.0;
    double best_o3 = 0.0;
    for (std::size_t i = 0; i < num_points_; ++i) {
        const auto ii = static_cast<std::int64_t>(i);
        if (ii == i0 || ii == i1 || ii == i2) continue;
        const double o = orient3d(pt3(i0), pt3(i1), pt3(i2), pt3(ii));
        const double a = std::abs(o);
        if (a > max_vol) {
            max_vol = a;
            best_o3 = o;
            i3 = ii;
        }
    }
    if (i3 < 0 || max_vol == 0.0) {
        throw std::invalid_argument("Input points are coplanar; cannot construct 3D ConvexHull");
    }

    // Orient (i0, i1, i2) so that i3 is strictly inside (orient3d(i0,i1,i2,i3) > 0)
    if (best_o3 < 0.0) {
        std::swap(i1, i2);
    }

    const double centroid[3]{
        (pt3(i0)[0] + pt3(i1)[0] + pt3(i2)[0] + pt3(i3)[0]) * 0.25,
        (pt3(i0)[1] + pt3(i1)[1] + pt3(i2)[1] + pt3(i3)[1]) * 0.25,
        (pt3(i0)[2] + pt3(i1)[2] + pt3(i2)[2] + pt3(i3)[2]) * 0.25
    };

    struct Face {
        std::int64_t v[3] = {0, 0, 0};
        std::int32_t n[3] = {-1, -1, -1}; // n[k] is across edge (v[k], v[(k+1)%3])
        std::vector<std::int64_t> outside;
        std::int64_t farthest = -1;
        double max_dist = 0.0;
        bool alive = true;
    };

    std::vector<Face> faces(4);
    // Outward CCW faces of tetrahedron when orient3d(i0, i1, i2, i3) > 0:
    // F0: (i0, i1, i2)  edges: (i0,i1)->F1, (i1,i2)->F2, (i2,i0)->F3
    // F1: (i1, i0, i3)  edges: (i1,i0)->F0, (i0,i3)->F3, (i3,i1)->F2
    // F2: (i2, i1, i3)  edges: (i2,i1)->F0, (i1,i3)->F1, (i3,i2)->F3
    // F3: (i0, i2, i3)  edges: (i0,i2)->F0, (i2,i3)->F2, (i3,i0)->F1
    faces[0].v[0] = i0; faces[0].v[1] = i1; faces[0].v[2] = i2;
    faces[0].n[0] = 1;  faces[0].n[1] = 2;  faces[0].n[2] = 3;

    faces[1].v[0] = i1; faces[1].v[1] = i0; faces[1].v[2] = i3;
    faces[1].n[0] = 0;  faces[1].n[1] = 3;  faces[1].n[2] = 2;

    faces[2].v[0] = i2; faces[2].v[1] = i1; faces[2].v[2] = i3;
    faces[2].n[0] = 0;  faces[2].n[1] = 1;  faces[2].n[2] = 3;

    faces[3].v[0] = i0; faces[3].v[1] = i2; faces[3].v[2] = i3;
    faces[3].n[0] = 0;  faces[3].n[1] = 2;  faces[3].n[2] = 1;

    auto assign_point = [&](std::int32_t f_idx, std::int64_t pt_idx) {
        Face& f = faces[static_cast<std::size_t>(f_idx)];
        const double o = orient3d(pt3(f.v[0]), pt3(f.v[1]), pt3(f.v[2]), pt3(pt_idx));
        if (o < 0.0) {
            f.outside.push_back(pt_idx);
            const double d = -o;
            if (d > f.max_dist || f.farthest < 0) {
                f.max_dist = d;
                f.farthest = pt_idx;
            }
            return true;
        }
        return false;
    };

    for (std::size_t i = 0; i < num_points_; ++i) {
        const auto ii = static_cast<std::int64_t>(i);
        if (ii == i0 || ii == i1 || ii == i2 || ii == i3) continue;
        // Assign to the face with maximum signed distance (-orient3d)
        std::int32_t best_f = -1;
        double best_d = 0.0;
        for (std::int32_t f = 0; f < 4; ++f) {
            const double o = orient3d(pt3(faces[f].v[0]), pt3(faces[f].v[1]), pt3(faces[f].v[2]), pt3(ii));
            if (o < 0.0 && (-o > best_d || best_f < 0)) {
                best_d = -o;
                best_f = f;
            }
        }
        if (best_f >= 0) {
            assign_point(best_f, ii);
        }
    }

    std::vector<std::int32_t> active_stack;
    for (std::int32_t f = 0; f < 4; ++f) {
        if (!faces[f].outside.empty()) {
            active_stack.push_back(f);
        }
    }

    std::vector<std::uint32_t> vis_stamp(faces.size(), 0);
    std::vector<std::uint32_t> pt_stamp(num_points_, 0);
    std::uint32_t stamp_id = 1;

    struct HorizonEdge {
        std::int64_t u;
        std::int64_t v;
        std::int32_t keep_face;
        int keep_edge_slot;
    };

    std::vector<std::int32_t> vis_faces;
    std::vector<HorizonEdge> horizon;
    std::vector<std::int64_t> orphans;

    while (!active_stack.empty()) {
        const std::int32_t seed_f = active_stack.back();
        active_stack.pop_back();
        if (!faces[static_cast<std::size_t>(seed_f)].alive ||
            faces[static_cast<std::size_t>(seed_f)].outside.empty()) {
            continue;
        }

        const std::int64_t apex = faces[static_cast<std::size_t>(seed_f)].farthest;
        const double* papex = pt3(apex);

        ++stamp_id;
        if (vis_stamp.size() < faces.size()) {
            vis_stamp.resize(faces.size(), 0);
        }
        vis_faces.clear();
        horizon.clear();
        orphans.clear();

        // BFS to collect all faces visible from apex (orient3d < 0)
        vis_faces.push_back(seed_f);
        vis_stamp[static_cast<std::size_t>(seed_f)] = stamp_id;

        std::int32_t start_vis_face = -1;
        int start_vis_slot = -1;

        for (std::size_t qi = 0; qi < vis_faces.size(); ++qi) {
            const std::int32_t f_idx = vis_faces[qi];
            const Face& f = faces[static_cast<std::size_t>(f_idx)];
            for (int k = 0; k < 3; ++k) {
                const std::int32_t nb = f.n[k];
                if (nb < 0 || !faces[static_cast<std::size_t>(nb)].alive) continue;
                if (vis_stamp[static_cast<std::size_t>(nb)] == stamp_id) continue;
                const Face& nbf = faces[static_cast<std::size_t>(nb)];
                if (orient3d(pt3(nbf.v[0]), pt3(nbf.v[1]), pt3(nbf.v[2]), papex) < 0.0) {
                    vis_stamp[static_cast<std::size_t>(nb)] = stamp_id;
                    vis_faces.push_back(nb);
                } else if (start_vis_face < 0) {
                    start_vis_face = f_idx;
                    start_vis_slot = k;
                }
            }
        }

        // Walk the horizon in exact cyclic order starting from (start_vis_face, start_vis_slot)
        {
            std::int32_t cur_f = start_vis_face;
            int cur_k = start_vis_slot;
            const std::int64_t first_u = faces[static_cast<std::size_t>(cur_f)].v[cur_k];

            while (true) {
                const Face& f = faces[static_cast<std::size_t>(cur_f)];
                const std::int32_t nb = f.n[cur_k];
                if (vis_stamp[static_cast<std::size_t>(nb)] != stamp_id) {
                    const std::int64_t u = f.v[cur_k];
                    const std::int64_t v = f.v[(cur_k + 1) % 3];
                    const Face& nbf = faces[static_cast<std::size_t>(nb)];
                    int keep_slot = -1;
                    for (int s = 0; s < 3; ++s) {
                        if (nbf.n[s] == cur_f) {
                            keep_slot = s;
                            break;
                        }
                    }
                    horizon.push_back({u, v, nb, keep_slot});
                    if (v == first_u) {
                        break;
                    }
                    // Advance around vertex v: next edge leaving v in cur_f is slot (cur_k + 1) % 3
                    cur_k = (cur_k + 1) % 3;
                } else {
                    // Step into visible neighbor nb across cur_k (edge u->v),
                    // find the edge leaving v in nb (next slot after v->u in nb)
                    const std::int64_t u = f.v[cur_k];
                    const std::int64_t v = f.v[(cur_k + 1) % 3];
                    const Face& nbf = faces[static_cast<std::size_t>(nb)];
                    int s_vu = -1;
                    for (int s = 0; s < 3; ++s) {
                        if (nbf.v[s] == v && nbf.v[(s + 1) % 3] == u) {
                            s_vu = s;
                            break;
                        }
                    }
                    cur_f = nb;
                    cur_k = (s_vu + 1) % 3;
                }
            }
        }

        // Gather orphan points from visible faces and retire visible faces
        for (std::int32_t vf : vis_faces) {
            Face& f = faces[static_cast<std::size_t>(vf)];
            f.alive = false;
            for (std::int64_t pt : f.outside) {
                if (pt != apex && pt_stamp[static_cast<std::size_t>(pt)] != stamp_id) {
                    pt_stamp[static_cast<std::size_t>(pt)] = stamp_id;
                    orphans.push_back(pt);
                }
            }
            f.outside.clear();
        }

        // Create new cone faces along horizon
        const std::size_t h = horizon.size();
        const auto base_new = static_cast<std::int32_t>(faces.size());
        faces.resize(faces.size() + h);
        vis_stamp.resize(faces.size(), 0);

        for (std::size_t j = 0; j < h; ++j) {
            const std::int32_t nf_idx = base_new + static_cast<std::int32_t>(j);
            const std::int32_t next_nf = base_new + static_cast<std::int32_t>((j + 1) % h);
            const std::int32_t prev_nf = base_new + static_cast<std::int32_t>((j + h - 1) % h);
            const HorizonEdge& he = horizon[j];

            Face& nf = faces[static_cast<std::size_t>(nf_idx)];
            nf.v[0] = he.u;
            nf.v[1] = he.v;
            nf.v[2] = apex;
            // edges: 0: (u,v)->keep_face, 1: (v,apex)->next_nf, 2: (apex,u)->prev_nf
            nf.n[0] = he.keep_face;
            nf.n[1] = next_nf;
            nf.n[2] = prev_nf;
            nf.alive = true;

            faces[static_cast<std::size_t>(he.keep_face)].n[he.keep_edge_slot] = nf_idx;
        }

        // Redistribute orphan points to new cone faces
        for (std::int64_t pt : orphans) {
            std::int32_t best_f = -1;
            double best_d = 0.0;
            for (std::size_t j = 0; j < h; ++j) {
                const std::int32_t nf_idx = base_new + static_cast<std::int32_t>(j);
                const Face& nf = faces[static_cast<std::size_t>(nf_idx)];
                const double o = orient3d(pt3(nf.v[0]), pt3(nf.v[1]), pt3(nf.v[2]), pt3(pt));
                if (o < 0.0 && (-o > best_d || best_f < 0)) {
                    best_d = -o;
                    best_f = nf_idx;
                }
            }
            if (best_f >= 0) {
                assign_point(best_f, pt);
            }
        }

        for (std::size_t j = 0; j < h; ++j) {
            const std::int32_t nf_idx = base_new + static_cast<std::int32_t>(j);
            if (!faces[static_cast<std::size_t>(nf_idx)].outside.empty()) {
                active_stack.push_back(nf_idx);
            }
        }
    }

    // Collect final alive faces, unique vertices, surface area, and volume
    std::vector<std::uint8_t> used_vert(num_points_, 0);
    double total_area = 0.0;
    double total_vol6 = 0.0;
    for (const Face& f : faces) {
        if (!f.alive) continue;
        simplices_.push_back(f.v[0]);
        simplices_.push_back(f.v[1]);
        simplices_.push_back(f.v[2]);
        used_vert[static_cast<std::size_t>(f.v[0])] = 1;
        used_vert[static_cast<std::size_t>(f.v[1])] = 1;
        used_vert[static_cast<std::size_t>(f.v[2])] = 1;

        const double* p0 = pt3(f.v[0]);
        const double* p1 = pt3(f.v[1]);
        const double* p2 = pt3(f.v[2]);

        const double ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
        const double vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
        const double cx = uy * vz - uz * vy;
        const double cy = uz * vx - ux * vz;
        const double cz = ux * vy - uy * vx;
        total_area += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);

        const double ax = p0[0] - centroid[0], ay = p0[1] - centroid[1], az = p0[2] - centroid[2];
        const double bx = p1[0] - centroid[0], by = p1[1] - centroid[1], bz = p1[2] - centroid[2];
        const double dx = p2[0] - centroid[0], dy = p2[1] - centroid[1], dz = p2[2] - centroid[2];
        const double bcx = by * dz - bz * dy;
        const double bcy = bz * dx - bx * dz;
        const double bcz = bx * dy - by * dx;
        total_vol6 += ax * bcx + ay * bcy + az * bcz;
    }

    for (std::size_t i = 0; i < num_points_; ++i) {
        if (used_vert[i]) {
            vertices_.push_back(static_cast<std::int64_t>(i));
        }
    }
    area_ = total_area;
    volume_ = std::abs(total_vol6) / 6.0;
}

} // namespace slimcv::spatial
