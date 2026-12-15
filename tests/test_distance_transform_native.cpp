#include "slimcv/distance_transform.hpp"
#include "slimcv/expand_labels.hpp"
#include "slimcv/isotropic_morphology.hpp"
#include "slimcv/rolling_ball.hpp"
#include "slimcv/runtime.hpp"
#include "../src/parabolic_envelope_detail.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <class T>
void check_parabolic_vs_brute(
    const std::vector<T>& src,
    const std::vector<std::size_t>& shape,
    const std::vector<double>& sampling,
    bool lower,
    double scale) {
    const std::size_t ndim = shape.size();
    std::size_t count = 1;
    for (std::size_t s : shape) count *= s;

    std::vector<T> actual(count, T(0));
    slimcv::parabolic_envelope_nd_into(src.data(), actual.data(), shape, sampling, lower, scale);

    std::vector<T> inplace(src);
    slimcv::parabolic_envelope_nd_into(inplace.data(), inplace.data(), shape, sampling, lower, scale);
    for (std::size_t i = 0; i < count; ++i) {
        assert(std::abs(double(actual[i]) - double(inplace[i])) < 1e-12);
    }

    auto coords = [&](std::size_t idx) {
        std::vector<std::size_t> c(ndim);
        for (std::size_t d = ndim; d-- > 0;) {
            c[d] = idx % shape[d];
            idx /= shape[d];
        }
        return c;
    };

    for (std::size_t i = 0; i < count; ++i) {
        const auto ci = coords(i);
        double best = lower ? std::numeric_limits<double>::infinity()
                            : -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < count; ++j) {
            const auto cj = coords(j);
            double q = 0.0;
            for (std::size_t d = 0; d < ndim; ++d) {
                const double sp = sampling.empty() ? 1.0 : sampling[d];
                const double diff = (double(ci[d]) - double(cj[d])) * sp;
                q += diff * diff;
            }
            const double cand = lower ? (double(src[j]) + scale * q) : (double(src[j]) - scale * q);
            if (lower ? (cand < best) : (cand > best)) {
                best = cand;
            }
        }
        const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
        assert(std::abs(double(actual[i]) - best) <= tol);
    }
}

void test_detail_primitives() {
    // 0 <= a < b < c < 65536
    assert(!slimcv::detail::parabolic_hidden_int(0, 2, 4, 0, 0, 0));
    // b raised high enough to be hidden by a=0 and c=4
    assert(slimcv::detail::parabolic_hidden_int(0, 2, 4, 0, 10, 0));
    // exact triple intersection at x = 2: a=0,b=2,c=4 -> b_cost=4?
    // (x-0)^2 at 2 is 4; (x-4)^2 at 2 is 4 -> b_cost = 4 ties at x=2 -> hidden (>=)
    assert(slimcv::detail::parabolic_hidden_int(0, 2, 4, 0, 4, 0));
    // Intersection of x^2 and (x-4)^2 is x=2
    assert(std::abs(slimcv::detail::parabolic_intersection(0, 4, 0.0, 0.0, 1.0) - 2.0) < 1e-12);
    // Scale 0 handling
    assert(slimcv::detail::parabolic_intersection(0, 4, 5.0, 3.0, 0.0) == -std::numeric_limits<double>::infinity());
    assert(slimcv::detail::parabolic_intersection(0, 4, 3.0, 5.0, 0.0) == std::numeric_limits<double>::infinity());
}

void test_parabolic_envelope() {
    std::vector<double> s1{3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0};
    check_parabolic_vs_brute(s1, {7}, {}, true, 0.5);
    check_parabolic_vs_brute(s1, {7}, {1.25}, false, 0.25);

    std::vector<float> s2(20);
    for (std::size_t i = 0; i < s2.size(); ++i) s2[i] = float((i * 7) % 11) - 3.0f;
    check_parabolic_vs_brute(s2, {4, 5}, {0.5, 1.5}, true, 0.4);
    check_parabolic_vs_brute(s2, {4, 5}, {0.5, 1.5}, false, 0.4);

    std::vector<double> s3(24);
    for (std::size_t i = 0; i < s3.size(); ++i) s3[i] = std::sin(0.7 * double(i));
    check_parabolic_vs_brute(s3, {2, 3, 4}, {1.0, 0.5, 2.0}, true, 1.0);
    check_parabolic_vs_brute(s3, {2, 3, 4}, {1.0, 0.5, 2.0}, false, 0.75);
}

void test_edt_and_5d() {
    // 5D uncapped rank test: (2, 2, 2, 2, 2) = 32 elements, single zero at (1, 1, 1, 1, 1)
    std::vector<std::size_t> shape5{2, 2, 2, 2, 2};
    std::vector<std::uint8_t> mask5(32, 1);
    mask5[31] = 0;
    std::vector<double> dist5(32);
    std::vector<std::int64_t> idx5(5 * 32);
    slimcv::distance_transform_edt_into(mask5.data(), shape5, {}, dist5.data(), idx5.data());
    assert(std::abs(dist5[0] - std::sqrt(5.0)) < 1e-12);
    assert(dist5[31] == 0.0);
    for (std::size_t d = 0; d < 5; ++d) {
        assert(idx5[d * 32 + 0] == 1);
    }

    // All-ones sentinel (-1, 0, ..., 0)
    std::vector<std::uint8_t> all_one(12, 1);
    std::vector<std::size_t> shape2{3, 4};
    std::vector<double> dist2(12);
    std::vector<std::int64_t> idx2(2 * 12);
    slimcv::distance_transform_edt_into(all_one.data(), shape2, {}, dist2.data(), idx2.data());
    assert(std::abs(dist2[0] - 1.0) < 1e-12);
    assert(std::abs(dist2[11] - std::sqrt(9.0 + 9.0)) < 1e-12);
    for (std::size_t i = 0; i < 12; ++i) {
        assert(idx2[i] == -1);
        assert(idx2[12 + i] == 0);
    }

    // Compare OpenMP workers=4 vs workers=1 on large enough volume (> 256K)
    std::vector<std::size_t> big_shape{64, 64, 64}; // 262144
    std::vector<std::uint8_t> big_mask(262144, 1);
    big_mask[0] = 0;
    big_mask[262143] = 0;
    big_mask[100000] = 0;
    std::vector<double> d_serial(262144), d_par(262144);
    std::vector<std::int64_t> i_serial(3 * 262144), i_par(3 * 262144);
    std::vector<double> sp_big{0.5, 1.0, 1.5};
    slimcv::distance_transform_edt_into(big_mask.data(), big_shape, sp_big, d_serial.data(), i_serial.data(), 1);
    slimcv::distance_transform_edt_into(big_mask.data(), big_shape, sp_big, d_par.data(), i_par.data(), 4);
    assert(d_serial == d_par);
    assert(i_serial == i_par);
}

void test_cdt_and_sdt() {
    std::vector<std::size_t> shape{4, 5};
    std::vector<std::uint8_t> mask(20, 1);
    mask[0] = 0;
    mask[19] = 0;

    std::vector<std::int32_t> l1(20);
    std::vector<std::int64_t> l1_idx(40);
    slimcv::distance_transform_cdt_into(mask.data(), shape, slimcv::CdtMetric::cityblock, l1.data(), l1_idx.data());
    assert(l1[0] == 0);
    assert(l1[4] == 3); // (0,4) -> (3,4) is 3 (closer than (0,0) which is 4)
    assert(l1[9] == 2); // (1,4) -> (3,4) is 2
    assert(l1[19] == 0);

    std::vector<std::int64_t> linf(20);
    std::vector<std::int64_t> linf_idx(40);
    slimcv::distance_transform_cdt_into(mask.data(), shape, slimcv::CdtMetric::chessboard, linf.data(), linf_idx.data());
    assert(linf[0] == 0);
    assert(linf[2 * 5 + 1] == 2); // max(2, 1) from (0,0) vs max(1, 3) from (3,4)
    assert(linf[0 * 5 + 4] == 3); // (0,4) -> (3,4) is 3

    // Signed distance transform
    std::vector<std::uint8_t> s_mask(25, 0);
    for (int r = 1; r <= 3; ++r) {
        for (int c = 1; c <= 3; ++c) {
            s_mask[static_cast<std::size_t>(r * 5 + c)] = 1;
        }
    }
    std::vector<double> sdt(25);
    std::vector<std::size_t> shape5x5{5, 5};
    slimcv::signed_distance_transform_into(s_mask.data(), shape5x5, {}, sdt.data());
    assert(sdt[2 * 5 + 2] == 2.0); // center (2,2) is 2 away from outside (0,2)/(2,0)/etc.
    assert(sdt[1 * 5 + 1] == 1.0); // border inside is 1 away from outside
    assert(sdt[0 * 5 + 2] == -1.0); // outside adjacent to inside
    assert(std::abs(sdt[0 * 5 + 0] - (-std::sqrt(2.0))) < 1e-12);
}

void test_refactored_expand_and_isotropic() {
    std::vector<std::uint16_t> labels{0, 5, 0, 0, 0, 9};
    std::vector<std::uint16_t> out(6);
    std::size_t shape[2]{2, 3};
    double spacing[2]{1.0, 1.0};
    slimcv::expand_labels_into(labels.data(), 6, 2, shape, spacing, 1.0, out.data(), 6);
    assert(out[0] == 5 && out[1] == 5 && out[2] == 5);
    assert(out[3] == 0 && out[4] == 5 && out[5] == 9);

    std::vector<std::uint8_t> img{0, 0, 0, 0, 1, 0, 0, 0, 0};
    std::vector<std::uint8_t> dil(9);
    std::size_t shape3[2]{3, 3};
    slimcv::isotropic_morphology_into(img.data(), 9, 2, shape3, spacing, 1.0, slimcv::IsotropicOperation::dilation, dil.data(), 9);
    assert(dil[1] == 1 && dil[3] == 1 && dil[4] == 1 && dil[5] == 1 && dil[7] == 1);
    assert(dil[0] == 0 && dil[2] == 0 && dil[6] == 0 && dil[8] == 0);
}

void test_rolling_ball_variants() {
    // 1. Linear ramp recovery by parabolic rolling ball (interior away from contact offset slope*R)
    std::vector<double> ramp(20 * 24);
    for (std::size_t r = 0; r < 20; ++r) {
        for (std::size_t c = 0; c < 24; ++c) {
            ramp[r * 24 + c] = 10.0 + 0.08 * double(r) + 0.1 * double(c);
        }
    }
    std::vector<double> bg(ramp.size());
    std::vector<std::size_t> shape_ramp{20, 24};
    slimcv::rolling_ball_parabolic_into(ramp.data(), bg.data(), shape_ramp, 15.0);
    for (std::size_t r = 2; r < 18; ++r) {
        for (std::size_t c = 2; c < 22; ++c) {
            assert(std::abs(bg[r * 24 + c] - ramp[r * 24 + c]) < 1e-9);
        }
    }

    // 2. Spike suppression on flat background
    std::vector<float> spiked(32 * 32, 10.0f);
    spiked[16 * 32 + 16] = 100.0f;
    std::vector<float> bg_p(spiked.size()), bg_f(spiked.size());
    std::vector<std::size_t> shape32{32, 32};
    slimcv::rolling_ball_parabolic_into(spiked.data(), bg_p.data(), shape32, 25.0);
    slimcv::rolling_ball_fast_into(spiked.data(), bg_f.data(), shape32, 25.0, 2);
    // Over a 1-pixel spike, a ball of radius R=25 rises by ~1/(2R) = 0.02 above 10.0.
    assert(std::abs(bg_p[16 * 32 + 16] - 10.02f) < 1e-4f);
    assert(std::abs(bg_f[16 * 32 + 16] - 10.0f) < 0.25f);

    // 3. Exact rolling_ball wide row (exercises AVX2 path if available)
    std::vector<float> wide_in(12 * 35);
    for (std::size_t i = 0; i < wide_in.size(); ++i) {
        wide_in[i] = float(i % 13) * 0.5f;
    }
    slimcv::RollingBallGeometry g{{12, 35}, {35 * 4, 4}, {}};
    auto rb_out = slimcv::rolling_ball(wide_in.data(), g, static_cast<const float*>(nullptr), 3.0);
    assert(rb_out.size() == wide_in.size());
    for (std::size_t i = 0; i < rb_out.size(); ++i) {
        assert(rb_out[i] <= wide_in[i] + 1e-6f);
    }
}

} // namespace

int main() {
    test_detail_primitives();
    test_parabolic_envelope();
    test_edt_and_5d();
    test_cdt_and_sdt();
    test_refactored_expand_and_isotropic();
    test_rolling_ball_variants();
    return 0;
}
