#include "slimcv/tomography_3d.hpp"
#include "slimcv/radiomics.hpp"
#include "slimcv/vlad.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("test_tomo_rad_native failed: ") + msg);
    }
}

void require_near(double a, double b, double tol, const char* msg) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            std::string("test_tomo_rad_native failed: ") + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) +
            ", diff=" + std::to_string(std::abs(a - b)) + ")");
    }
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), "dot size mismatch");
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    require(a.size() == b.size() && !a.empty(), "pearson size mismatch");
    const double n = static_cast<double>(a.size());
    const double ma = std::accumulate(a.begin(), a.end(), 0.0) / n;
    const double mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
    double num = 0.0, da = 0.0, db = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = a[i] - ma;
        const double vb = b[i] - mb;
        num += va * vb;
        da += va * va;
        db += vb * vb;
    }
    return num / std::sqrt(da * db);
}

void test_cone_beam_adjoint() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.5, 2.0);

    const std::array<slimcv::ConeBeamGeometry, 3> geoms{{
        {5, 10, 11, {7, 8, 9}, 50.0, 100.0},
        {4, 4, 8, {1, 6, 6}, 30.0, 60.0},
        {10, 16, 16, {12, 12, 12}, 200.0, 400.0},
    }};

    for (const auto& geom : geoms) {
        std::vector<double> angles(geom.n_angles);
        for (std::size_t k = 0; k < geom.n_angles; ++k) {
            angles[k] = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(geom.n_angles) + 0.13;
        }
        const std::size_t vol_sz = geom.volume_shape[0] * geom.volume_shape[1] * geom.volume_shape[2];
        const std::size_t proj_sz = geom.n_angles * geom.det_v * geom.det_u;

        std::vector<double> x(vol_sz), y(proj_sz), ax(proj_sz), aty(vol_sz);
        for (double& v : x) v = dist(rng);
        for (double& v : y) v = dist(rng);

        slimcv::cone_beam_forward_3d(x.data(), angles.data(), geom, ax.data());
        slimcv::cone_beam_adjoint_3d(y.data(), angles.data(), geom, aty.data());

        const double lhs = dot(ax, y);
        const double rhs = dot(x, aty);
        require_near(lhs, rhs, 1e-11, "<Ax, y> == <x, A^T y>");
    }
}

void test_fdk_and_cgls_3d() {
    const std::size_t nz = 20, ny = 20, nx = 20;
    const std::size_t n_ang = 48, dv = 40, du = 40;
    slimcv::ConeBeamGeometry geom;
    geom.n_angles = n_ang;
    geom.det_v = dv;
    geom.det_u = du;
    geom.volume_shape = {nz, ny, nx};
    geom.dso = 200.0;
    geom.dsd = 400.0;

    std::vector<double> angles(n_ang);
    for (std::size_t k = 0; k < n_ang; ++k) {
        angles[k] = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(n_ang);
    }

    std::vector<double> phantom(nz * ny * nx, 0.0);
    const double cz = 0.5 * (nz - 1);
    const double cy = 0.5 * (ny - 1);
    const double cx = 0.5 * (nx - 1);
    for (std::size_t iz = 0; iz < nz; ++iz) {
        const double z = static_cast<double>(iz) - cz;
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double y = static_cast<double>(iy) - cy;
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = static_cast<double>(ix) - cx;
                const double d1 = (x - 1.5) * (x - 1.5) + (y + 1.0) * (y + 1.0) + z * z;
                if (d1 <= 25.0) {
                    phantom[(iz * ny + iy) * nx + ix] = 1.0;
                }
            }
        }
    }

    std::vector<double> projs(n_ang * dv * du, 0.0);
    slimcv::cone_beam_forward_3d(phantom.data(), angles.data(), geom, projs.data());

    for (auto filt : {slimcv::ConeBeamFilter::ramp,
                      slimcv::ConeBeamFilter::shepp_logan,
                      slimcv::ConeBeamFilter::cosine,
                      slimcv::ConeBeamFilter::hann}) {
        const auto rec_fdk = slimcv::iradon_fdk_3d(projs.data(), angles.data(), geom, filt);
        require(rec_fdk.size() == phantom.size(), "FDK output size");
        const double corr = pearson(rec_fdk, phantom);
        require(corr > 0.88, "FDK correlation with phantom");
    }

    // Quantitative check at sphere center with ramp filter
    const auto rec_ramp = slimcv::iradon_fdk_3d(projs.data(), angles.data(), geom, slimcv::ConeBeamFilter::ramp);
    const double center_val = rec_ramp[(10 * ny + 9) * nx + 11];
    require(center_val > 0.7 && center_val < 1.3, "FDK ramp quantitative center value");

    // Float32 FDK parity
    std::vector<float> projs_f32(projs.size());
    for (std::size_t i = 0; i < projs.size(); ++i) {
        projs_f32[i] = static_cast<float>(projs[i]);
    }
    const auto rec_ramp_f32 = slimcv::iradon_fdk_3d(projs_f32.data(), angles.data(), geom, slimcv::ConeBeamFilter::ramp);
    double max_diff = 0.0;
    for (std::size_t i = 0; i < rec_ramp.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(rec_ramp[i] - rec_ramp_f32[i]));
    }
    require(max_diff < 1e-4, "FDK f32 vs f64 parity");

    // CGLS 3D
    const auto rec_cgls0 = slimcv::iradon_cgls_3d(projs.data(), angles.data(), geom, 0, 0.0);
    for (double v : rec_cgls0) require(v == 0.0, "CGLS num_iter=0 returns zeros");

    const auto rec_cgls = slimcv::iradon_cgls_3d(projs.data(), angles.data(), geom, 12, 0.0);
    require(pearson(rec_cgls, phantom) > 0.94, "CGLS correlation with phantom");

    std::vector<double> ax(projs.size());
    slimcv::cone_beam_forward_3d(rec_cgls.data(), angles.data(), geom, ax.data());
    double res_sq = 0.0, b_sq = 0.0;
    for (std::size_t i = 0; i < projs.size(); ++i) {
        const double d = ax[i] - projs[i];
        res_sq += d * d;
        b_sq += projs[i] * projs[i];
    }
    require(std::sqrt(res_sq / b_sq) < 0.15, "CGLS relative residual");

    const auto rec_cgls_damped = slimcv::iradon_cgls_3d(projs_f32.data(), angles.data(), geom, 10, 0.5);
    require(pearson(rec_cgls_damped, phantom) > 0.90, "CGLS damped f32 correlation");
}

void test_radiomics_2d_exact() {
    // 3x3 image with values already in {0, 1, 2} and levels=3:
    // [0, 0, 1]
    // [0, 1, 1]
    // [2, 2, 2]
    const std::vector<double> img{
        0, 0, 1,
        0, 1, 1,
        2, 2, 2,
    };
    const std::array<std::size_t, 2> shape{3, 3};

    // --- GLRLM ---
    // Hand-traced runs over 4 directions {(0,1), (1,0), (1,1), (1,-1)}:
    // (0,1): row0: (0,2),(1,1); row1: (0,1),(1,2); row2: (2,3)
    // (1,0): col0: (0,2),(2,1); col1: (0,1),(1,1),(2,1); col2: (1,2),(2,1)
    // (1,1): diag: (0,1),(1,1),(2,1) | (0,1),(1,1) | (1,1) | (0,1),(2,1) | (2,1)
    // (1,-1): anti-diag: (0,1) | (0,1),(0,1) | (1,1),(1,1),(2,1) | (1,1),(2,1) | (2,1)
    // Matrix (3 x 3) [level, len-1]:
    // lvl 0: len1=5, len2=2, len3=0  (sum=7, voxels=5+4=9)
    // lvl 1: len1=6, len2=2, len3=0  (sum=8, voxels=6+4=10? wait check: 4*3=12 total? Wait: lvl0=3 px*4=12, lvl1=3 px*4=12, lvl2=3 px*4=12)
    // Let's verify in test against brute-force or exact counts:
    // Wait: (1,1) has (0,0)->(1,1)->(2,2) => (0,1),(1,1),(2,1)
    //       (0,1)->(1,2) => (0,1),(1,1); (0,2) => (1,1); (1,0)->(2,1) => (0,1),(2,1); (2,0) => (2,1) -> lvl0: 3, lvl1: 3, lvl2: 3 -> sum=9? Yes!
    //       (1,-1): (0,0)=>(0,1); (0,1)->(1,0)=>(0,2); (0,2)->(1,1)->(2,0)=>(1,2),(2,1); (1,2)->(2,1)=>(1,1),(2,1); (2,2)=>(2,1)
    //       Aha! (0,1)->(1,0) is run of length 2 for lvl 0! And (0,2)->(1,1) is run of length 2 for lvl 1!
    //       So lvl0: len1=4, len2=3, len3=0 (4+6=10? wait: 2+2+1+1+1+1+2 = 4 len1? (0,1): len2,len1 -> 1 len1, 1 len2; (1,0): len2, len1 -> 1 len1, 1 len2; (1,1): 3 len1; (1,-1): 1 len1, 1 len2 -> total len1 = 6, len2 = 3 -> 6+6=12!)
    //       lvl1: len1=5? (0,1): len1, len2; (1,0): len1, len2; (1,1): 3 len1; (1,-1): len2, len1 -> total len1 = 6, len2 = 3 -> 6+6=12!
    //       lvl2: (0,1): len3; (1,0): 3 len1; (1,1): 3 len1; (1,-1): 3 len1 -> total len1 = 9, len3 = 1 -> 9+3=12!
    const auto glrlm = slimcv::radiomics_glrlm(img.data(), shape, nullptr, 3);
    require(glrlm.levels == 3 && glrlm.max_run_length == 3, "GLRLM shape");
    const std::vector<double> expected_glrlm{
        6, 3, 0,
        6, 3, 0,
        9, 0, 1,
    };
    for (std::size_t i = 0; i < expected_glrlm.size(); ++i) {
        require_near(glrlm.matrix[i], expected_glrlm[i], 1e-12, "GLRLM matrix entry");
    }
    const double ns = 28.0;
    require_near(glrlm.sre, (21.0 + 6.0 / 4.0 + 1.0 / 9.0) / ns, 1e-12, "GLRLM SRE");
    require_near(glrlm.lre, (21.0 + 6.0 * 4.0 + 1.0 * 9.0) / ns, 1e-12, "GLRLM LRE");
    require_near(glrlm.gln, (9.0 * 9.0 + 9.0 * 9.0 + 10.0 * 10.0) / ns, 1e-12, "GLRLM GLN");
    require_near(glrlm.rln, (21.0 * 21.0 + 6.0 * 6.0 + 1.0 * 1.0) / ns, 1e-12, "GLRLM RLN");
    require_near(glrlm.rp, ns / (4.0 * 9.0), 1e-12, "GLRLM RP");

    // --- GLSZM (8-connected) ---
    // lvl 0: {(0,0),(0,1),(1,0)} -> 1 zone of size 3
    // lvl 1: {(0,2),(1,1),(1,2)} -> 1 zone of size 3
    // lvl 2: {(2,0),(2,1),(2,2)} -> 1 zone of size 3
    const auto glszm = slimcv::radiomics_glszm(img.data(), shape, nullptr, 3);
    require(glszm.levels == 3 && glszm.max_zone_size == 3, "GLSZM shape");
    const std::vector<double> expected_glszm{
        0, 0, 1,
        0, 0, 1,
        0, 0, 1,
    };
    for (std::size_t i = 0; i < expected_glszm.size(); ++i) {
        require_near(glszm.matrix[i], expected_glszm[i], 1e-12, "GLSZM matrix entry");
    }
    require_near(glszm.sze, 1.0 / 9.0, 1e-12, "GLSZM SZE");
    require_near(glszm.lze, 9.0, 1e-12, "GLSZM LZE");
    require_near(glszm.gln, 1.0, 1e-12, "GLSZM GLN");
    require_near(glszm.zsn, 3.0, 1e-12, "GLSZM ZSN");
    require_near(glszm.zp, 3.0 / 9.0, 1e-12, "GLSZM ZP");

    // --- NGTDM (1-based gray levels {1, 2, 3}, distance=1) ---
    // 1-based image:
    // [1, 1, 2]
    // [1, 2, 2]
    // [3, 3, 3]
    // (0,0)=1, nbs={1,1,2} -> avg=4/3, diff=1/3
    // (0,1)=1, nbs={1,2,1,2,2} -> avg=8/5, diff=3/5
    // (1,0)=1, nbs={1,1,2,3,3} -> avg=10/5=2, diff=1
    //   => s[0] = 1/3 + 3/5 + 1 = 29/15
    // (0,2)=2, nbs={1,2,2} -> avg=5/3, diff=1/3
    // (1,1)=2, nbs={1,1,2,1,2,3,3,3} -> avg=16/8=2, diff=0
    // (1,2)=2, nbs={1,2,2,3,3} -> avg=11/5, diff=1/5
    //   => s[1] = 1/3 + 0 + 1/5 = 8/15
    // (2,0)=3, nbs={1,2,3} -> avg=6/3=2, diff=1
    // (2,1)=3, nbs={1,2,2,3,3} -> avg=11/5, diff=4/5
    // (2,2)=3, nbs={2,2,3} -> avg=7/3, diff=2/3
    //   => s[2] = 1 + 4/5 + 2/3 = 37/15
    const auto ngtdm = slimcv::radiomics_ngtdm(img.data(), shape, nullptr, 3, 1);
    require(ngtdm.levels == 3, "NGTDM levels");
    const std::array<double, 3> exp_s{29.0 / 15.0, 8.0 / 15.0, 37.0 / 15.0};
    for (std::size_t i = 0; i < 3; ++i) {
        require_near(ngtdm.p[i], 1.0 / 3.0, 1e-12, "NGTDM p");
        require_near(ngtdm.s[i], exp_s[i], 1e-12, "NGTDM s");
    }
    const double ps = (exp_s[0] + exp_s[1] + exp_s[2]) / 3.0;
    require_near(ngtdm.coarseness, 1.0 / ps, 1e-12, "NGTDM coarseness");
    require(ngtdm.contrast > 0.0 && ngtdm.busyness > 0.0 &&
            ngtdm.complexity > 0.0 && ngtdm.strength > 0.0,
            "NGTDM positive texture features");
}

void test_radiomics_3d_and_mask() {
    // 3x3x3 image: diagonal voxels (0,0,0), (1,1,1), (2,2,2) have value 1, rest 0
    std::vector<double> vol(27, 0.0);
    vol[0 * 9 + 0 * 3 + 0] = 1.0;
    vol[1 * 9 + 1 * 3 + 1] = 1.0;
    vol[2 * 9 + 2 * 3 + 2] = 1.0;
    const std::array<std::size_t, 3> shape{3, 3, 3};

    const auto glszm = slimcv::radiomics_glszm(vol.data(), shape, nullptr, 2);
    // 26-connectivity: the three diagonal 1-voxels form ONE zone of size 3!
    require(glszm.max_zone_size >= 3, "3D GLSZM max_zone_size");
    require_near(glszm.matrix[1 * glszm.max_zone_size + (3 - 1)], 1.0, 1e-12,
                 "3D GLSZM 26-connected diagonal zone");

    const auto glrlm = slimcv::radiomics_glrlm(vol.data(), shape, nullptr, 2);
    // Total weighted voxels across 13 directions must equal 13 * 27
    double weighted_sum = 0.0;
    for (std::size_t i = 0; i < glrlm.levels; ++i) {
        for (std::size_t j = 0; j < glrlm.max_run_length; ++j) {
            weighted_sum += static_cast<double>(j + 1) * glrlm.matrix[i * glrlm.max_run_length + j];
        }
    }
    require_near(weighted_sum, 13.0 * 27.0, 1e-12, "3D GLRLM 13-dir voxel conservation");

    // Masked constant ROI
    std::vector<std::uint8_t> mask(27, 1);
    mask[0] = 0;
    mask[13] = 0;
    mask[26] = 0;
    const auto ngtdm_flat = slimcv::radiomics_ngtdm(vol.data(), shape, mask.data(), 4, 1);
    require_near(ngtdm_flat.coarseness, 1e6, 1e-6, "Flat masked ROI coarseness");
    require_near(ngtdm_flat.contrast, 0.0, 1e-12, "Flat masked ROI contrast");

    // Empty mask
    std::vector<std::uint8_t> empty_mask(27, 0);
    const auto glrlm_empty = slimcv::radiomics_glrlm(vol.data(), shape, empty_mask.data(), 4);
    require_near(glrlm_empty.rp, 0.0, 1e-12, "Empty mask GLRLM");
}

void test_vlad() {
    // K=2, D=2, N=3
    const std::vector<double> codebook{
        0.0, 0.0,
        10.0, 10.0,
    };
    const std::vector<double> descriptors{
        1.0, 0.0,    // nearest 0 -> residual (1, 0)
        0.0, 4.0,    // nearest 0 -> residual (0, 4)
        11.0, 10.0,  // nearest 1 -> residual (1, 0)
    };

    const auto raw = slimcv::vlad_encode(
        descriptors.data(), 3, codebook.data(), 2, 2, false, false, false);
    require(raw.size() == 4, "VLAD raw size");
    require_near(raw[0], 1.0, 1e-12, "VLAD raw[0]");
    require_near(raw[1], 4.0, 1e-12, "VLAD raw[1]");
    require_near(raw[2], 1.0, 1e-12, "VLAD raw[2]");
    require_near(raw[3], 0.0, 1e-12, "VLAD raw[3]");

    // With power_norm + intra_norm + l2_norm:
    // after power_norm: [1, 2, 1, 0]
    // after intra_norm: [1/sqrt(5), 2/sqrt(5), 1, 0]
    // after l2_norm: divide by sqrt(2)
    const auto full = slimcv::vlad_encode(
        descriptors.data(), 3, codebook.data(), 2, 2, true, true, true);
    const double inv_s10 = 1.0 / std::sqrt(10.0);
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    require_near(full[0], inv_s10, 1e-12, "VLAD full[0]");
    require_near(full[1], 2.0 * inv_s10, 1e-12, "VLAD full[1]");
    require_near(full[2], inv_s2, 1e-12, "VLAD full[2]");
    require_near(full[3], 0.0, 1e-12, "VLAD full[3]");
    require_near(dot(full, full), 1.0, 1e-12, "VLAD global L2 norm");

    // Empty descriptors
    const auto empty = slimcv::vlad_encode(
        static_cast<const double*>(nullptr), 0, codebook.data(), 2, 2, true, true, true);
    require(empty.size() == 4 && dot(empty, empty) == 0.0, "VLAD empty descriptors");

    // High-K KDTree branch (K=80, D=8) vs float32 parity
    std::mt19937 rng(7);
    std::normal_distribution<double> gauss(0.0, 1.0);
    const std::size_t K = 80, D = 8, N = 200;
    std::vector<double> cb64(K * D), desc64(N * D);
    for (double& v : cb64) v = gauss(rng);
    for (double& v : desc64) v = gauss(rng);
    std::vector<float> cb32(cb64.size()), desc32(desc64.size());
    for (std::size_t i = 0; i < cb64.size(); ++i) cb32[i] = static_cast<float>(cb64[i]);
    for (std::size_t i = 0; i < desc64.size(); ++i) desc32[i] = static_cast<float>(desc64[i]);

    const auto v64 = slimcv::vlad_encode(desc64.data(), N, cb64.data(), K, D, true, true, true);
    const auto v32 = slimcv::vlad_encode(desc32.data(), N, cb32.data(), K, D, true, true, true);
    require_near(dot(v64, v64), 1.0, 1e-12, "VLAD high-K norm");
    double max_err = 0.0;
    for (std::size_t i = 0; i < v64.size(); ++i) {
        max_err = std::max(max_err, std::abs(v64[i] - v32[i]));
    }
    require(max_err < 1e-4, "VLAD f32 vs f64 parity");
}

}  // namespace

int main() {
    slimcv::set_num_threads(1);
    test_cone_beam_adjoint();
    test_fdk_and_cgls_3d();
    test_radiomics_2d_exact();
    test_radiomics_3d_and_mask();
    test_vlad();

    slimcv::set_num_threads(2);
    test_cone_beam_adjoint();
    test_vlad();
    slimcv::set_num_threads(1);

    std::cout << "test_tomo_rad_native passed\n";
    return 0;
}
