#include "slimcv/euler_number.hpp"
#include "slimcv/feature_affine_cov.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/medial_axis_3d.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/topology_persistence.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

bool approx_eq(double a, double b, double tol = 1e-9) {
    if (std::isinf(a) && std::isinf(b)) {
        return (a > 0) == (b > 0);
    }
    return std::abs(a - b) <= tol;
}

std::int64_t compute_euler(const std::uint8_t* bin, std::span<const std::size_t> shape) {
    const bool volume = (shape.size() == 3);
    const std::size_t d = volume ? shape[0] : 1;
    const std::size_t h = volume ? shape[1] : shape[0];
    const std::size_t w = volume ? shape[2] : shape[1];
    const std::size_t pd = volume ? d + 2 : 1;
    const std::size_t ph = h + 2;
    const std::size_t pw = w + 2;
    std::vector<std::uint8_t> padded(pd * ph * pw, 0);
    for (std::size_t z = 0; z < d; ++z) {
        const std::size_t dz = volume ? z + 1 : 0;
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                padded[(dz * ph + (r + 1)) * pw + (c + 1)] = bin[(z * h + r) * w + c] ? 1 : 0;
            }
        }
    }
    return slimcv::euler_number(slimcv::EulerInput{padded.data(), pd, ph, pw}, volume, 0, 1);
}

void test_persistent_homology_2d() {
    // 1. Empty image
    {
        const std::array<std::size_t, 2> sh{0, 5};
        const auto res = slimcv::persistent_homology_cubical(nullptr, sh);
        require(res.size() == 2, "2D empty should return 2 dims");
        require(res[0].empty() && res[1].empty(), "2D empty diagrams should be empty");
    }

    // 2. Constant image: 1 essential H0 component, no H1
    {
        std::vector<double> img(16, 3.5);
        const std::array<std::size_t, 2> sh{4, 4};
        const auto res = slimcv::persistent_homology_cubical(img.data(), sh);
        require(res.size() == 2, "2D constant should return 2 dims");
        require(res[0].size() == 1, "2D constant H0 should have 1 pair");
        require(approx_eq(res[0][0].birth, 3.5) && std::isinf(res[0][0].death), "2D constant H0 essential");
        require(res[1].empty(), "2D constant H1 should be empty");
    }

    // 3. Concentric rings (sublevel 0 = ring, 1 = background/hole)
    {
        const std::size_t H = 9, W = 9;
        std::vector<double> img(H * W, 1.0);
        auto draw_rect = [&](std::size_t r0, std::size_t r1, std::size_t c0, std::size_t c1, double val) {
            for (std::size_t r = r0; r <= r1; ++r) {
                for (std::size_t c = c0; c <= c1; ++c) {
                    img[r * W + c] = val;
                }
            }
        };
        draw_rect(0, 8, 0, 8, 0.0);
        draw_rect(1, 7, 1, 7, 1.0);
        draw_rect(2, 6, 2, 6, 0.0);
        draw_rect(3, 5, 3, 5, 2.0); // deeper barrier in inner hole

        const std::array<std::size_t, 2> sh{H, W};
        const auto res = slimcv::persistent_homology_cubical(img.data(), sh);
        require(res.size() == 2, "2D rings should return 2 dims");
        require(res[0].size() == 2 &&
                approx_eq(res[0][0].birth, 0.0) && approx_eq(res[0][0].death, 1.0) &&
                approx_eq(res[0][1].birth, 0.0) && std::isinf(res[0][1].death),
                "2D rings H0 mismatch");
        require(res[1].size() == 2, "2D rings H1 should have 2 loops");
        require(approx_eq(res[1][0].birth, 0.0) && approx_eq(res[1][0].death, 1.0), "2D ring 1 H1 mismatch");
        require(approx_eq(res[1][1].birth, 0.0) && approx_eq(res[1][1].death, 2.0), "2D ring 2 H1 mismatch");

        const auto filtered = slimcv::persistent_homology_cubical(img.data(), sh, 1, 1.5);
        require(filtered[1].size() == 1 && approx_eq(filtered[1][0].death, 2.0), "threshold filter mismatch");

        const auto dim0_only = slimcv::persistent_homology_cubical(img.data(), sh, 0, 0.0);
        require(dim0_only.size() == 1 && dim0_only[0].size() == 2, "max_dim=0 mismatch");
    }

    // 4. Two minima separated by a saddle
    {
        std::vector<double> img{
            0.0, 0.4, 0.1,
            0.9, 0.9, 0.9,
            0.9, 0.9, 0.9
        };
        const std::array<std::size_t, 2> sh{3, 3};
        const auto res = slimcv::persistent_homology_cubical(img.data(), sh);
        require(res[0].size() == 2, "two minima H0 should have 2 pairs");
        require(approx_eq(res[0][0].birth, 0.0) && std::isinf(res[0][0].death), "essential minimum");
        require(approx_eq(res[0][1].birth, 0.1) && approx_eq(res[0][1].death, 0.4), "merged minimum");
        require(res[1].empty(), "no loops");
    }
}

void test_persistent_homology_3d_and_betti_consistency() {
    // 1. Hollow 3x3x3 shell around (1,1,1) = 1.0 (rest = 0.0)
    {
        const std::size_t D = 3, H = 3, W = 3;
        std::vector<double> vol(D * H * W, 0.0);
        vol[(1 * H + 1) * W + 1] = 1.0;
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto res = slimcv::persistent_homology_cubical(vol.data(), sh);
        require(res.size() == 3, "3D should return 3 dims");
        require(res[0].size() == 1 && approx_eq(res[0][0].birth, 0.0) && std::isinf(res[0][0].death), "3D shell H0");
        require(res[1].empty(), "3D shell H1 should be empty");
        require(res[2].size() == 1 && approx_eq(res[2][0].birth, 0.0) && approx_eq(res[2][0].death, 1.0), "3D shell H2");
    }

    // 2. 6-face-neighbors around (1,1,1) = 1.5 (all other 20 voxels = 1.5, 6 face neighbors = 0.0)
    {
        const std::size_t D = 3, H = 3, W = 3;
        std::vector<double> vol(D * H * W, 1.5);
        auto set0 = [&](std::size_t z, std::size_t y, std::size_t x) {
            vol[(z * H + y) * W + x] = 0.0;
        };
        set0(0, 1, 1); set0(2, 1, 1);
        set0(1, 0, 1); set0(1, 2, 1);
        set0(1, 1, 0); set0(1, 1, 2);
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto res = slimcv::persistent_homology_cubical(vol.data(), sh);
        require(res[0].size() == 1, "6-face shell H0");
        require(res[1].empty(), "6-face shell H1");
        require(res[2].size() == 1 && approx_eq(res[2][0].birth, 0.0) && approx_eq(res[2][0].death, 1.5),
                "6-face shell encloses central cavity in T-construction");
    }

    // 3. 3D solid block with tunnel punched through Z -> H1 = [(0, 1)], H2 = []
    {
        const std::size_t D = 4, H = 5, W = 5;
        std::vector<double> vol(D * H * W, 0.0);
        for (std::size_t z = 0; z < D; ++z) {
            vol[(z * H + 2) * W + 2] = 1.0;
        }
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto res = slimcv::persistent_homology_cubical(vol.data(), sh);
        require(res[0].size() == 1, "tunnel H0");
        require(res[1].size() == 1 && approx_eq(res[1][0].birth, 0.0) && approx_eq(res[1][0].death, 1.0),
                "tunnel H1");
        require(res[2].empty(), "tunnel H2");
    }

    // 4. Two cavities of heights 1.0 and 2.5 inside 0.0 volume
    {
        const std::size_t D = 5, H = 5, W = 7;
        std::vector<double> vol(D * H * W, 0.0);
        vol[(2 * H + 2) * W + 1] = 1.0;
        vol[(2 * H + 2) * W + 5] = 2.5;
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto res = slimcv::persistent_homology_cubical(vol.data(), sh);
        require(res[2].size() == 2, "two cavities H2");
        require(approx_eq(res[2][0].birth, 0.0) && approx_eq(res[2][0].death, 1.0), "cavity 1");
        require(approx_eq(res[2][1].birth, 0.0) && approx_eq(res[2][1].death, 2.5), "cavity 2");
    }

    // 5. Cross-check betti_numbers vs Euler-Poincare AND vs persistent_homology(1 - B)
    std::uint32_t rng = 123456789u;
    auto next_bit = [&]() -> std::uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<std::uint8_t>((rng >> 28) & 1u);
    };

    for (int trial = 0; trial < 10; ++trial) {
        const std::size_t H = 8, W = 9;
        std::vector<std::uint8_t> bin(H * W);
        std::vector<double> sub(H * W);
        for (std::size_t i = 0; i < H * W; ++i) {
            bin[i] = next_bit();
            sub[i] = bin[i] ? 0.0 : 1.0;
        }
        const std::array<std::size_t, 2> sh{H, W};
        const auto betti = slimcv::betti_numbers_binary(bin.data(), sh);
        const auto chi = compute_euler(bin.data(), sh);
        require(betti.size() == 2, "2D betti len");
        require(betti[0] - betti[1] == chi, "2D Euler-Poincare mismatch");

        const auto ph = slimcv::persistent_homology_cubical(sub.data(), sh);
        for (std::size_t k = 0; k < 2; ++k) {
            std::int64_t alive = 0;
            for (const auto& p : ph[k]) {
                if (p.birth <= 0.5 && p.death > 0.5) {
                    ++alive;
                }
            }
            require(alive == betti[k], "2D Betti != PH count at t=0.5");
        }
    }

    for (int trial = 0; trial < 8; ++trial) {
        const std::size_t D = 5, H = 5, W = 5;
        std::vector<std::uint8_t> bin(D * H * W);
        std::vector<double> sub(D * H * W);
        for (std::size_t i = 0; i < D * H * W; ++i) {
            bin[i] = next_bit();
            sub[i] = bin[i] ? 0.0 : 1.0;
        }
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto betti = slimcv::betti_numbers_binary(bin.data(), sh);
        const auto chi = compute_euler(bin.data(), sh);
        require(betti.size() == 3, "3D betti len");
        require(betti[0] - betti[1] + betti[2] == chi, "3D Euler-Poincare mismatch");

        const auto ph = slimcv::persistent_homology_cubical(sub.data(), sh);
        for (std::size_t k = 0; k < 3; ++k) {
            std::int64_t alive = 0;
            for (const auto& p : ph[k]) {
                if (p.birth <= 0.5 && p.death > 0.5) {
                    ++alive;
                }
            }
            require(alive == betti[k], "3D Betti != PH count at t=0.5");
        }
    }

    // Error handling checks
    bool threw = false;
    try {
        const double bad = std::numeric_limits<double>::quiet_NaN();
        const std::array<std::size_t, 2> sh{1, 1};
        (void)slimcv::persistent_homology_cubical(&bad, sh);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "NaN should throw invalid_argument");
}

void test_medial_axis_3d() {
    // 1. Empty volume
    {
        slimcv::medial_axis_3d_into(nullptr, 0, 4, 4, nullptr, nullptr);
    }

    // 2. Solid 7x7x7 block inside 9x9x9 padded volume
    {
        const std::size_t D = 9, H = 9, W = 9;
        std::vector<std::uint8_t> vol(D * H * W, 0);
        for (std::size_t z = 1; z <= 7; ++z) {
            for (std::size_t y = 1; y <= 7; ++y) {
                for (std::size_t x = 1; x <= 7; ++x) {
                    vol[(z * H + y) * W + x] = 1;
                }
            }
        }
        std::vector<std::uint8_t> skel(D * H * W, 0);
        std::vector<double> dist(D * H * W, 0.0);
        slimcv::medial_axis_3d_into(vol.data(), D, H, W, skel.data(), dist.data());

        std::size_t skel_count = 0;
        for (std::size_t i = 0; i < D * H * W; ++i) {
            if (skel[i]) {
                require(vol[i] != 0, "skeleton must be subset of foreground");
                ++skel_count;
            }
        }
        require(skel_count > 0 && skel_count < 7 * 7 * 7, "skeleton must thin solid block");
        require(approx_eq(dist[(4 * H + 4) * W + 4], 4.0), "center EDT distance should be 4.0");
        require(approx_eq(dist[0], 0.0), "background EDT distance should be 0.0");

        const std::array<std::size_t, 3> sh{D, H, W};
        const auto b_orig = slimcv::betti_numbers_binary(vol.data(), sh);
        const auto b_skel = slimcv::betti_numbers_binary(skel.data(), sh);
        require(b_orig == b_skel, "3D medial axis must preserve Betti numbers on solid block");
    }

    // 3. Hollow 3D shell (preserves cavity b2=1)
    {
        const std::size_t D = 9, H = 9, W = 9;
        std::vector<std::uint8_t> vol(D * H * W, 0);
        for (std::size_t z = 1; z <= 7; ++z) {
            for (std::size_t y = 1; y <= 7; ++y) {
                for (std::size_t x = 1; x <= 7; ++x) {
                    if (z < 3 || z > 5 || y < 3 || y > 5 || x < 3 || x > 5) {
                        vol[(z * H + y) * W + x] = 1;
                    }
                }
            }
        }
        std::vector<std::uint8_t> skel(D * H * W, 0);
        slimcv::medial_axis_3d_into(vol.data(), D, H, W, skel.data(), nullptr);
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto b_orig = slimcv::betti_numbers_binary(vol.data(), sh);
        const auto b_skel = slimcv::betti_numbers_binary(skel.data(), sh);
        require(b_orig == (std::vector<std::int64_t>{1, 0, 1}), "orig shell betti");
        require(b_skel == b_orig, "3D medial axis must preserve hollow cavity");
    }

    // 4. 3D thick ring (preserves loop b1=1)
    {
        const std::size_t D = 5, H = 9, W = 9;
        std::vector<std::uint8_t> vol(D * H * W, 0);
        for (std::size_t z = 1; z <= 3; ++z) {
            for (std::size_t y = 1; y <= 7; ++y) {
                for (std::size_t x = 1; x <= 7; ++x) {
                    if (y < 3 || y > 5 || x < 3 || x > 5) {
                        vol[(z * H + y) * W + x] = 1;
                    }
                }
            }
        }
        std::vector<std::uint8_t> skel(D * H * W, 0);
        slimcv::medial_axis_3d_into(vol.data(), D, H, W, skel.data(), nullptr);
        const std::array<std::size_t, 3> sh{D, H, W};
        const auto b_orig = slimcv::betti_numbers_binary(vol.data(), sh);
        const auto b_skel = slimcv::betti_numbers_binary(skel.data(), sh);
        require(b_orig == (std::vector<std::int64_t>{1, 1, 0}), "orig ring betti");
        require(b_skel == b_orig, "3D medial axis must preserve 1D tunnel");
    }
}

void verify_spd(const double* m) {
    require(std::abs(m[1] - m[2]) < 1e-10, "shape matrix must be symmetric");
    std::array<double, 2> evals{};
    std::array<double, 4> evecs{};
    require(slimcv::linalg::eigh(m, 2, evals.data(), evecs.data()), "eigh failed on shape matrix");
    require(evals[0] > 0.0 && evals[1] > 0.0, "shape matrix must be strictly positive definite");
}

void test_detect_affine_regions() {
    // 1. Empty / tiny / constant
    {
        const auto r0 = slimcv::detect_affine_regions(nullptr, 0, 0);
        require(r0.count == 0, "empty image should return 0 regions");

        std::vector<double> flat(48 * 48, 0.5);
        const auto r_flat = slimcv::detect_affine_regions(flat.data(), 48, 48);
        require(r_flat.count == 0, "constant image should return 0 regions");
    }

    // 2. Square corners with harris_affine
    {
        const std::size_t H = 48, W = 48;
        std::vector<double> img(H * W, 0.0);
        for (std::size_t r = 14; r < 34; ++r) {
            for (std::size_t c = 14; c < 34; ++c) {
                img[r * W + c] = 1.0;
            }
        }
        const auto res = slimcv::detect_affine_regions(
            img.data(), H, W, slimcv::AffineRegionMethod::harris_affine, 1e-4, 16, 1.6, 500);
        require(res.count >= 4, "harris_affine should detect 4 corners of square");
        for (std::size_t i = 0; i < res.count; ++i) {
            verify_spd(&res.shapes[4 * i]);
            require(res.responses[i] >= 1e-4, "response below threshold");
        }
    }

    // 3. Anisotropic Gaussian blob with hessian_affine & harris_affine
    {
        const std::size_t H = 64, W = 64;
        std::vector<double> img(H * W, 0.0);
        const double r0 = 32.0, c0 = 32.0;
        const double sr = 5.0, sc = 2.5; // 2:1 anisotropic Gaussian
        for (std::size_t r = 0; r < H; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                const double dr = (static_cast<double>(r) - r0) / sr;
                const double dc = (static_cast<double>(c) - c0) / sc;
                img[r * W + c] = std::exp(-0.5 * (dr * dr + dc * dc));
            }
        }

        const auto res = slimcv::detect_affine_regions(
            img.data(), H, W, slimcv::AffineRegionMethod::hessian_affine, 1e-4, 16, 1.6, 500);
        require(res.count >= 1, "hessian_affine should detect anisotropic Gaussian blob");
        // Top keypoint should be near (32, 32)
        require(std::abs(res.keypoints[0] - r0) < 1.5 && std::abs(res.keypoints[1] - c0) < 1.5,
                "top keypoint should localize at blob center");
        verify_spd(&res.shapes[0]);

        // Shape matrix M = (sigma^2 U U^T)^{-1}: eigenvalue along stretched r-axis should be smaller than c-axis
        std::array<double, 2> evals{};
        std::array<double, 4> evecs{};
        require(slimcv::linalg::eigh(&res.shapes[0], 2, evals.data(), evecs.data()), "eigh failed");
        const double axis_ratio = std::sqrt(evals[1] / evals[0]);
        require(axis_ratio > 1.5 && axis_ratio < 2.6,
                "adapted shape matrix should capture ~2:1 anisotropy");
    }
}

} // namespace

int main() {
    try {
        test_persistent_homology_2d();
        std::cout << "test_persistent_homology_2d passed\n";
        test_persistent_homology_3d_and_betti_consistency();
        std::cout << "test_persistent_homology_3d_and_betti_consistency passed\n";
        test_medial_axis_3d();
        std::cout << "test_medial_axis_3d passed\n";
        test_detect_affine_regions();
        std::cout << "All test_topo_affine_native checks passed!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}
