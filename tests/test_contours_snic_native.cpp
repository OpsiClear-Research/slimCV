#include "slimcv/contours_snic.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/slic.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <vector>

namespace {

int euler_number_from_hierarchy(const slimcv::ContourHierarchyResult& res) {
    // In Suzuki-Abe tree, even depth from root = outer (+1), odd depth = hole (-1).
    const std::size_t k = res.contours.size();
    int euler = 0;
    for (std::size_t i = 0; i < k; ++i) {
        int depth = 0;
        std::int32_t p = res.hierarchy[i * 4 + 3];
        while (p >= 0) {
            ++depth;
            p = res.hierarchy[static_cast<std::size_t>(p) * 4 + 3];
        }
        euler += (depth % 2 == 0) ? 1 : -1;
    }
    return euler;
}

void verify_all_labels_connected_2d(
    const std::ptrdiff_t* labels,
    std::size_t h,
    std::size_t w,
    std::ptrdiff_t missing,
    const std::uint8_t* mask) {
    std::vector<std::uint8_t> visited(h * w, 0);
    std::set<std::ptrdiff_t> seen_labels;
    std::queue<std::size_t> q;

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t idx = r * w + c;
            const std::ptrdiff_t lbl = labels[idx];
            if (mask && mask[idx] == 0) {
                assert(lbl == missing);
                continue;
            }
            assert(lbl != missing);
            if (visited[idx]) {
                continue;
            }
            // Each label must appear as a single 4-connected component.
            assert(seen_labels.find(lbl) == seen_labels.end());
            seen_labels.insert(lbl);
            visited[idx] = 1;
            q.push(idx);
            while (!q.empty()) {
                const std::size_t cur = q.front();
                q.pop();
                const std::size_t cr = cur / w;
                const std::size_t cc = cur % w;
                const std::size_t nbrs[4][2] = {
                    {cr > 0 ? cr - 1 : cr, cc},
                    {cr + 1 < h ? cr + 1 : cr, cc},
                    {cr, cc > 0 ? cc - 1 : cc},
                    {cr, cc + 1 < w ? cc + 1 : cc},
                };
                for (const auto& nb : nbrs) {
                    const std::size_t ni = nb[0] * w + nb[1];
                    if (!visited[ni] && labels[ni] == lbl) {
                        visited[ni] = 1;
                        q.push(ni);
                    }
                }
            }
        }
    }
}

void test_suzuki_abe_basic_and_concentric() {
    // 1. Empty image
    std::vector<std::uint8_t> empty(16, 0);
    auto r0 = slimcv::find_contours_hierarchy(empty.data(), 4, 4);
    assert(r0.contours.empty());
    assert(r0.hierarchy.empty());

    // 2. Single isolated pixel
    std::vector<std::uint8_t> single(25, 0);
    single[2 * 5 + 2] = 1;
    auto r1 = slimcv::find_contours_hierarchy(single.data(), 5, 5);
    assert(r1.contours.size() == 1);
    assert(r1.contours[0].size() == 2);
    assert(r1.contours[0][0] == 2 && r1.contours[0][1] == 2);
    assert(r1.hierarchy == (std::vector<std::int32_t>{-1, -1, -1, -1}));

    // 3. Nested concentric rings (outer square, hole, inner square, innermost hole)
    const std::size_t H = 19, W = 19;
    std::vector<std::uint8_t> rings(H * W, 0);
    auto fill_rect = [&](std::size_t r0_, std::size_t r1_, std::size_t c0_, std::size_t c1_, std::uint8_t val) {
        for (std::size_t r = r0_; r <= r1_; ++r) {
            for (std::size_t c = c0_; c <= c1_; ++c) {
                rings[r * W + c] = val;
            }
        }
    };
    fill_rect(1, 17, 1, 17, 1);  // outer square
    fill_rect(3, 15, 3, 15, 0);  // hole 1
    fill_rect(5, 13, 5, 13, 1);  // inner square
    fill_rect(7, 11, 7, 11, 0);  // hole 2
    fill_rect(9, 9, 9, 9, 1);    // center pixel island

    auto tree = slimcv::find_contours_hierarchy(
        rings.data(), H, W, slimcv::ContourMode::tree, slimcv::ContourMethod::simple);
    // 5 contours: outer(0) -> hole1(1) -> inner(2) -> hole2(3) -> center(4)
    assert(tree.contours.size() == 5);
    assert(euler_number_from_hierarchy(tree) == 1);  // 3 outers - 2 holes = 1
    assert(tree.hierarchy[0 * 4 + 3] == -1);
    assert(tree.hierarchy[0 * 4 + 2] == 1);
    assert(tree.hierarchy[1 * 4 + 3] == 0);
    assert(tree.hierarchy[1 * 4 + 2] == 2);
    assert(tree.hierarchy[2 * 4 + 3] == 1);
    assert(tree.hierarchy[2 * 4 + 2] == 3);
    assert(tree.hierarchy[3 * 4 + 3] == 2);
    assert(tree.hierarchy[3 * 4 + 2] == 4);
    assert(tree.hierarchy[4 * 4 + 3] == 3);
    assert(tree.hierarchy[4 * 4 + 2] == -1);
    // Simple approximation of axis-aligned square yields 4 corners
    assert(tree.contours[0].size() == 8);
    assert(tree.contours[4].size() == 2);  // single pixel

    // External mode returns only top-level contour 0
    auto ext = slimcv::find_contours_hierarchy(
        rings.data(), H, W, slimcv::ContourMode::external, slimcv::ContourMethod::simple);
    assert(ext.contours.size() == 1);
    assert(ext.hierarchy == (std::vector<std::int32_t>{-1, -1, -1, -1}));

    // CComp mode flattens into 2 levels: outers (0, 2, 4) at root, holes (1, 3) as children
    auto ccomp = slimcv::find_contours_hierarchy(
        rings.data(), H, W, slimcv::ContourMode::ccomp, slimcv::ContourMethod::simple);
    assert(ccomp.contours.size() == 5);
    assert(ccomp.hierarchy[0 * 4 + 3] == -1);
    assert(ccomp.hierarchy[0 * 4 + 0] == 2);
    assert(ccomp.hierarchy[1 * 4 + 3] == 0);
    assert(ccomp.hierarchy[2 * 4 + 3] == -1);
    assert(ccomp.hierarchy[2 * 4 + 1] == 0);
    assert(ccomp.hierarchy[2 * 4 + 0] == 4);
    assert(ccomp.hierarchy[3 * 4 + 3] == 2);
    assert(ccomp.hierarchy[4 * 4 + 3] == -1);

    // List mode links all 5 as flat siblings
    auto lst = slimcv::find_contours_hierarchy(
        rings.data(), H, W, slimcv::ContourMode::list, slimcv::ContourMethod::none);
    assert(lst.contours.size() == 5);
    assert(lst.contours[0].size() > 8);  // 'none' keeps all perimeter points
    for (std::size_t i = 0; i < 5; ++i) {
        assert(lst.hierarchy[i * 4 + 2] == -1);
        assert(lst.hierarchy[i * 4 + 3] == -1);
        assert(lst.hierarchy[i * 4 + 0] == (i + 1 < 5 ? static_cast<int>(i + 1) : -1));
        assert(lst.hierarchy[i * 4 + 1] == (i > 0 ? static_cast<int>(i - 1) : -1));
    }

    // 4. Two side-by-side holes inside one square -> Euler = 1 - 2 = -1
    std::vector<std::uint8_t> two_holes(9 * 11, 0);
    for (std::size_t r = 1; r <= 7; ++r) {
        for (std::size_t c = 1; c <= 9; ++c) {
            two_holes[r * 11 + c] = 1;
        }
    }
    for (std::size_t r = 3; r <= 5; ++r) {
        two_holes[r * 11 + 3] = 0;
        two_holes[r * 11 + 7] = 0;
    }
    auto th = slimcv::find_contours_hierarchy(two_holes.data(), 9, 11);
    assert(th.contours.size() == 3);
    assert(euler_number_from_hierarchy(th) == -1);
    assert(th.hierarchy[1 * 4 + 3] == 0);
    assert(th.hierarchy[2 * 4 + 3] == 0);
    assert(th.hierarchy[1 * 4 + 0] == 2);
    assert(th.hierarchy[2 * 4 + 1] == 1);
}

void test_snic_connected_and_masked() {
    const std::size_t H = 32, W = 32;
    std::vector<double> img(H * W * 3);
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            const std::size_t idx = (r * W + c) * 3;
            img[idx + 0] = static_cast<double>(r) / 31.0;
            img[idx + 1] = static_cast<double>(c) / 31.0;
            img[idx + 2] = ((r / 8 + c / 8) % 2) ? 0.8 : 0.2;
        }
    }
    const std::array<std::size_t, 2> shape{H, W};
    std::vector<std::ptrdiff_t> labels(H * W);

    slimcv::SnicOptions opts;
    opts.n_segments = 16;
    opts.compactness = 10.0;
    opts.convert2lab = true;
    opts.start_label = 1;

    assert(slimcv::snic_into(img.data(), img.size(), shape, 3, opts, nullptr, labels.data(), labels.size()));
    verify_all_labels_connected_2d(labels.data(), H, W, 0, nullptr);

    // Masked SNIC across two disconnected mask islands + start_label = 0
    std::vector<std::uint8_t> mask(H * W, 0);
    for (std::size_t r = 2; r < 12; ++r)
        for (std::size_t c = 2; c < 12; ++c)
            mask[r * W + c] = 1;
    for (std::size_t r = 20; r < 30; ++r)
        for (std::size_t c = 20; c < 30; ++c)
            mask[r * W + c] = 1;
    // Put NaN outside mask to verify ROI isolation
    img[0] = std::numeric_limits<double>::quiet_NaN();

    opts.start_label = 0;
    opts.n_segments = 8;
    assert(slimcv::snic_into(img.data(), img.size(), shape, 3, opts, mask.data(), labels.data(), labels.size()));
    verify_all_labels_connected_2d(labels.data(), H, W, -1, mask.data());
}

void test_masked_slic_roi_isolation() {
    const std::size_t H = 24, W = 24;
    std::vector<double> img(H * W, 0.0);
    std::vector<std::uint8_t> mask(H * W, 0);
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            if (r >= 4 && r < 20 && c >= 4 && c < 20) {
                mask[r * W + c] = 1;
                img[r * W + c] = static_cast<double>((r < 12) ? 0.1 : 0.9);
            } else {
                // Masked-out region poisoned with NaN should be ignored completely
                img[r * W + c] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }

    const std::array<std::size_t, 2> shape{H, W};
    std::vector<std::ptrdiff_t> labels(H * W);
    slimcv::SlicOptions opts;
    opts.n_segments = 8;
    opts.compactness = 0.5;
    opts.max_num_iter = 5;
    opts.start_label = 1;

    assert(slimcv::slic_masked_into(img.data(), img.size(), shape, 1, opts, mask.data(), labels.data(), labels.size()));
    for (std::size_t p = 0; p < H * W; ++p) {
        if (mask[p] == 0) {
            assert(labels[p] == 0);
        } else {
            assert(labels[p] >= 1);
        }
    }

    // Check start_label = 0 -> masked-out pixels receive -1
    opts.start_label = 0;
    assert(slimcv::slic_masked_into(img.data(), img.size(), shape, 1, opts, mask.data(), labels.data(), labels.size()));
    for (std::size_t p = 0; p < H * W; ++p) {
        if (mask[p] == 0) {
            assert(labels[p] == -1);
        } else {
            assert(labels[p] >= 0);
        }
    }

    // Verify OpenMP parallel SLIC (workers=4) matches sequential (workers=1) bit-for-bit
    const std::size_t LH = 192, LW = 192;
    std::vector<double> large(LH * LW * 3);
    for (std::size_t r = 0; r < LH; ++r) {
        for (std::size_t c = 0; c < LW; ++c) {
            const std::size_t idx = (r * LW + c) * 3;
            large[idx + 0] = static_cast<double>(r) / 191.0;
            large[idx + 1] = static_cast<double>(c) / 191.0;
            large[idx + 2] = ((r / 16 + c / 16) % 2) ? 0.8 : 0.2;
        }
    }
    const std::array<std::size_t, 2> lshape{LH, LW};
    std::vector<std::ptrdiff_t> seq_lbl(LH * LW), par_lbl(LH * LW);
    slimcv::SlicOptions lopts;
    lopts.n_segments = 64;
    lopts.compactness = 10.0;
    lopts.max_num_iter = 5;
    lopts.start_label = 1;

    const int prev_threads = slimcv::get_num_threads();
    slimcv::set_num_threads(1);
    assert(slimcv::slic_into(large.data(), large.size(), lshape, 3, lopts, seq_lbl.data(), seq_lbl.size()));
    slimcv::set_num_threads(4);
    assert(slimcv::slic_into(large.data(), large.size(), lshape, 3, lopts, par_lbl.data(), par_lbl.size()));
    slimcv::set_num_threads(prev_threads);
    assert(seq_lbl == par_lbl);
}

}  // namespace

int main() {
    test_suzuki_abe_basic_and_concentric();
    test_snic_connected_and_masked();
    test_masked_slic_roi_isolation();
    std::cout << "test_contours_snic_native PASSED\n";
    return 0;
}
