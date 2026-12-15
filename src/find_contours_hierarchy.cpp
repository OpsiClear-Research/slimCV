#include "slimcv/contours_snic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

// 8-connected neighbor offsets in clockwise order starting at East (0).
constexpr std::array<int, 8> kDr{0, 1, 1, 1, 0, -1, -1, -1};
constexpr std::array<int, 8> kDc{1, 1, 0, -1, -1, -1, 0, 1};

void simplify_closed_contour(std::vector<std::int32_t>& pts) {
    const std::size_t n = pts.size() / 2;
    if (n <= 2) {
        return;
    }
    std::vector<std::int32_t> out;
    out.reserve(pts.size());
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t prev = (i == 0) ? (n - 1) : (i - 1);
        const std::size_t next = (i + 1 == n) ? 0 : (i + 1);
        const std::int32_t r = pts[2 * i];
        const std::int32_t c = pts[2 * i + 1];
        const std::int32_t dr_in = r - pts[2 * prev];
        const std::int32_t dc_in = c - pts[2 * prev + 1];
        const std::int32_t dr_out = pts[2 * next] - r;
        const std::int32_t dc_out = pts[2 * next + 1] - c;
        if (dr_in != dr_out || dc_in != dc_out) {
            out.push_back(r);
            out.push_back(c);
        }
    }
    if (out.empty()) {
        out.push_back(pts[0]);
        out.push_back(pts[1]);
    }
    pts.swap(out);
}

void build_hierarchy_links(
    std::size_t count,
    const std::vector<std::int32_t>& parents,
    std::vector<std::int32_t>& hierarchy) {
    hierarchy.assign(count * 4, -1);
    std::vector<std::int32_t> last_child(count, -1);
    std::int32_t last_root = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t idx = static_cast<std::int32_t>(i);
        const std::int32_t p = parents[i];
        hierarchy[i * 4 + 3] = p;
        if (p < 0) {
            if (last_root >= 0) {
                hierarchy[static_cast<std::size_t>(last_root) * 4 + 0] = idx;
                hierarchy[i * 4 + 1] = last_root;
            }
            last_root = idx;
        } else {
            const std::size_t pu = static_cast<std::size_t>(p);
            if (hierarchy[pu * 4 + 2] < 0) {
                hierarchy[pu * 4 + 2] = idx;
            }
            if (last_child[pu] >= 0) {
                hierarchy[static_cast<std::size_t>(last_child[pu]) * 4 + 0] = idx;
                hierarchy[i * 4 + 1] = last_child[pu];
            }
            last_child[pu] = idx;
        }
    }
}

}  // namespace

ContourHierarchyResult find_contours_hierarchy(
    const std::uint8_t* binary_image,
    std::size_t rows,
    std::size_t cols,
    ContourMode mode,
    ContourMethod method) {
    ContourHierarchyResult result;
    if (rows == 0 || cols == 0) {
        return result;
    }
    if (!binary_image) {
        throw std::invalid_argument("binary_image pointer must not be null");
    }
    if (rows > static_cast<std::size_t>(INT32_MAX - 2) ||
        cols > static_cast<std::size_t>(INT32_MAX - 2)) {
        throw std::invalid_argument("image dimensions exceed int32 coordinate range");
    }

    const std::size_t stride = cols + 2;
    std::vector<std::int32_t> grid((rows + 2) * stride, 0);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* src = binary_image + r * cols;
        std::int32_t* dst = grid.data() + (r + 1) * stride + 1;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[c] = src[c] ? 1 : 0;
        }
    }

    // Border metadata indexed by border ID:
    // ID 1 is the virtual surrounding frame (type = HOLE, parent = 0).
    std::vector<std::uint8_t> is_hole(2, 0);
    std::vector<std::int32_t> border_parent(2, 0);
    is_hole[1] = 1;
    border_parent[1] = 0;

    std::vector<std::vector<std::int32_t>> raw_contours;
    std::int32_t nbd = 1;

    const int h = static_cast<int>(rows);
    const int w = static_cast<int>(cols);
    const int istride = static_cast<int>(stride);

    for (int r = 1; r <= h; ++r) {
        std::int32_t lnbd = 1;
        for (int c = 1; c <= w; ++c) {
            const std::int32_t f = grid[static_cast<std::size_t>(r) * stride + c];
            if (f == 0) {
                continue;
            }

            bool start_border = false;
            bool current_is_hole = false;
            int init_zero_dir = 0;

            const std::int32_t left = grid[static_cast<std::size_t>(r) * stride + (c - 1)];
            const std::int32_t right = grid[static_cast<std::size_t>(r) * stride + (c + 1)];

            if (f == 1 && left == 0) {
                start_border = true;
                current_is_hole = false;
                init_zero_dir = 4;  // West
            } else if (f >= 1 && right == 0) {
                start_border = true;
                current_is_hole = true;
                init_zero_dir = 0;  // East
                if (f > 1) {
                    lnbd = f;
                }
            }

            if (start_border) {
                ++nbd;
                is_hole.push_back(current_is_hole ? 1 : 0);

                // Suzuki-Abe Table 1: parent rule from (T, T').
                const bool prev_is_hole = (is_hole[static_cast<std::size_t>(lnbd)] != 0);
                std::int32_t parent_id = 1;
                if (current_is_hole == prev_is_hole) {
                    parent_id = border_parent[static_cast<std::size_t>(lnbd)];
                } else {
                    parent_id = lnbd;
                }
                border_parent.push_back(parent_id);

                // Step 3: follow border from (r, c).
                std::vector<std::int32_t> pts;
                int i1 = r;
                int j1 = c;
                int d1 = -1;
                for (int step = 1; step <= 7; ++step) {
                    const int d = (init_zero_dir + step) & 7;
                    const int nr = r + kDr[static_cast<std::size_t>(d)];
                    const int nc = c + kDc[static_cast<std::size_t>(d)];
                    if (grid[static_cast<std::size_t>(nr) * stride + nc] != 0) {
                        i1 = nr;
                        j1 = nc;
                        d1 = d;
                        break;
                    }
                }

                if (d1 < 0) {
                    // Isolated single pixel.
                    grid[static_cast<std::size_t>(r) * stride + c] = -nbd;
                    pts.push_back(static_cast<std::int32_t>(r - 1));
                    pts.push_back(static_cast<std::int32_t>(c - 1));
                } else {
                    int i3 = r;
                    int j3 = c;
                    int dir_to_prev = d1;  // points from (i3, j3) to (i2, j2)

                    for (;;) {
                        pts.push_back(static_cast<std::int32_t>(i3 - 1));
                        pts.push_back(static_cast<std::int32_t>(j3 - 1));

                        int i4 = i3;
                        int j4 = j3;
                        int d_found = -1;
                        bool east_zero_examined = false;

                        for (int step = 1; step <= 8; ++step) {
                            const int d = (dir_to_prev - step) & 7;
                            const int nr = i3 + kDr[static_cast<std::size_t>(d)];
                            const int nc = j3 + kDc[static_cast<std::size_t>(d)];
                            if (grid[static_cast<std::size_t>(nr) * stride + nc] != 0) {
                                i4 = nr;
                                j4 = nc;
                                d_found = d;
                                break;
                            }
                            if (d == 0) {
                                east_zero_examined = true;
                            }
                        }

                        const std::size_t idx3 =
                            static_cast<std::size_t>(i3) * static_cast<std::size_t>(istride) +
                            static_cast<std::size_t>(j3);
                        if (east_zero_examined) {
                            grid[idx3] = -nbd;
                        } else if (grid[idx3] == 1) {
                            grid[idx3] = nbd;
                        }

                        if (i4 == r && j4 == c && i3 == i1 && j3 == j1) {
                            break;
                        }

                        i3 = i4;
                        j3 = j4;
                        dir_to_prev = d_found ^ 4;
                    }
                }

                if (method == ContourMethod::simple) {
                    simplify_closed_contour(pts);
                }
                raw_contours.push_back(std::move(pts));
            }

            // Step 4: update LNBD with absolute border value at current pixel.
            const std::int32_t updated = grid[static_cast<std::size_t>(r) * stride + c];
            if (updated != 1) {
                lnbd = std::abs(updated);
            }
        }
    }

    const std::size_t total = raw_contours.size();
    if (total == 0) {
        return result;
    }

    if (mode == ContourMode::external) {
        std::vector<std::int32_t> parents;
        for (std::size_t i = 0; i < total; ++i) {
            if (border_parent[i + 2] == 1) {
                result.contours.push_back(std::move(raw_contours[i]));
                parents.push_back(-1);
            }
        }
        build_hierarchy_links(result.contours.size(), parents, result.hierarchy);
        return result;
    }

    result.contours = std::move(raw_contours);
    std::vector<std::int32_t> parents(total, -1);
    if (mode == ContourMode::tree) {
        for (std::size_t i = 0; i < total; ++i) {
            const std::int32_t p = border_parent[i + 2];
            parents[i] = (p <= 1) ? -1 : (p - 2);
        }
    } else if (mode == ContourMode::ccomp) {
        for (std::size_t i = 0; i < total; ++i) {
            if (is_hole[i + 2] != 0) {
                const std::int32_t p = border_parent[i + 2];
                parents[i] = (p <= 1) ? -1 : (p - 2);
            } else {
                parents[i] = -1;
            }
        }
    }
    build_hierarchy_links(total, parents, result.hierarchy);
    return result;
}

}  // namespace slimcv
