#include "slimcv/radiomics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

struct QuantizedVolume {
    std::size_t ndim = 0;
    std::size_t nz = 1;
    std::size_t ny = 1;
    std::size_t nx = 1;
    std::size_t roi_count = 0;
    std::vector<std::int32_t> q;  // -1 outside ROI, 0..levels-1 inside ROI
};

QuantizedVolume quantize_roi(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask,
    std::size_t levels) {
    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument("radiomics requires a 2D or 3D image");
    }
    if (levels == 0) {
        throw std::invalid_argument("levels must be at least 1");
    }
    if (!image) {
        throw std::invalid_argument("image pointer must be non-null");
    }
    for (std::size_t d : shape) {
        if (d == 0) {
            throw std::invalid_argument("image dimensions must be positive");
        }
    }

    QuantizedVolume out;
    out.ndim = shape.size();
    if (shape.size() == 2) {
        out.nz = 1;
        out.ny = shape[0];
        out.nx = shape[1];
    } else {
        out.nz = shape[0];
        out.ny = shape[1];
        out.nx = shape[2];
    }

    const std::size_t total = out.nz * out.ny * out.nx;
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    std::size_t roi_count = 0;

    for (std::size_t i = 0; i < total; ++i) {
        if (mask && mask[i] == 0) continue;
        const double v = image[i];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("image contains non-finite values inside ROI");
        }
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        ++roi_count;
    }

    out.roi_count = roi_count;
    out.q.assign(total, -1);
    if (roi_count == 0) {
        return out;
    }

    const double span = vmax - vmin;
    if (levels == 1 || !(span > 0.0)) {
        for (std::size_t i = 0; i < total; ++i) {
            if (!mask || mask[i] != 0) {
                out.q[i] = 0;
            }
        }
        return out;
    }

    const double scale = static_cast<double>(levels) / span;
    const std::int32_t max_bin = static_cast<std::int32_t>(levels - 1);
    for (std::size_t i = 0; i < total; ++i) {
        if (mask && mask[i] == 0) continue;
        const double shifted = (image[i] - vmin) * scale;
        std::int32_t bin = static_cast<std::int32_t>(std::floor(shifted));
        if (bin < 0) bin = 0;
        if (bin > max_bin) bin = max_bin;
        out.q[i] = bin;
    }
    return out;
}

struct Offset3 {
    int dz;
    int dy;
    int dx;
};

constexpr std::array<Offset3, 13> kGlrlmDirs3D{{
    {0, 0, 1},
    {0, 1, 0},
    {0, 1, 1},
    {0, 1, -1},
    {1, -1, -1},
    {1, -1, 0},
    {1, -1, 1},
    {1, 0, -1},
    {1, 0, 0},
    {1, 0, 1},
    {1, 1, -1},
    {1, 1, 0},
    {1, 1, 1},
}};

template <class Fn>
void for_each_glrlm_run(
    const QuantizedVolume& vol,
    std::span<const std::size_t> distances,
    Fn&& on_run) {
    const std::size_t n_dirs = (vol.ndim == 2) ? 4 : 13;
    const std::ptrdiff_t inz = static_cast<std::ptrdiff_t>(vol.nz);
    const std::ptrdiff_t iny = static_cast<std::ptrdiff_t>(vol.ny);
    const std::ptrdiff_t inx = static_cast<std::ptrdiff_t>(vol.nx);
    const std::ptrdiff_t slice_stride = iny * inx;

    for (std::size_t dist : distances) {
        const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(dist);
        for (std::size_t d_idx = 0; d_idx < n_dirs; ++d_idx) {
            const std::ptrdiff_t dz = step * kGlrlmDirs3D[d_idx].dz;
            const std::ptrdiff_t dy = step * kGlrlmDirs3D[d_idx].dy;
            const std::ptrdiff_t dx = step * kGlrlmDirs3D[d_idx].dx;

            for (std::ptrdiff_t z = 0; z < inz; ++z) {
                for (std::ptrdiff_t y = 0; y < iny; ++y) {
                    for (std::ptrdiff_t x = 0; x < inx; ++x) {
                        const std::size_t cur_idx = static_cast<std::size_t>(z * slice_stride + y * inx + x);
                        const std::int32_t g = vol.q[cur_idx];
                        if (g < 0) continue;

                        const std::ptrdiff_t pz = z - dz;
                        const std::ptrdiff_t py = y - dy;
                        const std::ptrdiff_t px = x - dx;
                        if (pz >= 0 && pz < inz && py >= 0 && py < iny && px >= 0 && px < inx) {
                            const std::size_t prev_idx = static_cast<std::size_t>(pz * slice_stride + py * inx + px);
                            if (vol.q[prev_idx] == g) {
                                continue;
                            }
                        }

                        std::size_t run_len = 1;
                        std::ptrdiff_t cz = z + dz;
                        std::ptrdiff_t cy = y + dy;
                        std::ptrdiff_t cx = x + dx;
                        while (cz >= 0 && cz < inz && cy >= 0 && cy < iny && cx >= 0 && cx < inx) {
                            const std::size_t next_idx = static_cast<std::size_t>(cz * slice_stride + cy * inx + cx);
                            if (vol.q[next_idx] != g) break;
                            ++run_len;
                            cz += dz;
                            cy += dy;
                            cx += dx;
                        }
                        on_run(static_cast<std::size_t>(g), run_len);
                    }
                }
            }
        }
    }
}

}  // namespace

GlrlmResult radiomics_glrlm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask,
    std::size_t levels,
    std::span<const std::size_t> distances) {
    std::vector<std::size_t> dist_vec;
    if (distances.empty()) {
        dist_vec.push_back(1);
    } else {
        dist_vec.assign(distances.begin(), distances.end());
        for (std::size_t d : dist_vec) {
            if (d == 0) {
                throw std::invalid_argument("GLRLM distances must be positive integers");
            }
        }
    }

    const QuantizedVolume vol = quantize_roi(image, shape, mask, levels);
    GlrlmResult res;
    res.levels = levels;

    if (vol.roi_count == 0) {
        res.max_run_length = 1;
        res.matrix.assign(levels, 0.0);
        return res;
    }

    const std::size_t max_possible = std::max({vol.nz, vol.ny, vol.nx});
    constexpr std::size_t kDirectLimit = 4 * 1024 * 1024;
    std::size_t observed_max = 1;

    if (levels <= kDirectLimit / max_possible) {
        std::vector<double> raw(levels * max_possible, 0.0);
        for_each_glrlm_run(vol, dist_vec, [&](std::size_t level, std::size_t run_len) {
            raw[level * max_possible + (run_len - 1)] += 1.0;
            if (run_len > observed_max) observed_max = run_len;
        });
        res.max_run_length = observed_max;
        res.matrix.resize(levels * observed_max);
        for (std::size_t i = 0; i < levels; ++i) {
            std::copy_n(raw.data() + i * max_possible, observed_max,
                        res.matrix.data() + i * observed_max);
        }
    } else {
        for_each_glrlm_run(vol, dist_vec, [&](std::size_t, std::size_t run_len) {
            if (run_len > observed_max) observed_max = run_len;
        });
        if (levels > std::numeric_limits<std::size_t>::max() / observed_max) {
            throw std::overflow_error("GLRLM matrix dimensions overflow size_t");
        }
        res.max_run_length = observed_max;
        res.matrix.assign(levels * observed_max, 0.0);
        for_each_glrlm_run(vol, dist_vec, [&](std::size_t level, std::size_t run_len) {
            res.matrix[level * observed_max + (run_len - 1)] += 1.0;
        });
    }

    double total_runs = 0.0;
    double total_voxels_weighted = 0.0;
    double sre_sum = 0.0;
    double lre_sum = 0.0;
    double gln_sum = 0.0;
    std::vector<double> col_sums(observed_max, 0.0);

    for (std::size_t i = 0; i < levels; ++i) {
        double row_sum = 0.0;
        const double* row = res.matrix.data() + i * observed_max;
        for (std::size_t j = 0; j < observed_max; ++j) {
            const double count = row[j];
            if (count == 0.0) continue;
            const double rl = static_cast<double>(j + 1);
            const double rl2 = rl * rl;
            total_runs += count;
            total_voxels_weighted += count * rl;
            sre_sum += count / rl2;
            lre_sum += count * rl2;
            row_sum += count;
            col_sums[j] += count;
        }
        gln_sum += row_sum * row_sum;
    }

    if (total_runs > 0.0) {
        double rln_sum = 0.0;
        for (std::size_t j = 0; j < observed_max; ++j) {
            rln_sum += col_sums[j] * col_sums[j];
        }
        res.sre = sre_sum / total_runs;
        res.lre = lre_sum / total_runs;
        res.gln = gln_sum / total_runs;
        res.rln = rln_sum / total_runs;
        res.rp = total_runs / total_voxels_weighted;
    }
    return res;
}

GlszmResult radiomics_glszm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask,
    std::size_t levels) {
    const QuantizedVolume vol = quantize_roi(image, shape, mask, levels);
    GlszmResult res;
    res.levels = levels;

    if (vol.roi_count == 0) {
        res.max_zone_size = 1;
        res.matrix.assign(levels, 0.0);
        return res;
    }

    const std::size_t nz = vol.nz;
    const std::size_t ny = vol.ny;
    const std::size_t nx = vol.nx;
    const std::size_t total = nz * ny * nx;
    const std::size_t slice_stride = ny * nx;

    std::vector<std::uint8_t> visited(total, 0);
    std::vector<std::size_t> queue;
    queue.reserve(1024);

    std::vector<std::pair<std::size_t, std::size_t>> zones;
    std::size_t max_zone = 1;

    const std::ptrdiff_t dz_min = (vol.ndim == 2) ? 0 : -1;
    const std::ptrdiff_t dz_max = (vol.ndim == 2) ? 0 : 1;

    for (std::size_t start = 0; start < total; ++start) {
        if (visited[start] || vol.q[start] < 0) continue;
        const std::int32_t target_level = vol.q[start];
        visited[start] = 1;
        queue.clear();
        queue.push_back(start);

        std::size_t head = 0;
        while (head < queue.size()) {
            const std::size_t cur = queue[head++];
            const std::size_t z = cur / slice_stride;
            const std::size_t rem = cur % slice_stride;
            const std::size_t y = rem / nx;
            const std::size_t x = rem % nx;

            for (std::ptrdiff_t dz = dz_min; dz <= dz_max; ++dz) {
                const std::ptrdiff_t nzi = static_cast<std::ptrdiff_t>(z) + dz;
                if (nzi < 0 || nzi >= static_cast<std::ptrdiff_t>(nz)) continue;
                for (std::ptrdiff_t dy = -1; dy <= 1; ++dy) {
                    const std::ptrdiff_t nyi = static_cast<std::ptrdiff_t>(y) + dy;
                    if (nyi < 0 || nyi >= static_cast<std::ptrdiff_t>(ny)) continue;
                    for (std::ptrdiff_t dx = -1; dx <= 1; ++dx) {
                        if (dz == 0 && dy == 0 && dx == 0) continue;
                        const std::ptrdiff_t nxi = static_cast<std::ptrdiff_t>(x) + dx;
                        if (nxi < 0 || nxi >= static_cast<std::ptrdiff_t>(nx)) continue;
                        const std::size_t nb =
                            static_cast<std::size_t>(nzi) * slice_stride +
                            static_cast<std::size_t>(nyi) * nx +
                            static_cast<std::size_t>(nxi);
                        if (!visited[nb] && vol.q[nb] == target_level) {
                            visited[nb] = 1;
                            queue.push_back(nb);
                        }
                    }
                }
            }
        }

        const std::size_t zsize = queue.size();
        if (zsize > max_zone) max_zone = zsize;
        zones.emplace_back(static_cast<std::size_t>(target_level), zsize);
    }

    if (levels > std::numeric_limits<std::size_t>::max() / max_zone) {
        throw std::overflow_error("GLSZM matrix dimensions overflow size_t");
    }

    res.max_zone_size = max_zone;
    res.matrix.assign(levels * max_zone, 0.0);
    for (const auto& [lvl, zsize] : zones) {
        res.matrix[lvl * max_zone + (zsize - 1)] += 1.0;
    }

    const double total_zones = static_cast<double>(zones.size());
    const double total_voxels = static_cast<double>(vol.roi_count);
    if (total_zones > 0.0) {
        double sze_sum = 0.0;
        double lze_sum = 0.0;
        double gln_sum = 0.0;
        std::vector<double> col_sums(max_zone, 0.0);

        for (std::size_t i = 0; i < levels; ++i) {
            double row_sum = 0.0;
            const double* row = res.matrix.data() + i * max_zone;
            for (std::size_t j = 0; j < max_zone; ++j) {
                const double count = row[j];
                if (count == 0.0) continue;
                const double zs = static_cast<double>(j + 1);
                const double zs2 = zs * zs;
                sze_sum += count / zs2;
                lze_sum += count * zs2;
                row_sum += count;
                col_sums[j] += count;
            }
            gln_sum += row_sum * row_sum;
        }

        double zsn_sum = 0.0;
        for (std::size_t j = 0; j < max_zone; ++j) {
            zsn_sum += col_sums[j] * col_sums[j];
        }

        res.sze = sze_sum / total_zones;
        res.lze = lze_sum / total_zones;
        res.gln = gln_sum / total_zones;
        res.zsn = zsn_sum / total_zones;
        res.zp = total_zones / total_voxels;
    }
    return res;
}

NgtdmResult radiomics_ngtdm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask,
    std::size_t levels,
    std::size_t distance) {
    if (distance == 0) {
        throw std::invalid_argument("NGTDM distance must be at least 1");
    }

    const QuantizedVolume vol = quantize_roi(image, shape, mask, levels);
    NgtdmResult res;
    res.levels = levels;
    res.s.assign(levels, 0.0);
    res.p.assign(levels, 0.0);

    if (vol.roi_count == 0) {
        return res;
    }

    const std::ptrdiff_t dist = static_cast<std::ptrdiff_t>(distance);
    const std::ptrdiff_t inz = static_cast<std::ptrdiff_t>(vol.nz);
    const std::ptrdiff_t iny = static_cast<std::ptrdiff_t>(vol.ny);
    const std::ptrdiff_t inx = static_cast<std::ptrdiff_t>(vol.nx);
    const std::ptrdiff_t slice_stride = iny * inx;

    std::vector<std::size_t> counts(levels, 0);
    std::size_t valid_voxels = 0;

    for (std::ptrdiff_t z = 0; z < inz; ++z) {
        const std::ptrdiff_t z0 = (vol.ndim == 2) ? 0 : std::max<std::ptrdiff_t>(0, z - dist);
        const std::ptrdiff_t z1 = (vol.ndim == 2) ? 0 : std::min<std::ptrdiff_t>(inz - 1, z + dist);
        for (std::ptrdiff_t y = 0; y < iny; ++y) {
            const std::ptrdiff_t y0 = std::max<std::ptrdiff_t>(0, y - dist);
            const std::ptrdiff_t y1 = std::min<std::ptrdiff_t>(iny - 1, y + dist);
            for (std::ptrdiff_t x = 0; x < inx; ++x) {
                const std::size_t idx = static_cast<std::size_t>(z * slice_stride + y * inx + x);
                const std::int32_t g = vol.q[idx];
                if (g < 0) continue;

                const std::ptrdiff_t x0 = std::max<std::ptrdiff_t>(0, x - dist);
                const std::ptrdiff_t x1 = std::min<std::ptrdiff_t>(inx - 1, x + dist);

                double nb_sum = 0.0;
                std::size_t nb_count = 0;
                for (std::ptrdiff_t nz_i = z0; nz_i <= z1; ++nz_i) {
                    for (std::ptrdiff_t ny_i = y0; ny_i <= y1; ++ny_i) {
                        for (std::ptrdiff_t nx_i = x0; nx_i <= x1; ++nx_i) {
                            if (nz_i == z && ny_i == y && nx_i == x) continue;
                            const std::size_t nb_idx =
                                static_cast<std::size_t>(nz_i * slice_stride + ny_i * inx + nx_i);
                            const std::int32_t ng = vol.q[nb_idx];
                            if (ng >= 0) {
                                nb_sum += static_cast<double>(ng + 1);
                                ++nb_count;
                            }
                        }
                    }
                }

                if (nb_count > 0) {
                    const double avg_nb = nb_sum / static_cast<double>(nb_count);
                    res.s[static_cast<std::size_t>(g)] +=
                        std::abs(static_cast<double>(g + 1) - avg_nb);
                    ++counts[static_cast<std::size_t>(g)];
                    ++valid_voxels;
                }
            }
        }
    }

    if (valid_voxels == 0) {
        return res;
    }

    const double n_vc = static_cast<double>(valid_voxels);
    std::size_t n_gp = 0;
    double ps_sum = 0.0;
    double s_sum = 0.0;
    for (std::size_t i = 0; i < levels; ++i) {
        if (counts[i] > 0) {
            res.p[i] = static_cast<double>(counts[i]) / n_vc;
            ++n_gp;
            ps_sum += res.p[i] * res.s[i];
            s_sum += res.s[i];
        }
    }

    res.coarseness = (ps_sum > 0.0) ? (1.0 / ps_sum) : 1e6;

    if (n_gp > 1) {
        double contrast_pair = 0.0;
        double busy_den = 0.0;
        double complexity_sum = 0.0;
        double strength_num = 0.0;

        for (std::size_t i = 0; i < levels; ++i) {
            const double pi = res.p[i];
            if (!(pi > 0.0)) continue;
            const double gi = static_cast<double>(i + 1);
            const double si = res.s[i];

            for (std::size_t j = 0; j < levels; ++j) {
                const double pj = res.p[j];
                if (!(pj > 0.0)) continue;
                const double gj = static_cast<double>(j + 1);
                const double sj = res.s[j];

                const double diff = gi - gj;
                const double abs_diff = std::abs(diff);
                const double diff_sq = diff * diff;

                contrast_pair += pi * pj * diff_sq;
                busy_den += std::abs(gi * pi - gj * pj);
                complexity_sum += abs_diff * (pi * si + pj * sj) / (pi + pj);
                strength_num += (pi + pj) * diff_sq;
            }
        }

        const double ngp_d = static_cast<double>(n_gp);
        res.contrast = (contrast_pair / (ngp_d * (ngp_d - 1.0))) * (s_sum / n_vc);
        res.busyness = (busy_den > 0.0) ? (ps_sum / busy_den) : 0.0;
        res.complexity = complexity_sum / n_vc;
        res.strength = (s_sum > 0.0) ? (strength_num / s_sum) : 0.0;
    }

    return res;
}

}  // namespace slimcv
