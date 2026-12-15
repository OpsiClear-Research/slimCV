#include "slimcv/vision3d_recon.hpp"

#include "execution.hpp"
#include "slimcv/marching_cubes.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/spatial_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace slimcv::vision3d {
namespace {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 operator*(double s, const Vec3& a) noexcept {
    return {s * a.x, s * a.y, s * a.z};
}

inline double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline double norm2(const Vec3& a) noexcept {
    return dot(a, a);
}

inline double norm(const Vec3& a) noexcept {
    return std::sqrt(norm2(a));
}

// ---------------------------------------------------------------------------
// Screened Poisson Surface Reconstruction helpers
// ---------------------------------------------------------------------------

inline std::size_t grid_idx(std::size_t x, std::size_t y, std::size_t z, std::size_t g) noexcept {
    return (z * g + y) * g + x;
}

double trilinear_sample(const double* grid, std::size_t g, double u, double v, double w) noexcept {
    const double max_c = static_cast<double>(g - 1);
    const double uc = std::clamp(u, 0.0, max_c);
    const double vc = std::clamp(v, 0.0, max_c);
    const double wc = std::clamp(w, 0.0, max_c);

    const std::size_t x0 = static_cast<std::size_t>(std::floor(uc));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(vc));
    const std::size_t z0 = static_cast<std::size_t>(std::floor(wc));
    const std::size_t x1 = std::min(x0 + 1, g - 1);
    const std::size_t y1 = std::min(y0 + 1, g - 1);
    const std::size_t z1 = std::min(z0 + 1, g - 1);

    const double fx = uc - static_cast<double>(x0);
    const double fy = vc - static_cast<double>(y0);
    const double fz = wc - static_cast<double>(z0);

    const double c000 = grid[grid_idx(x0, y0, z0, g)];
    const double c100 = grid[grid_idx(x1, y0, z0, g)];
    const double c010 = grid[grid_idx(x0, y1, z0, g)];
    const double c110 = grid[grid_idx(x1, y1, z0, g)];
    const double c001 = grid[grid_idx(x0, y0, z1, g)];
    const double c101 = grid[grid_idx(x1, y0, z1, g)];
    const double c011 = grid[grid_idx(x0, y1, z1, g)];
    const double c111 = grid[grid_idx(x1, y1, z1, g)];

    const double c00 = c000 * (1.0 - fx) + c100 * fx;
    const double c10 = c010 * (1.0 - fx) + c110 * fx;
    const double c01 = c001 * (1.0 - fx) + c101 * fx;
    const double c11 = c011 * (1.0 - fx) + c111 * fx;

    const double c0 = c00 * (1.0 - fy) + c10 * fy;
    const double c1 = c01 * (1.0 - fy) + c11 * fy;

    return c0 * (1.0 - fz) + c1 * fz;
}

struct MgLevel3D {
    std::size_t g = 0;
    double edge_w = 1.0;
    std::vector<double> diag;  // screening diagonal (G^3)
    std::vector<double> u;     // solution / correction
    std::vector<double> rhs;   // right-hand side
    std::vector<double> res;   // residual
};

void apply_neumann_operator(
    const MgLevel3D& lvl,
    const double* x,
    double* y) {
    const std::size_t g = lvl.g;
    const std::size_t g2 = g * g;
    const double ew = lvl.edge_w;
    const double* d = lvl.diag.data();
    const int workers = detail::active_workers(g * g2);

    detail::partition(g, workers, [&](std::size_t zb, std::size_t ze, std::size_t) {
        for (std::size_t z = zb; z < ze; ++z) {
            const bool zm = (z > 0);
            const bool zp = (z + 1 < g);
            for (std::size_t y_idx = 0; y_idx < g; ++y_idx) {
                const bool ym = (y_idx > 0);
                const bool yp = (y_idx + 1 < g);
                const std::size_t row = (z * g + y_idx) * g;
                for (std::size_t x_idx = 0; x_idx < g; ++x_idx) {
                    const std::size_t idx = row + x_idx;
                    const double xc = x[idx];
                    double sum_nb = 0.0;
                    int deg = 0;
                    if (x_idx > 0) {
                        sum_nb += x[idx - 1];
                        ++deg;
                    }
                    if (x_idx + 1 < g) {
                        sum_nb += x[idx + 1];
                        ++deg;
                    }
                    if (ym) {
                        sum_nb += x[idx - g];
                        ++deg;
                    }
                    if (yp) {
                        sum_nb += x[idx + g];
                        ++deg;
                    }
                    if (zm) {
                        sum_nb += x[idx - g2];
                        ++deg;
                    }
                    if (zp) {
                        sum_nb += x[idx + g2];
                        ++deg;
                    }
                    y[idx] = ew * (static_cast<double>(deg) * xc - sum_nb) + d[idx] * xc;
                }
            }
        }
    });
}

void rbgs_sweep_color(MgLevel3D& lvl, std::size_t color) {
    const std::size_t g = lvl.g;
    const std::size_t g2 = g * g;
    const double ew = lvl.edge_w;
    const double* d = lvl.diag.data();
    const double* rhs = lvl.rhs.data();
    double* u = lvl.u.data();
    const int workers = detail::active_workers(g * g2);

    detail::partition(g, workers, [&](std::size_t zb, std::size_t ze, std::size_t) {
        for (std::size_t z = zb; z < ze; ++z) {
            const bool zm = (z > 0);
            const bool zp = (z + 1 < g);
            for (std::size_t y_idx = 0; y_idx < g; ++y_idx) {
                const bool ym = (y_idx > 0);
                const bool yp = (y_idx + 1 < g);
                const std::size_t row = (z * g + y_idx) * g;
                const std::size_t x_start = (z + y_idx + color) & 1u;
                for (std::size_t x_idx = x_start; x_idx < g; x_idx += 2) {
                    const std::size_t idx = row + x_idx;
                    double sum_nb = 0.0;
                    int deg = 0;
                    if (x_idx > 0) {
                        sum_nb += u[idx - 1];
                        ++deg;
                    }
                    if (x_idx + 1 < g) {
                        sum_nb += u[idx + 1];
                        ++deg;
                    }
                    if (ym) {
                        sum_nb += u[idx - g];
                        ++deg;
                    }
                    if (yp) {
                        sum_nb += u[idx + g];
                        ++deg;
                    }
                    if (zm) {
                        sum_nb += u[idx - g2];
                        ++deg;
                    }
                    if (zp) {
                        sum_nb += u[idx + g2];
                        ++deg;
                    }
                    const double denom = ew * static_cast<double>(deg) + d[idx];
                    if (denom > 0.0) {
                        u[idx] = (rhs[idx] + ew * sum_nb) / denom;
                    }
                }
            }
        }
    });
}

void compute_residual(MgLevel3D& lvl) {
    const std::size_t g = lvl.g;
    const std::size_t g2 = g * g;
    const double ew = lvl.edge_w;
    const double* d = lvl.diag.data();
    const double* u = lvl.u.data();
    const double* rhs = lvl.rhs.data();
    double* res = lvl.res.data();
    const int workers = detail::active_workers(g * g2);

    detail::partition(g, workers, [&](std::size_t zb, std::size_t ze, std::size_t) {
        for (std::size_t z = zb; z < ze; ++z) {
            const bool zm = (z > 0);
            const bool zp = (z + 1 < g);
            for (std::size_t y_idx = 0; y_idx < g; ++y_idx) {
                const bool ym = (y_idx > 0);
                const bool yp = (y_idx + 1 < g);
                const std::size_t row = (z * g + y_idx) * g;
                for (std::size_t x_idx = 0; x_idx < g; ++x_idx) {
                    const std::size_t idx = row + x_idx;
                    const double uc = u[idx];
                    double sum_nb = 0.0;
                    int deg = 0;
                    if (x_idx > 0) {
                        sum_nb += u[idx - 1];
                        ++deg;
                    }
                    if (x_idx + 1 < g) {
                        sum_nb += u[idx + 1];
                        ++deg;
                    }
                    if (ym) {
                        sum_nb += u[idx - g];
                        ++deg;
                    }
                    if (yp) {
                        sum_nb += u[idx + g];
                        ++deg;
                    }
                    if (zm) {
                        sum_nb += u[idx - g2];
                        ++deg;
                    }
                    if (zp) {
                        sum_nb += u[idx + g2];
                        ++deg;
                    }
                    const double au = ew * (static_cast<double>(deg) * uc - sum_nb) + d[idx] * uc;
                    res[idx] = rhs[idx] - au;
                }
            }
        }
    });
}

void restrict_2x2x2_sum(const MgLevel3D& fine, MgLevel3D& coarse) {
    const std::size_t gf = fine.g;
    const std::size_t gc = coarse.g;
    const double* res_f = fine.res.data();
    double* rhs_c = coarse.rhs.data();
    const int workers = detail::active_workers(gc * gc * gc);

    detail::partition(gc, workers, [&](std::size_t zb, std::size_t ze, std::size_t) {
        for (std::size_t cz = zb; cz < ze; ++cz) {
            const std::size_t fz = cz * 2;
            for (std::size_t cy = 0; cy < gc; ++cy) {
                const std::size_t fy = cy * 2;
                for (std::size_t cx = 0; cx < gc; ++cx) {
                    const std::size_t fx = cx * 2;
                    double s = 0.0;
                    for (std::size_t dz = 0; dz < 2; ++dz) {
                        for (std::size_t dy = 0; dy < 2; ++dy) {
                            const std::size_t base = ((fz + dz) * gf + (fy + dy)) * gf + fx;
                            s += res_f[base] + res_f[base + 1];
                        }
                    }
                    rhs_c[(cz * gc + cy) * gc + cx] = s;
                }
            }
        }
    });
}

void prolongate_2x2x2_add(const MgLevel3D& coarse, MgLevel3D& fine) {
    const std::size_t gf = fine.g;
    const std::size_t gc = coarse.g;
    const double* u_c = coarse.u.data();
    double* u_f = fine.u.data();
    const int workers = detail::active_workers(gc * gc * gc);

    detail::partition(gc, workers, [&](std::size_t zb, std::size_t ze, std::size_t) {
        for (std::size_t cz = zb; cz < ze; ++cz) {
            const std::size_t fz = cz * 2;
            for (std::size_t cy = 0; cy < gc; ++cy) {
                const std::size_t fy = cy * 2;
                for (std::size_t cx = 0; cx < gc; ++cx) {
                    const std::size_t fx = cx * 2;
                    const double val = u_c[(cz * gc + cy) * gc + cx];
                    for (std::size_t dz = 0; dz < 2; ++dz) {
                        for (std::size_t dy = 0; dy < 2; ++dy) {
                            const std::size_t base = ((fz + dz) * gf + (fy + dy)) * gf + fx;
                            u_f[base] += val;
                            u_f[base + 1] += val;
                        }
                    }
                }
            }
        }
    });
}

void subtract_mean(std::vector<double>& v) {
    if (v.empty()) return;
    double sum = 0.0;
    for (double x : v) sum += x;
    const double mean = sum / static_cast<double>(v.size());
    for (double& x : v) x -= mean;
}

void vcycle_symmetric(std::vector<MgLevel3D>& levels, std::size_t l, bool zero_mean) {
    MgLevel3D& lvl = levels[l];
    std::fill(lvl.u.begin(), lvl.u.end(), 0.0);

    if (l + 1 == levels.size()) {
        for (int s = 0; s < 12; ++s) {
            rbgs_sweep_color(lvl, 0);
            rbgs_sweep_color(lvl, 1);
        }
        for (int s = 0; s < 12; ++s) {
            rbgs_sweep_color(lvl, 1);
            rbgs_sweep_color(lvl, 0);
        }
        if (zero_mean) {
            subtract_mean(lvl.u);
        }
        return;
    }

    for (int s = 0; s < 2; ++s) {
        rbgs_sweep_color(lvl, 0);
        rbgs_sweep_color(lvl, 1);
    }
    compute_residual(lvl);
    restrict_2x2x2_sum(lvl, levels[l + 1]);
    vcycle_symmetric(levels, l + 1, zero_mean);
    prolongate_2x2x2_add(levels[l + 1], lvl);
    for (int s = 0; s < 2; ++s) {
        rbgs_sweep_color(lvl, 1);
        rbgs_sweep_color(lvl, 0);
    }
    if (zero_mean && l == 0) {
        subtract_mean(lvl.u);
    }
}

void solve_screened_poisson_mg_pcg(
    std::size_t g,
    const std::vector<double>& diag,
    std::vector<double>& rhs,
    std::vector<double>& chi,
    bool zero_mean) {
    const std::size_t n = g * g * g;
    if (zero_mean) {
        subtract_mean(rhs);
    }

    std::vector<MgLevel3D> levels;
    {
        MgLevel3D fine;
        fine.g = g;
        fine.edge_w = 1.0;
        fine.diag = diag;
        fine.u.assign(n, 0.0);
        fine.rhs = rhs;
        fine.res.assign(n, 0.0);
        levels.push_back(std::move(fine));
    }
    while (levels.back().g > 4) {
        const auto& prev = levels.back();
        const std::size_t gf = prev.g;
        const std::size_t gc = gf / 2;
        MgLevel3D next;
        next.g = gc;
        next.edge_w = prev.edge_w * 4.0;
        next.diag.assign(gc * gc * gc, 0.0);
        next.u.assign(gc * gc * gc, 0.0);
        next.rhs.assign(gc * gc * gc, 0.0);
        next.res.assign(gc * gc * gc, 0.0);
        for (std::size_t cz = 0; cz < gc; ++cz) {
            const std::size_t fz = cz * 2;
            for (std::size_t cy = 0; cy < gc; ++cy) {
                const std::size_t fy = cy * 2;
                for (std::size_t cx = 0; cx < gc; ++cx) {
                    const std::size_t fx = cx * 2;
                    double ds = 0.0;
                    for (std::size_t dz = 0; dz < 2; ++dz) {
                        for (std::size_t dy = 0; dy < 2; ++dy) {
                            const std::size_t base = ((fz + dz) * gf + (fy + dy)) * gf + fx;
                            ds += prev.diag[base] + prev.diag[base + 1];
                        }
                    }
                    next.diag[(cz * gc + cy) * gc + cx] = ds;
                }
            }
        }
        levels.push_back(std::move(next));
    }

    double b_norm2 = 0.0;
    for (double v : rhs) b_norm2 += v * v;
    chi.assign(n, 0.0);
    if (b_norm2 <= 1e-30) {
        return;
    }

    std::vector<double> r = rhs;
    std::vector<double> z(n, 0.0);
    std::vector<double> p(n, 0.0);
    std::vector<double> Ap(n, 0.0);

    levels[0].rhs = r;
    vcycle_symmetric(levels, 0, zero_mean);
    z = levels[0].u;
    p = z;

    double rz = 0.0;
    for (std::size_t i = 0; i < n; ++i) rz += r[i] * z[i];

    const double tol2 = 1e-14 * b_norm2;
    const std::size_t max_iters = 40;
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        apply_neumann_operator(levels[0], p.data(), Ap.data());
        double pAp = 0.0;
        for (std::size_t i = 0; i < n; ++i) pAp += p[i] * Ap[i];
        if (pAp <= 1e-30) break;

        const double alpha = rz / pAp;
        double rr = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            chi[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rr += r[i] * r[i];
        }
        if (rr <= tol2) break;

        levels[0].rhs = r;
        vcycle_symmetric(levels, 0, zero_mean);
        z = levels[0].u;

        double rz_next = 0.0;
        for (std::size_t i = 0; i < n; ++i) rz_next += r[i] * z[i];
        if (rz <= 1e-30) break;
        const double beta = rz_next / rz;
        for (std::size_t i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_next;
    }
    if (zero_mean) {
        subtract_mean(chi);
    }
}

// Sparse 8^3 block grid for depth >= 8 coarse-to-fine refinement & MC extraction
constexpr int kBlockSize = 8;

struct BlockCoord {
    int x = 0;
    int y = 0;
    int z = 0;
    bool operator==(const BlockCoord& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
    bool operator<(const BlockCoord& o) const noexcept {
        if (z != o.z) return z < o.z;
        if (y != o.y) return y < o.y;
        return x < o.x;
    }
};

struct BlockCoordHash {
    std::size_t operator()(const BlockCoord& c) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.x));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.y));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.z));
        return static_cast<std::size_t>(h ^ (h >> 30));
    }
};

struct SparseVoxelBlock {
    double chi[kBlockSize * kBlockSize * kBlockSize]{};
    double rhs[kBlockSize * kBlockSize * kBlockSize]{};
    double diag[kBlockSize * kBlockSize * kBlockSize]{};
    double density[kBlockSize * kBlockSize * kBlockSize]{};
    std::uint8_t fixed[kBlockSize * kBlockSize * kBlockSize]{};
};

struct EdgeKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    std::uint8_t axis = 0;
    bool operator==(const EdgeKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z && axis == o.axis;
    }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& e) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(e.x);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(e.y);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(e.z);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(e.axis);
        return static_cast<std::size_t>(h ^ (h >> 30));
    }
};

constexpr int kMcCorners[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

constexpr int kMcEdges[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7},
};

constexpr std::int8_t kCasesClassic[256][16] = {
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
    {3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
    {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
    {9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
    {10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
    {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
    {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
    {2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
    {11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
    {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
    {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
    {11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
    {9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
    {6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
    {6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
    {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
    {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
    {3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
    {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
    {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
    {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
    {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
    {10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
    {10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
    {0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
    {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
    {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
    {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
    {3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
    {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
    {10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
    {7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
    {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
    {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
    {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
    {0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
    {7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
    {7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
    {10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
    {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
    {7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
    {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
    {6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
    {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
    {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
    {8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
    {1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
    {10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
    {10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
    {9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
    {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
    {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
    {7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
    {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
    {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
    {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
    {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
    {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
    {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
    {6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
    {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
    {6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
    {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
    {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
    {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
    {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
    {9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
    {1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
    {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
    {0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
    {5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
    {11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
    {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
    {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
    {2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
    {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
    {1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
    {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
    {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
    {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
    {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
    {9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
    {5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
    {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
    {9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
    {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
    {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
    {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
    {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
    {11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
    {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
    {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
    {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
    {1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
    {4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
    {0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
    {1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
};

using BlockMap = std::unordered_map<BlockCoord, SparseVoxelBlock, BlockCoordHash>;

// FORMAL_PIN_START:POISSON_GRID_BOUNDS
inline int floor_div_bs(int v) noexcept {
    return (v >= 0) ? (v / kBlockSize) : ((v - kBlockSize + 1) / kBlockSize);
}

inline std::size_t local_idx(int lx, int ly, int lz) noexcept {
    return static_cast<std::size_t>((lz * kBlockSize + ly) * kBlockSize + lx);
}

bool get_sparse_voxel(
    const BlockMap& blocks,
    int vx, int vy, int vz,
    const SparseVoxelBlock*& out_blk,
    std::size_t& out_idx) {
    const BlockCoord bc{floor_div_bs(vx), floor_div_bs(vy), floor_div_bs(vz)};
    auto it = blocks.find(bc);
    if (it == blocks.end()) return false;
    out_blk = &it->second;
    const int lx = vx - bc.x * kBlockSize;
    const int ly = vy - bc.y * kBlockSize;
    const int lz = vz - bc.z * kBlockSize;
    out_idx = local_idx(lx, ly, lz);
    return true;
}
// FORMAL_PIN_END:POISSON_GRID_BOUNDS

PoissonMeshResult extract_sparse_poisson_mesh(
    const BlockMap& blocks,
    std::size_t g,
    const Vec3& origin,
    double h,
    double iso) {
    PoissonMeshResult res;
    if (blocks.empty()) return res;

    std::vector<BlockCoord> sorted_coords;
    sorted_coords.reserve(blocks.size());
    for (const auto& kv : blocks) {
        sorted_coords.push_back(kv.first);
    }
    std::sort(sorted_coords.begin(), sorted_coords.end());

    std::unordered_map<EdgeKey, std::int64_t, EdgeKeyHash> edge_to_vert;

    auto get_edge_vertex = [&](
        int vx, int vy, int vz,
        int edge_id,
        const SparseVoxelBlock* const cblk[8],
        const std::size_t cidx[8]) -> std::int64_t {
        const int a = kMcEdges[edge_id][0];
        const int b = kMcEdges[edge_id][1];
        const int ax = kMcCorners[a][0], ay = kMcCorners[a][1], az = kMcCorners[a][2];
        const int bx = kMcCorners[b][0], by = kMcCorners[b][1], bz = kMcCorners[b][2];
        const std::uint8_t axis = (ax != bx) ? 0 : ((ay != by) ? 1 : 2);
        const std::int64_t ex = static_cast<std::int64_t>(vx) + std::min(ax, bx);
        const std::int64_t ey = static_cast<std::int64_t>(vy) + std::min(ay, by);
        const std::int64_t ez = static_cast<std::int64_t>(vz) + std::min(az, bz);

        const EdgeKey key{ex, ey, ez, axis};
        auto it = edge_to_vert.find(key);
        if (it != edge_to_vert.end()) return it->second;

        const bool a_is_low = (ax + ay + az) < (bx + by + bz);
        const int c0 = a_is_low ? a : b;
        const int c1 = a_is_low ? b : a;
        const double s0 = cblk[c0]->chi[cidx[c0]] - iso;
        const double s1 = cblk[c1]->chi[cidx[c1]] - iso;
        const double denom = s1 - s0;
        double t = (std::abs(denom) > 1e-12) ? (-s0 / denom) : 0.5;
        t = std::clamp(t, 0.0, 1.0);

        const double gx = static_cast<double>(ex) + (axis == 0 ? t : 0.0);
        const double gy = static_cast<double>(ey) + (axis == 1 ? t : 0.0);
        const double gz = static_cast<double>(ez) + (axis == 2 ? t : 0.0);

        const double dens = (1.0 - t) * cblk[c0]->density[cidx[c0]] + t * cblk[c1]->density[cidx[c1]];
        const auto vidx = static_cast<std::int64_t>(res.vertices.size() / 3);
        res.vertices.push_back(origin.x + (gx + 0.5) * h);
        res.vertices.push_back(origin.y + (gy + 0.5) * h);
        res.vertices.push_back(origin.z + (gz + 0.5) * h);
        res.densities.push_back(dens);
        edge_to_vert.emplace(key, vidx);
        return vidx;
    };

    const int g_i = static_cast<int>(g);
    for (const BlockCoord& bc : sorted_coords) {
        const SparseVoxelBlock* nb[2][2][2]{};
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    auto it = blocks.find({bc.x + dx, bc.y + dy, bc.z + dz});
                    nb[dz][dy][dx] = (it != blocks.end()) ? &it->second : nullptr;
                }
            }
        }
        const int vx_base = bc.x * kBlockSize;
        const int vy_base = bc.y * kBlockSize;
        const int vz_base = bc.z * kBlockSize;

        for (int lz = 0; lz < kBlockSize; ++lz) {
            const int vz = vz_base + lz;
            if (vz < 0 || vz + 1 >= g_i) continue;
            for (int ly = 0; ly < kBlockSize; ++ly) {
                const int vy = vy_base + ly;
                if (vy < 0 || vy + 1 >= g_i) continue;
                for (int lx = 0; lx < kBlockSize; ++lx) {
                    const int vx = vx_base + lx;
                    if (vx < 0 || vx + 1 >= g_i) continue;

                    const SparseVoxelBlock* cblk[8]{};
                    std::size_t cidx[8]{};
                    bool ok = true;
                    unsigned inside_mask = 0;
                    for (int c = 0; c < 8; ++c) {
                        const int nx_l = lx + kMcCorners[c][0];
                        const int ny_l = ly + kMcCorners[c][1];
                        const int nz_l = lz + kMcCorners[c][2];
                        const int dbx = (nx_l >= kBlockSize) ? 1 : 0;
                        const int dby = (ny_l >= kBlockSize) ? 1 : 0;
                        const int dbz = (nz_l >= kBlockSize) ? 1 : 0;
                        const SparseVoxelBlock* blk = nb[dbz][dby][dbx];
                        if (!blk) {
                            ok = false;
                            break;
                        }
                        cblk[c] = blk;
                        cidx[c] = local_idx(nx_l - dbx * kBlockSize, ny_l - dby * kBlockSize, nz_l - dbz * kBlockSize);
                        if (blk->chi[cidx[c]] > iso) {
                            inside_mask |= (1u << c);
                        }
                    }
                    if (!ok || inside_mask == 0u || inside_mask == 255u) continue;

                    const std::int8_t* tri_edges = kCasesClassic[inside_mask];
                    for (int t = 0; t < 16 && tri_edges[t] >= 0; t += 3) {
                        const std::int64_t i0 = get_edge_vertex(vx, vy, vz, tri_edges[t + 0], cblk, cidx);
                        const std::int64_t i1 = get_edge_vertex(vx, vy, vz, tri_edges[t + 1], cblk, cidx);
                        const std::int64_t i2 = get_edge_vertex(vx, vy, vz, tri_edges[t + 2], cblk, cidx);
                        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
                        // Outward CCW winding when interior is chi > iso
                        res.faces.push_back(i0);
                        res.faces.push_back(i2);
                        res.faces.push_back(i1);
                    }
                }
            }
        }
    }
    return res;
}

PoissonMeshResult refine_sparse_and_extract(
    const std::vector<double>& chi_coarse_in,
    std::size_t g_coarse_in,
    double iso_coarse_in,
    const std::vector<Vec3>& pts,
    const std::vector<Vec3>& nrms,
    const Vec3& origin,
    double length,
    int target_depth,
    double point_weight) {
    std::vector<double> chi_prev = chi_coarse_in;
    std::size_t g_prev = g_coarse_in;
    double iso_prev = iso_coarse_in;

    // For depth >= 8, progressively refine onto sparse 8^3 blocks around zero-crossings and samples
    BlockMap blocks;
    std::size_t g_curr = g_prev;
    double iso_curr = iso_prev;
    double h_curr = length / static_cast<double>(g_curr);

    auto sample_prev_dense = [&](double u, double v, double w) -> double {
        return trilinear_sample(chi_prev.data(), g_prev, u, v, w);
    };

    for (int d = 8; d <= target_depth; ++d) {
        g_curr = std::size_t{1} << d;
        h_curr = length / static_cast<double>(g_curr);
        const int g_curr_i = static_cast<int>(g_curr);
        const int max_blk = g_curr_i / kBlockSize;

        std::unordered_set<BlockCoord, BlockCoordHash> active_set;
        auto add_block_with_halo = [&](int bx, int by, int bz, int halo) {
            for (int dz = -halo; dz <= halo; ++dz) {
                const int nz = bz + dz;
                if (nz < 0 || nz >= max_blk) continue;
                for (int dy = -halo; dy <= halo; ++dy) {
                    const int ny = by + dy;
                    if (ny < 0 || ny >= max_blk) continue;
                    for (int dx = -halo; dx <= halo; ++dx) {
                        const int nx = bx + dx;
                        if (nx < 0 || nx >= max_blk) continue;
                        active_set.insert({nx, ny, nz});
                    }
                }
            }
        };

        // Mark sample point blocks
        for (const Vec3& p : pts) {
            const int gx = std::clamp(static_cast<int>(std::floor((p.x - origin.x) / h_curr)), 0, g_curr_i - 1);
            const int gy = std::clamp(static_cast<int>(std::floor((p.y - origin.y) / h_curr)), 0, g_curr_i - 1);
            const int gz = std::clamp(static_cast<int>(std::floor((p.z - origin.z) / h_curr)), 0, g_curr_i - 1);
            add_block_with_halo(gx / kBlockSize, gy / kBlockSize, gz / kBlockSize, 1);
        }

        // Mark coarse zero-crossing blocks
        if (d == 8) {
            const int gp_i = static_cast<int>(g_prev);
            for (int z = 0; z + 1 < gp_i; ++z) {
                for (int y = 0; y + 1 < gp_i; ++y) {
                    for (int x = 0; x + 1 < gp_i; ++x) {
                        const double v0 = chi_prev[grid_idx(static_cast<std::size_t>(x), static_cast<std::size_t>(y), static_cast<std::size_t>(z), g_prev)] - iso_prev;
                        bool has_cross = false;
                        for (int c = 1; c < 8; ++c) {
                            const double vc = chi_prev[grid_idx(
                                static_cast<std::size_t>(x + kMcCorners[c][0]),
                                static_cast<std::size_t>(y + kMcCorners[c][1]),
                                static_cast<std::size_t>(z + kMcCorners[c][2]),
                                g_prev)] - iso_prev;
                            if ((v0 > 0.0) != (vc > 0.0)) {
                                has_cross = true;
                                break;
                            }
                        }
                        if (has_cross) {
                            add_block_with_halo((x * 2) / kBlockSize, (y * 2) / kBlockSize, (z * 2) / kBlockSize, 1);
                        }
                    }
                }
            }
        } else {
            // Propagate from previous sparse blocks
            for (const auto& kv : blocks) {
                const BlockCoord& bc = kv.first;
                const SparseVoxelBlock& blk = kv.second;
                double mn = std::numeric_limits<double>::infinity();
                double mx = -std::numeric_limits<double>::infinity();
                for (double val : blk.chi) {
                    mn = std::min(mn, val);
                    mx = std::max(mx, val);
                }
                if (mn <= iso_prev + 0.5 && mx >= iso_prev - 0.5) {
                    for (int dz = 0; dz < 2; ++dz) {
                        for (int dy = 0; dy < 2; ++dy) {
                            for (int dx = 0; dx < 2; ++dx) {
                                add_block_with_halo(bc.x * 2 + dx, bc.y * 2 + dy, bc.z * 2 + dz, 1);
                            }
                        }
                    }
                }
            }
        }

        BlockMap next_blocks;
        next_blocks.reserve(active_set.size());
        for (const BlockCoord& bc : active_set) {
            SparseVoxelBlock& blk = next_blocks[bc];
            const int vx_base = bc.x * kBlockSize;
            const int vy_base = bc.y * kBlockSize;
            const int vz_base = bc.z * kBlockSize;
            for (int lz = 0; lz < kBlockSize; ++lz) {
                const double pz = (static_cast<double>(vz_base + lz) + 0.5) * 0.5 - 0.5;
                for (int ly = 0; ly < kBlockSize; ++ly) {
                    const double py = (static_cast<double>(vy_base + ly) + 0.5) * 0.5 - 0.5;
                    for (int lx = 0; lx < kBlockSize; ++lx) {
                        const double px = (static_cast<double>(vx_base + lx) + 0.5) * 0.5 - 0.5;
                        const std::size_t idx = local_idx(lx, ly, lz);
                        if (d == 8) {
                            blk.chi[idx] = sample_prev_dense(px, py, pz);
                        } else {
                            // Trilinear sample from previous sparse blocks with fallback
                            const double max_c = static_cast<double>(g_prev - 1);
                            const double uc = std::clamp(px, 0.0, max_c);
                            const double vc = std::clamp(py, 0.0, max_c);
                            const double wc = std::clamp(pz, 0.0, max_c);
                            const int x0 = static_cast<int>(std::floor(uc));
                            const int y0 = static_cast<int>(std::floor(vc));
                            const int z0 = static_cast<int>(std::floor(wc));
                            const int x1 = std::min(x0 + 1, static_cast<int>(g_prev) - 1);
                            const int y1 = std::min(y0 + 1, static_cast<int>(g_prev) - 1);
                            const int z1 = std::min(z0 + 1, static_cast<int>(g_prev) - 1);
                            const double fx = uc - static_cast<double>(x0);
                            const double fy = vc - static_cast<double>(y0);
                            const double fz = wc - static_cast<double>(z0);
                            double sum_v = 0.0;
                            double sum_w = 0.0;
                            const int xs[2] = {x0, x1};
                            const int ys[2] = {y0, y1};
                            const int zs[2] = {z0, z1};
                            const double wxs[2] = {1.0 - fx, fx};
                            const double wys[2] = {1.0 - fy, fy};
                            const double wzs[2] = {1.0 - fz, fz};
                            for (int cz = 0; cz < 2; ++cz) {
                                for (int cy = 0; cy < 2; ++cy) {
                                    for (int cx = 0; cx < 2; ++cx) {
                                        const SparseVoxelBlock* ob = nullptr;
                                        std::size_t oi = 0;
                                        if (get_sparse_voxel(blocks, xs[cx], ys[cy], zs[cz], ob, oi)) {
                                            const double w = wxs[cx] * wys[cy] * wzs[cz];
                                            sum_v += w * ob->chi[oi];
                                            sum_w += w;
                                        }
                                    }
                                }
                            }
                            blk.chi[idx] = (sum_w > 1e-12) ? (sum_v / sum_w) : iso_prev;
                        }
                    }
                }
            }
        }

        // Mark Dirichlet boundary voxels (any voxel missing a 6-neighbor inside active blocks, excluding domain outer boundary)
        for (auto& kv : next_blocks) {
            const BlockCoord& bc = kv.first;
            SparseVoxelBlock& blk = kv.second;
            const bool has_xm = (bc.x == 0) || (next_blocks.find({bc.x - 1, bc.y, bc.z}) != next_blocks.end());
            const bool has_xp = (bc.x + 1 == max_blk) || (next_blocks.find({bc.x + 1, bc.y, bc.z}) != next_blocks.end());
            const bool has_ym = (bc.y == 0) || (next_blocks.find({bc.x, bc.y - 1, bc.z}) != next_blocks.end());
            const bool has_yp = (bc.y + 1 == max_blk) || (next_blocks.find({bc.x, bc.y + 1, bc.z}) != next_blocks.end());
            const bool has_zm = (bc.z == 0) || (next_blocks.find({bc.x, bc.y, bc.z - 1}) != next_blocks.end());
            const bool has_zp = (bc.z + 1 == max_blk) || (next_blocks.find({bc.x, bc.y, bc.z + 1}) != next_blocks.end());

            for (int lz = 0; lz < kBlockSize; ++lz) {
                for (int ly = 0; ly < kBlockSize; ++ly) {
                    for (int lx = 0; lx < kBlockSize; ++lx) {
                        bool is_bnd = false;
                        if (lx == 0 && !has_xm) is_bnd = true;
                        if (lx + 1 == kBlockSize && !has_xp) is_bnd = true;
                        if (ly == 0 && !has_ym) is_bnd = true;
                        if (ly + 1 == kBlockSize && !has_yp) is_bnd = true;
                        if (lz == 0 && !has_zm) is_bnd = true;
                        if (lz + 1 == kBlockSize && !has_zp) is_bnd = true;
                        blk.fixed[local_idx(lx, ly, lz)] = is_bnd ? 1 : 0;
                    }
                }
            }
        }

        // Pass 1: splat unit density
        for (const Vec3& p : pts) {
            const double u = (p.x - origin.x) / h_curr - 0.5;
            const double v = (p.y - origin.y) / h_curr - 0.5;
            const double w = (p.z - origin.z) / h_curr - 0.5;
            const int ix = static_cast<int>(std::floor(u));
            const int iy = static_cast<int>(std::floor(v));
            const int iz = static_cast<int>(std::floor(w));
            const double fx = u - static_cast<double>(ix);
            const double fy = v - static_cast<double>(iy);
            const double fz = w - static_cast<double>(iz);
            const double wxs[2] = {1.0 - fx, fx};
            const double wys[2] = {1.0 - fy, fy};
            const double wzs[2] = {1.0 - fz, fz};
            for (int cz = 0; cz < 2; ++cz) {
                const int gz = iz + cz;
                if (gz < 0 || gz >= g_curr_i) continue;
                for (int cy = 0; cy < 2; ++cy) {
                    const int gy = iy + cy;
                    if (gy < 0 || gy >= g_curr_i) continue;
                    for (int cx = 0; cx < 2; ++cx) {
                        const int gx = ix + cx;
                        if (gx < 0 || gx >= g_curr_i) continue;
                        const BlockCoord bc{floor_div_bs(gx), floor_div_bs(gy), floor_div_bs(gz)};
                        auto it = next_blocks.find(bc);
                        if (it != next_blocks.end()) {
                            const std::size_t idx = local_idx(gx - bc.x * kBlockSize, gy - bc.y * kBlockSize, gz - bc.z * kBlockSize);
                            it->second.density[idx] += wxs[cx] * wys[cy] * wzs[cz];
                        }
                    }
                }
            }
        }

        // Pass 2: splat rhs & mass diagonal
        const double alpha_grid = 4.0 * point_weight / static_cast<double>(g_curr);
        std::vector<double> pt_weights(pts.size(), 1.0);
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const Vec3& p = pts[i];
            const Vec3& nrm = nrms[i];
            const double u = (p.x - origin.x) / h_curr - 0.5;
            const double v = (p.y - origin.y) / h_curr - 0.5;
            const double w = (p.z - origin.z) / h_curr - 0.5;
            const int ix = static_cast<int>(std::floor(u));
            const int iy = static_cast<int>(std::floor(v));
            const int iz = static_cast<int>(std::floor(w));
            const double fx = u - static_cast<double>(ix);
            const double fy = v - static_cast<double>(iy);
            const double fz = w - static_cast<double>(iz);
            const double wxs[2] = {1.0 - fx, fx};
            const double wys[2] = {1.0 - fy, fy};
            const double wzs[2] = {1.0 - fz, fz};
            const double dwxs[2] = {-1.0, 1.0};
            const double dwys[2] = {-1.0, 1.0};
            const double dwzs[2] = {-1.0, 1.0};

            double rho = 0.0;
            for (int cz = 0; cz < 2; ++cz) {
                const int gz = iz + cz;
                if (gz < 0 || gz >= g_curr_i) continue;
                for (int cy = 0; cy < 2; ++cy) {
                    const int gy = iy + cy;
                    if (gy < 0 || gy >= g_curr_i) continue;
                    for (int cx = 0; cx < 2; ++cx) {
                        const int gx = ix + cx;
                        if (gx < 0 || gx >= g_curr_i) continue;
                        const SparseVoxelBlock* blk = nullptr;
                        std::size_t idx = 0;
                        if (get_sparse_voxel(next_blocks, gx, gy, gz, blk, idx)) {
                            rho += wxs[cx] * wys[cy] * wzs[cz] * blk->density[idx];
                        }
                    }
                }
            }
            const double wi = 1.0 / std::max(rho, 1e-6);
            pt_weights[i] = wi;

            for (int cz = 0; cz < 2; ++cz) {
                const int gz = iz + cz;
                if (gz < 0 || gz >= g_curr_i) continue;
                for (int cy = 0; cy < 2; ++cy) {
                    const int gy = iy + cy;
                    if (gy < 0 || gy >= g_curr_i) continue;
                    for (int cx = 0; cx < 2; ++cx) {
                        const int gx = ix + cx;
                        if (gx < 0 || gx >= g_curr_i) continue;
                        const BlockCoord bc{floor_div_bs(gx), floor_div_bs(gy), floor_div_bs(gz)};
                        auto it = next_blocks.find(bc);
                        if (it != next_blocks.end()) {
                            const std::size_t idx = local_idx(gx - bc.x * kBlockSize, gy - bc.y * kBlockSize, gz - bc.z * kBlockSize);
                            const double bw = wxs[cx] * wys[cy] * wzs[cz];
                            const double dbx = dwxs[cx] * wys[cy] * wzs[cz];
                            const double dby = wxs[cx] * dwys[cy] * wzs[cz];
                            const double dbz = wxs[cx] * wys[cy] * dwzs[cz];
                            it->second.diag[idx] += alpha_grid * wi * bw;
                            it->second.rhs[idx] += -wi * (nrm.x * dbx + nrm.y * dby + nrm.z * dbz);
                        }
                    }
                }
            }
        }

        // Red-Black Gauss-Seidel sweeps on interior active voxels
        std::vector<BlockCoord> keys;
        keys.reserve(next_blocks.size());
        for (const auto& kv : next_blocks) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());

        for (int sweep = 0; sweep < 24; ++sweep) {
            for (int color = 0; color < 2; ++color) {
                for (const BlockCoord& bc : keys) {
                    SparseVoxelBlock& blk = next_blocks.at(bc);
                    const auto find_nb = [&](int dx, int dy, int dz) -> const SparseVoxelBlock* {
                        auto it = next_blocks.find({bc.x + dx, bc.y + dy, bc.z + dz});
                        return (it != next_blocks.end()) ? &it->second : nullptr;
                    };
                    const SparseVoxelBlock* xm_b = find_nb(-1, 0, 0);
                    const SparseVoxelBlock* xp_b = find_nb(1, 0, 0);
                    const SparseVoxelBlock* ym_b = find_nb(0, -1, 0);
                    const SparseVoxelBlock* yp_b = find_nb(0, 1, 0);
                    const SparseVoxelBlock* zm_b = find_nb(0, 0, -1);
                    const SparseVoxelBlock* zp_b = find_nb(0, 0, 1);

                    for (int lz = 0; lz < kBlockSize; ++lz) {
                        const int vz = bc.z * kBlockSize + lz;
                        for (int ly = 0; ly < kBlockSize; ++ly) {
                            const int vy = bc.y * kBlockSize + ly;
                            const int x_start = (vz + vy + color) & 1;
                            for (int lx = x_start; lx < kBlockSize; lx += 2) {
                                const std::size_t idx = local_idx(lx, ly, lz);
                                if (blk.fixed[idx]) continue;
                                const int vx = bc.x * kBlockSize + lx;
                                double sum_nb = 0.0;
                                int deg = 0;
                                if (vx > 0) {
                                    sum_nb += (lx > 0) ? blk.chi[local_idx(lx - 1, ly, lz)]
                                                       : xm_b->chi[local_idx(kBlockSize - 1, ly, lz)];
                                    ++deg;
                                }
                                if (vx + 1 < g_curr_i) {
                                    sum_nb += (lx + 1 < kBlockSize) ? blk.chi[local_idx(lx + 1, ly, lz)]
                                                                    : xp_b->chi[local_idx(0, ly, lz)];
                                    ++deg;
                                }
                                if (vy > 0) {
                                    sum_nb += (ly > 0) ? blk.chi[local_idx(lx, ly - 1, lz)]
                                                       : ym_b->chi[local_idx(lx, kBlockSize - 1, lz)];
                                    ++deg;
                                }
                                if (vy + 1 < g_curr_i) {
                                    sum_nb += (ly + 1 < kBlockSize) ? blk.chi[local_idx(lx, ly + 1, lz)]
                                                                    : yp_b->chi[local_idx(lx, 0, lz)];
                                    ++deg;
                                }
                                if (vz > 0) {
                                    sum_nb += (lz > 0) ? blk.chi[local_idx(lx, ly, lz - 1)]
                                                       : zm_b->chi[local_idx(lx, ly, kBlockSize - 1)];
                                    ++deg;
                                }
                                if (vz + 1 < g_curr_i) {
                                    sum_nb += (lz + 1 < kBlockSize) ? blk.chi[local_idx(lx, ly, lz + 1)]
                                                                    : zp_b->chi[local_idx(lx, ly, 0)];
                                    ++deg;
                                }
                                const double denom = static_cast<double>(deg) + blk.diag[idx];
                                if (denom > 0.0) {
                                    blk.chi[idx] = (blk.rhs[idx] + sum_nb) / denom;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compute sample mean iso-value
        double w_sum = 0.0;
        double chi_sum = 0.0;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const Vec3& p = pts[i];
            const double u = (p.x - origin.x) / h_curr - 0.5;
            const double v = (p.y - origin.y) / h_curr - 0.5;
            const double w = (p.z - origin.z) / h_curr - 0.5;
            const int ix = static_cast<int>(std::floor(u));
            const int iy = static_cast<int>(std::floor(v));
            const int iz = static_cast<int>(std::floor(w));
            const double fx = u - static_cast<double>(ix);
            const double fy = v - static_cast<double>(iy);
            const double fz = w - static_cast<double>(iz);
            const double wxs[2] = {1.0 - fx, fx};
            const double wys[2] = {1.0 - fy, fy};
            const double wzs[2] = {1.0 - fz, fz};
            double val = 0.0;
            double wt = 0.0;
            for (int cz = 0; cz < 2; ++cz) {
                for (int cy = 0; cy < 2; ++cy) {
                    for (int cx = 0; cx < 2; ++cx) {
                        const SparseVoxelBlock* blk = nullptr;
                        std::size_t idx = 0;
                        if (get_sparse_voxel(next_blocks, ix + cx, iy + cy, iz + cz, blk, idx)) {
                            const double bw = wxs[cx] * wys[cy] * wzs[cz];
                            val += bw * blk->chi[idx];
                            wt += bw;
                        }
                    }
                }
            }
            if (wt > 1e-12) {
                chi_sum += pt_weights[i] * (val / wt);
                w_sum += pt_weights[i];
            }
        }
        iso_curr = (w_sum > 0.0) ? (chi_sum / w_sum) : 0.0;

        blocks = std::move(next_blocks);
        g_prev = g_curr;
        iso_prev = iso_curr;
    }

    return extract_sparse_poisson_mesh(blocks, g_curr, origin, h_curr, iso_curr);
}

// ---------------------------------------------------------------------------
// Ball-Pivoting Algorithm (Bernardini et al. 1999) helpers
// ---------------------------------------------------------------------------

inline std::uint64_t make_edge_key(std::int64_t a, std::int64_t b) noexcept {
    const auto lo = static_cast<std::uint64_t>(std::min(a, b));
    const auto hi = static_cast<std::uint64_t>(std::max(a, b));
    return (lo << 32) | hi;
}

struct TriKey {
    std::int64_t a = 0;
    std::int64_t b = 0;
    std::int64_t c = 0;
    bool operator==(const TriKey& o) const noexcept {
        return a == o.a && b == o.b && c == o.c;
    }
};

struct TriKeyHash {
    std::size_t operator()(const TriKey& t) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(t.a);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(t.b);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint64_t>(t.c);
        return static_cast<std::size_t>(h ^ (h >> 30));
    }
};

inline TriKey make_tri_key(std::int64_t i0, std::int64_t i1, std::int64_t i2) noexcept {
    std::int64_t arr[3] = {i0, i1, i2};
    if (arr[0] > arr[1]) std::swap(arr[0], arr[1]);
    if (arr[1] > arr[2]) std::swap(arr[1], arr[2]);
    if (arr[0] > arr[1]) std::swap(arr[0], arr[1]);
    return {arr[0], arr[1], arr[2]};
}

bool compute_ball_center_oriented(
    const Vec3& pa, const Vec3& pb, const Vec3& pc,
    const Vec3& na, const Vec3& nb, const Vec3& nc,
    double radius,
    Vec3& out_center) noexcept {
    const Vec3 e1 = pb - pa;
    const Vec3 e2 = pc - pa;
    const Vec3 nt = cross(e1, e2);
    const double nt_len2 = norm2(nt);
    if (nt_len2 < 1e-24) {
        return false;
    }
    const double inv_nt = 1.0 / std::sqrt(nt_len2);
    const Vec3 unit_nt = inv_nt * nt;

    // Require consistent orientation with vertex normals
    const Vec3 n_sum = na + nb + nc;
    if (dot(unit_nt, n_sum) <= 0.0) {
        return false;
    }
    if (dot(unit_nt, na) <= 0.0 || dot(unit_nt, nb) <= 0.0 || dot(unit_nt, nc) <= 0.0) {
        return false;
    }

    const double e1_len2 = norm2(e1);
    const double e2_len2 = norm2(e2);
    const Vec3 num = (e2_len2 * cross(nt, e1)) + (e1_len2 * cross(e2, nt));
    const Vec3 offset = (0.5 / nt_len2) * num;
    const double rc2 = norm2(offset);
    const double r2 = radius * radius;
    if (rc2 > r2 * (1.0 + 1e-9)) {
        return false;
    }
    const double h = std::sqrt(std::max(0.0, r2 - rc2));
    out_center = pa + offset + h * unit_nt;
    return true;
}

bool is_ball_empty(
    const spatial::KDTree& tree,
    const std::vector<Vec3>& pts,
    const Vec3& center,
    double radius,
    std::int64_t i0, std::int64_t i1, std::int64_t i2) {
    const double query_pt[3] = {center.x, center.y, center.z};
    const double r_tol = radius * (1.0 - 1e-6);
    if (r_tol <= 0.0) return true;
    const auto res = tree.query_radius(query_pt, 1, r_tol);
    const double r_tol2 = r_tol * r_tol;
    for (std::size_t j = 0; j < res.indices.size(); ++j) {
        const std::int64_t idx = res.indices[j];
        if (idx == i0 || idx == i1 || idx == i2) continue;
        if (norm2(pts[static_cast<std::size_t>(idx)] - center) < r_tol2) {
            return false;
        }
    }
    return true;
}

}  // namespace

PoissonMeshResult poisson_surface_reconstruction(
    const double* points,
    std::size_t n_points,
    const double* normals,
    int depth,
    double point_weight,
    double scale) {
    if (n_points == 0) {
        throw std::invalid_argument("points must be non-empty");
    }
    if (!points || !normals) {
        throw std::invalid_argument("points and normals must not be null");
    }
    if (depth < 2 || depth > 9) {
        throw std::invalid_argument("depth must be in [2, 9]");
    }
    if (!std::isfinite(point_weight) || point_weight < 0.0) {
        throw std::invalid_argument("point_weight must be finite and non-negative");
    }
    if (!std::isfinite(scale) || scale <= 1.0) {
        throw std::invalid_argument("scale must be finite and > 1.0");
    }

    std::vector<Vec3> pts(n_points);
    std::vector<Vec3> nrms(n_points);
    Vec3 min_pt{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()};
    Vec3 max_pt{
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()};

    for (std::size_t i = 0; i < n_points; ++i) {
        const double px = points[i * 3 + 0];
        const double py = points[i * 3 + 1];
        const double pz = points[i * 3 + 2];
        const double nx = normals[i * 3 + 0];
        const double ny = normals[i * 3 + 1];
        const double nz = normals[i * 3 + 2];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
            throw std::invalid_argument("points must contain only finite coordinates");
        }
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
            throw std::invalid_argument("normals must contain only finite coordinates");
        }
        const double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nlen <= 1e-8) {
            throw std::invalid_argument("normals must be non-zero");
        }
        const double inv = 1.0 / nlen;
        pts[i] = {px, py, pz};
        nrms[i] = {nx * inv, ny * inv, nz * inv};

        min_pt.x = std::min(min_pt.x, px);
        min_pt.y = std::min(min_pt.y, py);
        min_pt.z = std::min(min_pt.z, pz);
        max_pt.x = std::max(max_pt.x, px);
        max_pt.y = std::max(max_pt.y, py);
        max_pt.z = std::max(max_pt.z, pz);
    }

    const double extent = std::max({
        max_pt.x - min_pt.x,
        max_pt.y - min_pt.y,
        max_pt.z - min_pt.z});
    if (extent <= 1e-12) {
        throw std::invalid_argument("points must have positive bounding box extent");
    }

    const Vec3 center{
        0.5 * (min_pt.x + max_pt.x),
        0.5 * (min_pt.y + max_pt.y),
        0.5 * (min_pt.z + max_pt.z)};
    const double length = extent * scale;
    const Vec3 origin{
        center.x - 0.5 * length,
        center.y - 0.5 * length,
        center.z - 0.5 * length};

    const int base_depth = std::min(depth, 7);
    const std::size_t g = std::size_t{1} << base_depth;
    const std::size_t n_vox = g * g * g;
    const double h = length / static_cast<double>(g);
    const int g_i = static_cast<int>(g);

    // Pass 1: splat unit density for sampling density compensation & vertex densities
    std::vector<double> splat_density(n_vox, 0.0);
    for (std::size_t i = 0; i < n_points; ++i) {
        const double u = (pts[i].x - origin.x) / h - 0.5;
        const double v = (pts[i].y - origin.y) / h - 0.5;
        const double w = (pts[i].z - origin.z) / h - 0.5;
        const int ix = static_cast<int>(std::floor(u));
        const int iy = static_cast<int>(std::floor(v));
        const int iz = static_cast<int>(std::floor(w));
        const double fx = u - static_cast<double>(ix);
        const double fy = v - static_cast<double>(iy);
        const double fz = w - static_cast<double>(iz);
        const double wxs[2] = {1.0 - fx, fx};
        const double wys[2] = {1.0 - fy, fy};
        const double wzs[2] = {1.0 - fz, fz};

        for (int cz = 0; cz < 2; ++cz) {
            const int gz = iz + cz;
            if (gz < 0 || gz >= g_i) continue;
            for (int cy = 0; cy < 2; ++cy) {
                const int gy = iy + cy;
                if (gy < 0 || gy >= g_i) continue;
                for (int cx = 0; cx < 2; ++cx) {
                    const int gx = ix + cx;
                    if (gx < 0 || gx >= g_i) continue;
                    splat_density[grid_idx(
                        static_cast<std::size_t>(gx),
                        static_cast<std::size_t>(gy),
                        static_cast<std::size_t>(gz), g)] += wxs[cx] * wys[cy] * wzs[cz];
                }
            }
        }
    }

    // Pass 2: splat divergence RHS and screening mass diagonal
    const double alpha_grid = 4.0 * point_weight / static_cast<double>(g);
    std::vector<double> diag(n_vox, 0.0);
    std::vector<double> rhs(n_vox, 0.0);
    std::vector<double> pt_weights(n_points, 1.0);

    for (std::size_t i = 0; i < n_points; ++i) {
        const double u = (pts[i].x - origin.x) / h - 0.5;
        const double v = (pts[i].y - origin.y) / h - 0.5;
        const double w = (pts[i].z - origin.z) / h - 0.5;
        const double rho = trilinear_sample(splat_density.data(), g, u, v, w);
        const double wi = 1.0 / std::max(rho, 1e-6);
        pt_weights[i] = wi;

        const int ix = static_cast<int>(std::floor(u));
        const int iy = static_cast<int>(std::floor(v));
        const int iz = static_cast<int>(std::floor(w));
        const double fx = u - static_cast<double>(ix);
        const double fy = v - static_cast<double>(iy);
        const double fz = w - static_cast<double>(iz);
        const double wxs[2] = {1.0 - fx, fx};
        const double wys[2] = {1.0 - fy, fy};
        const double wzs[2] = {1.0 - fz, fz};
        const double dwxs[2] = {-1.0, 1.0};
        const double dwys[2] = {-1.0, 1.0};
        const double dwzs[2] = {-1.0, 1.0};
        const Vec3& nrm = nrms[i];

        for (int cz = 0; cz < 2; ++cz) {
            const int gz = iz + cz;
            if (gz < 0 || gz >= g_i) continue;
            for (int cy = 0; cy < 2; ++cy) {
                const int gy = iy + cy;
                if (gy < 0 || gy >= g_i) continue;
                for (int cx = 0; cx < 2; ++cx) {
                    const int gx = ix + cx;
                    if (gx < 0 || gx >= g_i) continue;
                    const std::size_t idx = grid_idx(
                        static_cast<std::size_t>(gx),
                        static_cast<std::size_t>(gy),
                        static_cast<std::size_t>(gz), g);
                    const double bw = wxs[cx] * wys[cy] * wzs[cz];
                    const double dbx = dwxs[cx] * wys[cy] * wzs[cz];
                    const double dby = wxs[cx] * dwys[cy] * wzs[cz];
                    const double dbz = wxs[cx] * wys[cy] * dwzs[cz];
                    diag[idx] += alpha_grid * wi * bw;
                    rhs[idx] += -wi * (nrm.x * dbx + nrm.y * dby + nrm.z * dbz);
                }
            }
        }
    }

    std::vector<double> chi;
    const bool zero_mean = (alpha_grid <= 0.0);
    solve_screened_poisson_mg_pcg(g, diag, rhs, chi, zero_mean);

    double w_sum = 0.0;
    double chi_sum = 0.0;
    for (std::size_t i = 0; i < n_points; ++i) {
        const double u = (pts[i].x - origin.x) / h - 0.5;
        const double v = (pts[i].y - origin.y) / h - 0.5;
        const double w = (pts[i].z - origin.z) / h - 0.5;
        chi_sum += pt_weights[i] * trilinear_sample(chi.data(), g, u, v, w);
        w_sum += pt_weights[i];
    }
    const double iso = (w_sum > 0.0) ? (chi_sum / w_sum) : 0.0;

    if (depth > 7) {
        return refine_sparse_and_extract(chi, g, iso, pts, nrms, origin, length, depth, point_weight);
    }

    // Extract isosurface via slimcv::marching_cubes (Lewiner topological guarantee)
    std::vector<float> chi_f32(n_vox);
    for (std::size_t i = 0; i < n_vox; ++i) {
        chi_f32[i] = static_cast<float>(chi[i]);
    }
    const MarchingCubesMesh mc = marching_cubes(chi_f32.data(), {g, g, g}, iso, 1, false, nullptr);

    PoissonMeshResult out;
    const std::size_t nv = mc.vertices.size();
    out.vertices.resize(nv * 3);
    out.densities.resize(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        const double vx = static_cast<double>(mc.vertices[i][0]);
        const double vy = static_cast<double>(mc.vertices[i][1]);
        const double vz = static_cast<double>(mc.vertices[i][2]);
        out.vertices[i * 3 + 0] = origin.x + (vx + 0.5) * h;
        out.vertices[i * 3 + 1] = origin.y + (vy + 0.5) * h;
        out.vertices[i * 3 + 2] = origin.z + (vz + 0.5) * h;
        out.densities[i] = trilinear_sample(splat_density.data(), g, vx, vy, vz);
    }

    out.faces.reserve(mc.faces.size() * 3);
    for (const auto& f : mc.faces) {
        const auto i0 = static_cast<std::int64_t>(f[0]);
        const auto i1 = static_cast<std::int64_t>(f[1]);
        const auto i2 = static_cast<std::int64_t>(f[2]);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
        // Reverse winding so faces are outward CCW when interior is chi > iso
        const Vec3 p0{out.vertices[static_cast<std::size_t>(i0) * 3 + 0],
                      out.vertices[static_cast<std::size_t>(i0) * 3 + 1],
                      out.vertices[static_cast<std::size_t>(i0) * 3 + 2]};
        const Vec3 p1{out.vertices[static_cast<std::size_t>(i2) * 3 + 0],
                      out.vertices[static_cast<std::size_t>(i2) * 3 + 1],
                      out.vertices[static_cast<std::size_t>(i2) * 3 + 2]};
        const Vec3 p2{out.vertices[static_cast<std::size_t>(i1) * 3 + 0],
                      out.vertices[static_cast<std::size_t>(i1) * 3 + 1],
                      out.vertices[static_cast<std::size_t>(i1) * 3 + 2]};
        if (norm2(cross(p1 - p0, p2 - p0)) <= 1e-24) continue;
        out.faces.push_back(i0);
        out.faces.push_back(i2);
        out.faces.push_back(i1);
    }
    return out;
}

BpaMeshResult ball_pivoting_mesh(
    const double* points,
    std::size_t n_points,
    const double* normals,
    const double* radii,
    std::size_t n_radii) {
    if (n_points == 0) {
        throw std::invalid_argument("points must be non-empty");
    }
    if (!points || !normals) {
        throw std::invalid_argument("points and normals must not be null");
    }
    if (n_radii == 0 || !radii) {
        throw std::invalid_argument("radii must be non-empty");
    }
    for (std::size_t r_idx = 0; r_idx < n_radii; ++r_idx) {
        if (!std::isfinite(radii[r_idx]) || radii[r_idx] <= 0.0) {
            throw std::invalid_argument("all radii must be finite and positive");
        }
    }

    std::vector<Vec3> pts(n_points);
    std::vector<Vec3> nrms(n_points);
    for (std::size_t i = 0; i < n_points; ++i) {
        const double px = points[i * 3 + 0];
        const double py = points[i * 3 + 1];
        const double pz = points[i * 3 + 2];
        const double nx = normals[i * 3 + 0];
        const double ny = normals[i * 3 + 1];
        const double nz = normals[i * 3 + 2];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
            throw std::invalid_argument("points must contain only finite coordinates");
        }
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
            throw std::invalid_argument("normals must contain only finite coordinates");
        }
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len <= 1e-8) {
            throw std::invalid_argument("normals must be non-zero");
        }
        const double inv = 1.0 / len;
        pts[i] = {px, py, pz};
        nrms[i] = {nx * inv, ny * inv, nz * inv};
    }

    BpaMeshResult result;
    result.vertices.assign(points, points + n_points * 3);
    if (n_points < 3) {
        return result;
    }

    spatial::KDTree tree(points, n_points, 3, spatial::DistanceKind::l2);

    struct EdgeInfo {
        int count = 0;
        std::int64_t u = -1;
        std::int64_t v = -1;
        std::int64_t opp = -1;
        Vec3 ball_center{};
    };

    struct ActiveEdge {
        std::int64_t u = -1;
        std::int64_t v = -1;
    };

    std::unordered_map<std::uint64_t, EdgeInfo> edge_map;
    std::unordered_set<TriKey, TriKeyHash> tri_set;
    std::vector<std::int64_t> vert_tri_count(n_points, 0);
    std::vector<std::int64_t> vert_bnd_deg(n_points, 0);
    std::deque<ActiveEdge> front;

    auto is_inner_vertex = [&](std::int64_t v) -> bool {
        const auto uv = static_cast<std::size_t>(v);
        return vert_tri_count[uv] > 0 && vert_bnd_deg[uv] == 0;
    };

    auto can_add_edge = [&](std::int64_t a, std::int64_t b) -> bool {
        auto it = edge_map.find(make_edge_key(a, b));
        if (it == edge_map.end()) return true;
        if (it->second.count >= 2) return false;
        // For manifold gluing, existing directed boundary edge must run b -> a
        return it->second.u == b && it->second.v == a;
    };

    auto commit_edge = [&](std::int64_t a, std::int64_t b, std::int64_t opp, const Vec3& ball_c) {
        const std::uint64_t key = make_edge_key(a, b);
        auto it = edge_map.find(key);
        if (it == edge_map.end()) {
            edge_map.emplace(key, EdgeInfo{1, a, b, opp, ball_c});
            ++vert_bnd_deg[static_cast<std::size_t>(a)];
            ++vert_bnd_deg[static_cast<std::size_t>(b)];
            front.push_back({a, b});
        } else {
            it->second.count = 2;
            --vert_bnd_deg[static_cast<std::size_t>(a)];
            --vert_bnd_deg[static_cast<std::size_t>(b)];
        }
    };

    auto add_triangle = [&](std::int64_t i0, std::int64_t i1, std::int64_t i2, const Vec3& ball_c) {
        tri_set.insert(make_tri_key(i0, i1, i2));
        result.faces.push_back(i0);
        result.faces.push_back(i1);
        result.faces.push_back(i2);
        ++vert_tri_count[static_cast<std::size_t>(i0)];
        ++vert_tri_count[static_cast<std::size_t>(i1)];
        ++vert_tri_count[static_cast<std::size_t>(i2)];
        commit_edge(i0, i1, i2, ball_c);
        commit_edge(i1, i2, i0, ball_c);
        commit_edge(i2, i0, i1, ball_c);
    };

    constexpr double kPi = 3.14159265358979323846;

    auto expand_front = [&](double r) {
        struct PivotCandidate {
            double angle = 0.0;
            std::int64_t k = -1;
            Vec3 center{};
        };
        std::vector<PivotCandidate> candidates;

        while (!front.empty()) {
            const ActiveEdge ae = front.front();
            front.pop_front();

            auto eit = edge_map.find(make_edge_key(ae.u, ae.v));
            if (eit == edge_map.end()) continue;
            const EdgeInfo info = eit->second;
            if (info.count != 1 || info.u != ae.u || info.v != ae.v) continue;

            const Vec3& pu = pts[static_cast<std::size_t>(info.u)];
            const Vec3& pv = pts[static_cast<std::size_t>(info.v)];
            const Vec3& popp = pts[static_cast<std::size_t>(info.opp)];
            const Vec3 edge_vec = pv - pu;
            const double edge_len = norm(edge_vec);
            if (edge_len <= 1e-12 || edge_len > 2.0 * r * (1.0 + 1e-9)) continue;

            const Vec3 e_hat = (1.0 / edge_len) * edge_vec;
            const Vec3 mid = 0.5 * (pu + pv);
            const Vec3 u0_raw = info.ball_center - mid;
            const double u0_len = norm(u0_raw);
            if (u0_len <= 1e-12) continue;
            const Vec3 u0 = (1.0 / u0_len) * u0_raw;
            const Vec3 u1 = cross(e_hat, u0);

            // In-plane perpendicular direction from edge toward opp (to distinguish 0 vs 2*pi)
            Vec3 d_opp = popp - pu;
            d_opp = d_opp - dot(d_opp, e_hat) * e_hat;
            const double d_opp_len = norm(d_opp);
            if (d_opp_len > 1e-12) d_opp = (1.0 / d_opp_len) * d_opp;

            const double mid_pt[3] = {mid.x, mid.y, mid.z};
            const auto nbrs = tree.query_radius(mid_pt, 1, 2.0 * r * 1.001);

            candidates.clear();
            for (std::int64_t k : nbrs.indices) {
                if (k == info.u || k == info.v || k == info.opp) continue;
                if (is_inner_vertex(k)) continue;
                if (tri_set.find(make_tri_key(info.v, info.u, k)) != tri_set.end()) continue;
                if (!can_add_edge(info.u, k) || !can_add_edge(k, info.v)) continue;

                const Vec3& pk = pts[static_cast<std::size_t>(k)];
                Vec3 ck{};
                if (!compute_ball_center_oriented(
                        pv, pu, pk,
                        nrms[static_cast<std::size_t>(info.v)],
                        nrms[static_cast<std::size_t>(info.u)],
                        nrms[static_cast<std::size_t>(k)],
                        r, ck)) {
                    continue;
                }

                const Vec3 d_ck = ck - mid;
                const double x0 = dot(d_ck, u0);
                const double x1 = dot(d_ck, u1);
                double theta = std::atan2(x1, x0);
                if (theta < -1e-9) {
                    theta += 2.0 * kPi;
                } else if (std::abs(theta) <= 1e-9) {
                    Vec3 d_k = pk - pu;
                    d_k = d_k - dot(d_k, e_hat) * e_hat;
                    const double dk_len = norm(d_k);
                    if (dk_len > 1e-12) d_k = (1.0 / dk_len) * d_k;
                    if (dot(d_k, d_opp) > 0.5) {
                        continue;  // Folded onto same side as opp
                    }
                    theta = 0.0;
                }
                candidates.push_back({theta, k, ck});
            }

            std::sort(candidates.begin(), candidates.end(), [](const PivotCandidate& a, const PivotCandidate& b) {
                if (a.angle != b.angle) return a.angle < b.angle;
                return a.k < b.k;
            });

            for (const PivotCandidate& cand : candidates) {
                if (!is_ball_empty(tree, pts, cand.center, r, info.v, info.u, cand.k)) {
                    continue;
                }
                add_triangle(info.v, info.u, cand.k, cand.center);
                break;
            }
        }
    };

    for (std::size_t r_idx = 0; r_idx < n_radii; ++r_idx) {
        const double r = radii[r_idx];

        // Re-enqueue existing boundary edges compatible with current ball radius
        std::vector<std::uint64_t> keys;
        keys.reserve(edge_map.size());
        for (const auto& kv : edge_map) {
            if (kv.second.count == 1) keys.push_back(kv.first);
        }
        std::sort(keys.begin(), keys.end());
        for (std::uint64_t ek : keys) {
            EdgeInfo& info = edge_map.at(ek);
            const Vec3& pu = pts[static_cast<std::size_t>(info.u)];
            const Vec3& pv = pts[static_cast<std::size_t>(info.v)];
            const Vec3& popp = pts[static_cast<std::size_t>(info.opp)];
            if (norm(pv - pu) > 2.0 * r) continue;
            Vec3 new_center{};
            if (compute_ball_center_oriented(
                    pu, pv, popp,
                    nrms[static_cast<std::size_t>(info.u)],
                    nrms[static_cast<std::size_t>(info.v)],
                    nrms[static_cast<std::size_t>(info.opp)],
                    r, new_center)) {
                info.ball_center = new_center;
                front.push_back({info.u, info.v});
            }
        }
        expand_front(r);

        // Find seed triangles among unused vertices
        for (std::size_t a_u = 0; a_u < n_points; ++a_u) {
            if (vert_tri_count[a_u] > 0) continue;
            const auto a = static_cast<std::int64_t>(a_u);
            const double qa[3] = {pts[a_u].x, pts[a_u].y, pts[a_u].z};
            const auto nbrs = tree.query_radius(qa, 1, 2.0 * r * 1.001);

            struct DistIdx {
                double d2;
                std::int64_t idx;
            };
            std::vector<DistIdx> cand_nbrs;
            cand_nbrs.reserve(nbrs.indices.size());
            for (std::size_t j = 0; j < nbrs.indices.size(); ++j) {
                const std::int64_t nb = nbrs.indices[j];
                if (nb == a) continue;
                if (vert_tri_count[static_cast<std::size_t>(nb)] > 0) continue;
                cand_nbrs.push_back({nbrs.distances[j] * nbrs.distances[j], nb});
            }
            std::sort(cand_nbrs.begin(), cand_nbrs.end(), [](const DistIdx& x, const DistIdx& y) {
                if (x.d2 != y.d2) return x.d2 < y.d2;
                return x.idx < y.idx;
            });
            const std::size_t cap = std::min<std::size_t>(cand_nbrs.size(), 24);

            bool seeded = false;
            for (std::size_t bi = 0; bi < cap && !seeded; ++bi) {
                const std::int64_t b = cand_nbrs[bi].idx;
                for (std::size_t ci = bi + 1; ci < cap && !seeded; ++ci) {
                    const std::int64_t c = cand_nbrs[ci].idx;
                    if (vert_tri_count[static_cast<std::size_t>(b)] > 0 ||
                        vert_tri_count[static_cast<std::size_t>(c)] > 0) {
                        continue;
                    }
                    std::int64_t v0 = a, v1 = b, v2 = c;
                    const Vec3 nt = cross(pts[static_cast<std::size_t>(v1)] - pts[a_u],
                                          pts[static_cast<std::size_t>(v2)] - pts[a_u]);
                    const Vec3 n_avg = nrms[a_u] + nrms[static_cast<std::size_t>(v1)] + nrms[static_cast<std::size_t>(v2)];
                    if (dot(nt, n_avg) < 0.0) {
                        std::swap(v1, v2);
                    }
                    if (!can_add_edge(v0, v1) || !can_add_edge(v1, v2) || !can_add_edge(v2, v0)) {
                        continue;
                    }
                    Vec3 ball_c{};
                    if (!compute_ball_center_oriented(
                            pts[static_cast<std::size_t>(v0)],
                            pts[static_cast<std::size_t>(v1)],
                            pts[static_cast<std::size_t>(v2)],
                            nrms[static_cast<std::size_t>(v0)],
                            nrms[static_cast<std::size_t>(v1)],
                            nrms[static_cast<std::size_t>(v2)],
                            r, ball_c)) {
                        continue;
                    }
                    if (!is_ball_empty(tree, pts, ball_c, r, v0, v1, v2)) {
                        continue;
                    }
                    add_triangle(v0, v1, v2, ball_c);
                    seeded = true;
                }
            }
            if (seeded) {
                expand_front(r);
            }
        }
    }

    return result;
}

}  // namespace slimcv::vision3d
