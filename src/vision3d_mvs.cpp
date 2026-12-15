#include "slimcv/vision3d_recon.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"

#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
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

inline double norm2(const Vec3& a) noexcept {
    return dot(a, a);
}

inline Vec3 normalize_vec(const Vec3& a) noexcept {
    const double l2 = norm2(a);
    if (l2 > 0.0) {
        const double inv = 1.0 / std::sqrt(l2);
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return {0.0, 0.0, -1.0};
}

using Mat3 = std::array<double, 9>;

inline Vec3 mul3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z,
    };
}

inline Mat3 mul3(const Mat3& a, const Mat3& b) noexcept {
    Mat3 c{};
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            c[static_cast<std::size_t>(r * 3 + col)] =
                a[static_cast<std::size_t>(r * 3 + 0)] * b[static_cast<std::size_t>(0 * 3 + col)] +
                a[static_cast<std::size_t>(r * 3 + 1)] * b[static_cast<std::size_t>(1 * 3 + col)] +
                a[static_cast<std::size_t>(r * 3 + 2)] * b[static_cast<std::size_t>(2 * 3 + col)];
        }
    }
    return c;
}

bool invert_mat3(const Mat3& m, Mat3& inv_out) noexcept {
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::abs(det) <= 1e-15 || !std::isfinite(det)) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv_out[0] = c00 * inv_det;
    inv_out[1] = (m[2] * m[7] - m[1] * m[8]) * inv_det;
    inv_out[2] = (m[1] * m[5] - m[2] * m[4]) * inv_det;
    inv_out[3] = c01 * inv_det;
    inv_out[4] = (m[0] * m[8] - m[2] * m[6]) * inv_det;
    inv_out[5] = (m[2] * m[3] - m[0] * m[5]) * inv_det;
    inv_out[6] = c02 * inv_det;
    inv_out[7] = (m[1] * m[6] - m[0] * m[7]) * inv_det;
    inv_out[8] = (m[0] * m[4] - m[1] * m[3]) * inv_det;
    return true;
}

struct Camera {
    Mat3 K{};
    Mat3 K_inv{};
    Mat3 R_c2w{};
    Vec3 t_c2w{};
    Mat3 R_w2c{};
    Vec3 t_w2c{};
    std::size_t height = 0;
    std::size_t width = 0;
    const double* img = nullptr;
};

struct RelPose {
    std::size_t src_idx = 0;
    Mat3 R_sr{};
    Vec3 t_sr{};
};

struct Hypothesis {
    double depth = 1.0;
    Vec3 normal{0.0, 0.0, -1.0};
    double cost = 2.0;
};

// Deterministic fast PRNG (SplitMix64)
struct FastRng {
    std::uint64_t state = 0;
    explicit FastRng(std::uint64_t seed) noexcept : state(seed) {}
    std::uint64_t next_u64() noexcept {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * uniform01();
    }
};

double bilinear_sample(const double* img, std::size_t h, std::size_t w, double u, double v) noexcept {
    const std::size_t x0 = static_cast<std::size_t>(std::floor(u));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(v));
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);

    const double i00 = img[y0 * w + x0];
    const double i10 = img[y0 * w + x1];
    const double i01 = img[y1 * w + x0];
    const double i11 = img[y1 * w + x1];

    const double i0 = i00 + (i10 - i00) * fx;
    const double i1 = i01 + (i11 - i01) * fx;
    return i0 + (i1 - i0) * fy;
}

double sample_depth_safe(const std::vector<double>& dmap, std::size_t h, std::size_t w, double u, double v) noexcept {
    const std::size_t x0 = static_cast<std::size_t>(std::floor(u));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(v));
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const double d00 = dmap[y0 * w + x0];
    const double d10 = dmap[y0 * w + x1];
    const double d01 = dmap[y1 * w + x0];
    const double d11 = dmap[y1 * w + x1];
    const double dmin = std::min({d00, d10, d01, d11});
    const double dmax = std::max({d00, d10, d01, d11});
    if (dmax - dmin > 0.05 * std::max(dmin, 1e-6)) {
        const std::size_t xn = static_cast<std::size_t>(std::llround(u));
        const std::size_t yn = static_cast<std::size_t>(std::llround(v));
        return dmap[std::min(yn, h - 1) * w + std::min(xn, w - 1)];
    }
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const double d0 = d00 + (d10 - d00) * fx;
    const double d1 = d01 + (d11 - d01) * fx;
    return d0 + (d1 - d0) * fy;
}

struct PatchSample {
    double u = 0.0;
    double v = 0.0;
    double w = 0.0;
    double ir = 0.0;
};

struct PatchWorkspace {
    std::vector<PatchSample> samples;
    std::vector<double> view_costs;
    std::vector<double> geo_costs;
};

void build_bilateral_patch(
    const Camera& ref_cam,
    std::size_t u,
    std::size_t v,
    int window_radius,
    PatchWorkspace& ws) {
    ws.samples.clear();
    const int r = window_radius;
    const int x_lo = std::max(0, static_cast<int>(u) - r);
    const int x_hi = std::min(static_cast<int>(ref_cam.width) - 1, static_cast<int>(u) + r);
    const int y_lo = std::max(0, static_cast<int>(v) - r);
    const int y_hi = std::min(static_cast<int>(ref_cam.height) - 1, static_cast<int>(v) + r);

    const double sigma_s = std::max(1.0, 0.75 * static_cast<double>(r));
    const double inv_2s2 = 0.5 / (sigma_s * sigma_s);
    const double sigma_c = 0.1;
    const double inv_2c2 = 0.5 / (sigma_c * sigma_c);

    const double i_center = ref_cam.img[v * ref_cam.width + u];
    double w_sum = 0.0;

    for (int py = y_lo; py <= y_hi; ++py) {
        const double dy = static_cast<double>(py - static_cast<int>(v));
        for (int px = x_lo; px <= x_hi; ++px) {
            const double dx = static_cast<double>(px - static_cast<int>(u));
            const double ir = ref_cam.img[static_cast<std::size_t>(py) * ref_cam.width + static_cast<std::size_t>(px)];
            const double dc = ir - i_center;
            const double wt = std::exp(-(dx * dx + dy * dy) * inv_2s2 - (dc * dc) * inv_2c2);
            ws.samples.push_back({static_cast<double>(px), static_cast<double>(py), wt, ir});
            w_sum += wt;
        }
    }
    const double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 1.0;
    for (PatchSample& s : ws.samples) {
        s.w *= inv_w;
    }
}

double eval_photometric_cost(
    const Camera& ref_cam,
    const std::vector<Camera>& cams,
    const std::vector<RelPose>& rels,
    const Vec3& ray_center,
    double depth,
    const Vec3& normal,
    PatchWorkspace& ws,
    std::size_t top_k) {
    const double c0 = dot(normal, ray_center) * depth;
    if (c0 >= -1e-9 || !std::isfinite(c0)) {
        return 2.0;
    }
    const double inv_c0 = 1.0 / c0;
    const std::size_t n_src = rels.size();
    ws.view_costs.resize(n_src);

    for (std::size_t si = 0; si < n_src; ++si) {
        const RelPose& rp = rels[si];
        const Camera& src_cam = cams[rp.src_idx];
        const double max_u = static_cast<double>(src_cam.width - 1);
        const double max_v = static_cast<double>(src_cam.height - 1);

        // M_sr = R_sr + (1/c0) * t_sr * n^T
        Mat3 M{};
        M[0] = rp.R_sr[0] + rp.t_sr.x * normal.x * inv_c0;
        M[1] = rp.R_sr[1] + rp.t_sr.x * normal.y * inv_c0;
        M[2] = rp.R_sr[2] + rp.t_sr.x * normal.z * inv_c0;
        M[3] = rp.R_sr[3] + rp.t_sr.y * normal.x * inv_c0;
        M[4] = rp.R_sr[4] + rp.t_sr.y * normal.y * inv_c0;
        M[5] = rp.R_sr[5] + rp.t_sr.y * normal.z * inv_c0;
        M[6] = rp.R_sr[6] + rp.t_sr.z * normal.x * inv_c0;
        M[7] = rp.R_sr[7] + rp.t_sr.z * normal.y * inv_c0;
        M[8] = rp.R_sr[8] + rp.t_sr.z * normal.z * inv_c0;

        const Mat3 H = mul3(src_cam.K, mul3(M, ref_cam.K_inv));

        double w_valid = 0.0;
        double sum_r = 0.0;
        double sum_s = 0.0;
        double sum_rr = 0.0;
        double sum_ss = 0.0;
        double sum_rs = 0.0;
        double sum_abs = 0.0;

        for (const PatchSample& ps : ws.samples) {
            const double px = H[0] * ps.u + H[1] * ps.v + H[2];
            const double py = H[3] * ps.u + H[4] * ps.v + H[5];
            const double pz = H[6] * ps.u + H[7] * ps.v + H[8];
            if (pz <= 1e-6) continue;
            const double inv_pz = 1.0 / pz;
            const double us = px * inv_pz;
            const double vs = py * inv_pz;
            if (us < -1e-9 || us > max_u + 1e-9 || vs < -1e-9 || vs > max_v + 1e-9) continue;
            const double uc = std::clamp(us, 0.0, max_u);
            const double vc = std::clamp(vs, 0.0, max_v);

            const double is_val = bilinear_sample(src_cam.img, src_cam.height, src_cam.width, uc, vc);
            const double w = ps.w;
            const double ir = ps.ir;
            w_valid += w;
            sum_r += w * ir;
            sum_s += w * is_val;
            sum_rr += w * ir * ir;
            sum_ss += w * is_val * is_val;
            sum_rs += w * ir * is_val;
            sum_abs += w * std::abs(ir - is_val);
        }

        if (w_valid < 0.5) {
            ws.view_costs[si] = 2.0;
            continue;
        }
        const double inv_wv = 1.0 / w_valid;
        const double mu_r = sum_r * inv_wv;
        const double mu_s = sum_s * inv_wv;
        const double var_r = std::max(0.0, sum_rr * inv_wv - mu_r * mu_r);
        const double var_s = std::max(0.0, sum_ss * inv_wv - mu_s * mu_s);
        const double cov_rs = sum_rs * inv_wv - mu_r * mu_s;

        if (var_r > 1e-8 && var_s > 1e-8) {
            const double zncc = std::clamp(cov_rs / std::sqrt(var_r * var_s), -1.0, 1.0);
            ws.view_costs[si] = 1.0 - zncc;
        } else {
            ws.view_costs[si] = 1.0 + 0.1 * (sum_abs * inv_wv);
        }
    }

    const std::size_t k = std::min(top_k, n_src);
    std::partial_sort(ws.view_costs.begin(), ws.view_costs.begin() + static_cast<std::ptrdiff_t>(k), ws.view_costs.end());
    double sum_k = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sum_k += ws.view_costs[i];
    }
    return sum_k / static_cast<double>(k);
}

struct GeoCheckResult {
    double geo_cost = 0.0;
    std::size_t n_consistent = 0;
    std::size_t n_checked = 0;
};

GeoCheckResult eval_geometric_consistency(
    const Camera& ref_cam,
    const std::vector<Camera>& cams,
    const std::vector<std::size_t>& geo_src_indices,
    const std::vector<std::vector<double>>& src_depths,
    double u, double v,
    const Vec3& ray_center,
    double depth,
    PatchWorkspace& ws) {
    GeoCheckResult res;
    if (geo_src_indices.empty()) return res;

    const Vec3 X_ref = depth * ray_center;
    const Vec3 X_world = mul3(ref_cam.R_c2w, X_ref) + ref_cam.t_c2w;
    ws.geo_costs.clear();

    for (std::size_t gi = 0; gi < geo_src_indices.size(); ++gi) {
        const std::size_t s_idx = geo_src_indices[gi];
        const Camera& src_cam = cams[s_idx];
        const Vec3 X_src = mul3(src_cam.R_w2c, X_world) + src_cam.t_w2c;
        if (X_src.z <= 1e-6) {
            ws.geo_costs.push_back(1.0);
            continue;
        }
        const Vec3 q_src = mul3(src_cam.K, X_src);
        const double us = q_src.x / q_src.z;
        const double vs = q_src.y / q_src.z;
        const double max_u = static_cast<double>(src_cam.width - 1);
        const double max_v = static_cast<double>(src_cam.height - 1);
        if (us < -1e-9 || us > max_u + 1e-9 ||
            vs < -1e-9 || vs > max_v + 1e-9) {
            continue;
        }
        ++res.n_checked;

        const double d_src = sample_depth_safe(
            src_depths[gi], src_cam.height, src_cam.width,
            std::clamp(us, 0.0, max_u), std::clamp(vs, 0.0, max_v));
        const Vec3 ray_src = mul3(src_cam.K_inv, Vec3{us, vs, 1.0});
        const Vec3 X_src_back = d_src * ray_src;
        const Vec3 X_world_back = mul3(src_cam.R_c2w, X_src_back) + src_cam.t_c2w;
        const Vec3 X_ref_back = mul3(ref_cam.R_w2c, X_world_back) + ref_cam.t_w2c;
        if (X_ref_back.z <= 1e-6) {
            ws.geo_costs.push_back(1.0);
            continue;
        }
        const Vec3 q_ref_back = mul3(ref_cam.K, X_ref_back);
        const double ur = q_ref_back.x / q_ref_back.z;
        const double vr = q_ref_back.y / q_ref_back.z;
        const double err_px = std::hypot(ur - u, vr - v);
        const double rel_z = std::abs(X_ref_back.z - depth) / std::max(depth, 1e-9);
        if (err_px < 2.0 && rel_z < 0.03) {
            ++res.n_consistent;
        }
        const double pen = std::min(1.0, 0.25 * err_px + 25.0 * rel_z);
        ws.geo_costs.push_back(pen);
    }

    if (ws.geo_costs.empty()) {
        res.geo_cost = 1.0;
        return res;
    }
    std::sort(ws.geo_costs.begin(), ws.geo_costs.end());
    const std::size_t k = std::min<std::size_t>(ws.geo_costs.size(), std::max<std::size_t>(1, (ws.geo_costs.size() + 1) / 2));
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) sum += ws.geo_costs[i];
    res.geo_cost = sum / static_cast<double>(k);
    return res;
}

Vec3 random_front_normal(FastRng& rng, const Vec3& unit_ray) noexcept {
    for (int tries = 0; tries < 16; ++tries) {
        const double z = rng.uniform(-1.0, 0.0);
        const double phi = rng.uniform(0.0, 6.28318530717958647692);
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const Vec3 n{r * std::cos(phi), r * std::sin(phi), z};
        if (dot(n, unit_ray) < -0.1) {
            return n;
        }
    }
    return {-unit_ray.x, -unit_ray.y, -unit_ray.z};
}

double random_depth(FastRng& rng, double d_min, double d_max, bool inv_uniform) noexcept {
    if (inv_uniform) {
        const double inv_lo = 1.0 / d_max;
        const double inv_hi = 1.0 / d_min;
        const double inv_d = rng.uniform(inv_lo, inv_hi);
        return std::clamp(1.0 / inv_d, d_min, d_max);
    }
    return rng.uniform(d_min, d_max);
}

struct GpuMvsBatchHelper {
    const Camera& ref_cam;
    std::vector<double> src_imgs_flat;
    std::vector<gpu_heavy::MvsSrcViewDesc> src_views;
    std::size_t top_k = 1;
    int window_radius = 3;
    slimcv::gpu::GpuBackend backend = slimcv::gpu::GpuBackend::cpu;
    bool active = false;

    GpuMvsBatchHelper(
        const Camera& ref,
        const std::vector<Camera>& cams,
        const std::vector<RelPose>& rels,
        int win_r,
        std::size_t tk,
        std::size_t work_units)
        : ref_cam(ref), top_k(tk), window_radius(win_r) {
        if (rels.empty() || rels.size() > 32) return;
        backend = slimcv::gpu::select_gpu_backend(work_units, 262144);
        if (backend == slimcv::gpu::GpuBackend::cpu) return;

        std::size_t total_elems = 0;
        src_views.resize(rels.size());
        for (std::size_t i = 0; i < rels.size(); ++i) {
            const Camera& sc = cams[rels[i].src_idx];
            src_views[i].img_offset = total_elems;
            src_views[i].height = sc.height;
            src_views[i].width = sc.width;
            std::copy(sc.K.begin(), sc.K.end(), src_views[i].K);
            std::copy(rels[i].R_sr.begin(), rels[i].R_sr.end(), src_views[i].R_sr);
            src_views[i].t_sr[0] = rels[i].t_sr.x;
            src_views[i].t_sr[1] = rels[i].t_sr.y;
            src_views[i].t_sr[2] = rels[i].t_sr.z;
            total_elems += sc.height * sc.width;
        }
        src_imgs_flat.resize(total_elems);
        for (std::size_t i = 0; i < rels.size(); ++i) {
            const Camera& sc = cams[rels[i].src_idx];
            const std::size_t cnt = sc.height * sc.width;
            std::copy(sc.img, sc.img + cnt, src_imgs_flat.data() + src_views[i].img_offset);
        }
        active = true;
    }

    bool eval_batch(
        const std::vector<gpu_heavy::MvsCandInput>& cands,
        std::vector<double>& out_costs) const {
        if (!active) return false;
        out_costs.resize(cands.size());
        if (cands.empty()) return true;
        return gpu_heavy::gpu_patchmatch_mvs_eval(
            ref_cam.img, ref_cam.height, ref_cam.width, ref_cam.K_inv.data(),
            src_imgs_flat.data(), src_imgs_flat.size(),
            src_views.data(), src_views.size(),
            window_radius, top_k,
            cands.data(), out_costs.data(), cands.size(), backend);
    }
};

std::vector<Hypothesis> run_single_view_patchmatch(
    const std::vector<Camera>& cams,
    std::size_t ref_idx,
    double depth_min,
    double depth_max,
    int window_radius,
    int iterations) {
    const Camera& ref_cam = cams[ref_idx];
    const std::size_t h = ref_cam.height;
    const std::size_t w = ref_cam.width;
    const std::size_t npix = h * w;
    const std::size_t m = cams.size();

    std::vector<RelPose> rels;
    rels.reserve(m - 1);
    for (std::size_t s = 0; s < m; ++s) {
        if (s == ref_idx) continue;
        RelPose rp;
        rp.src_idx = s;
        rp.R_sr = mul3(cams[s].R_w2c, ref_cam.R_c2w);
        rp.t_sr = mul3(cams[s].R_w2c, ref_cam.t_c2w - cams[s].t_c2w);
        rels.push_back(rp);
    }
    const std::size_t top_k = (m - 1 <= 2)
        ? (m - 1)
        : std::min<std::size_t>(m - 1, std::max<std::size_t>(2, (m + 1) / 2));

    std::vector<Vec3> rays(npix);
    std::vector<Vec3> unit_rays(npix);
    std::vector<Hypothesis> state(npix);
    const int workers = detail::active_workers(npix);

    const std::size_t patch_side = static_cast<std::size_t>(2 * window_radius + 1);
    const std::size_t gpu_work = npix * rels.size() * patch_side * patch_side;
    GpuMvsBatchHelper gpu_helper(ref_cam, cams, rels, window_radius, top_k, gpu_work);

    bool init_on_gpu = false;
    if (gpu_helper.active) {
        std::vector<gpu_heavy::MvsCandInput> init_cands(npix);
        for (std::size_t v = 0; v < h; ++v) {
            for (std::size_t u = 0; u < w; ++u) {
                const std::size_t idx = v * w + u;
                const Vec3 ray = mul3(ref_cam.K_inv, Vec3{static_cast<double>(u), static_cast<double>(v), 1.0});
                const Vec3 uray = normalize_vec(ray);
                rays[idx] = ray;
                unit_rays[idx] = uray;
                FastRng rng(0x517cc1b727220a95ULL ^ (static_cast<std::uint64_t>(idx) * 0x9e3779b97f4a7c15ULL) ^
                            (static_cast<std::uint64_t>(ref_idx) << 40));
                const double d0 = random_depth(rng, depth_min, depth_max, (idx & 1u) == 0);
                const Vec3 n0 = random_front_normal(rng, uray);
                init_cands[idx] = {static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v), d0, n0.x, n0.y, n0.z};
                state[idx] = {d0, n0, 2.0};
            }
        }
        std::vector<double> init_costs;
        if (gpu_helper.eval_batch(init_cands, init_costs)) {
            for (std::size_t idx = 0; idx < npix; ++idx) {
                state[idx].cost = init_costs[idx];
            }
            init_on_gpu = true;
        }
    }

    if (!init_on_gpu) {
        // Precompute rays & random initialization
        detail::partition(h, workers, [&](std::size_t yb, std::size_t ye, std::size_t) {
            PatchWorkspace ws;
            for (std::size_t v = yb; v < ye; ++v) {
                for (std::size_t u = 0; u < w; ++u) {
                    const std::size_t idx = v * w + u;
                    const Vec3 ray = mul3(ref_cam.K_inv, Vec3{static_cast<double>(u), static_cast<double>(v), 1.0});
                    const Vec3 uray = normalize_vec(ray);
                    rays[idx] = ray;
                    unit_rays[idx] = uray;

                    FastRng rng(0x517cc1b727220a95ULL ^ (static_cast<std::uint64_t>(idx) * 0x9e3779b97f4a7c15ULL) ^
                                (static_cast<std::uint64_t>(ref_idx) << 40));
                    const double d0 = random_depth(rng, depth_min, depth_max, (idx & 1u) == 0);
                    const Vec3 n0 = random_front_normal(rng, uray);

                    build_bilateral_patch(ref_cam, u, v, window_radius, ws);
                    const double c0 = eval_photometric_cost(ref_cam, cams, rels, ray, d0, n0, ws, top_k);
                    state[idx] = {d0, n0, c0};
                }
            }
        });
    }

    constexpr std::array<double, 5> kRefineScales = {0.5, 0.25, 0.1, 0.03, 0.01};
    constexpr std::array<std::pair<int, int>, 8> kOffsets = {{
        {-1, 0}, {1, 0}, {0, -1}, {0, 1},
        {-2, 0}, {2, 0}, {0, -2}, {0, 2},
    }};

    for (int iter = 0; iter < iterations; ++iter) {
        for (std::size_t color = 0; color < 2; ++color) {
            if (init_on_gpu && gpu_helper.active) {
                std::vector<std::size_t> pix_list;
                pix_list.reserve((npix + 1) / 2);
                for (std::size_t v = 0; v < h; ++v) {
                    const std::size_t u_start = (v + color) & 1u;
                    for (std::size_t u = u_start; u < w; u += 2) {
                        pix_list.push_back(v * w + u);
                    }
                }
                const std::size_t n_col = pix_list.size();
                std::vector<FastRng> rngs;
                rngs.reserve(n_col);
                std::vector<gpu_heavy::MvsCandInput> cands;
                cands.reserve(n_col * 9);
                std::vector<std::pair<std::size_t, std::size_t>> spans(n_col);

                for (std::size_t k = 0; k < n_col; ++k) {
                    const std::size_t idx = pix_list[k];
                    const std::size_t v = idx / w;
                    const std::size_t u = idx % w;
                    const Vec3& ray = rays[idx];
                    const Vec3& uray = unit_rays[idx];
                    const std::size_t begin_c = cands.size();

                    for (const auto& off : kOffsets) {
                        const int nu = static_cast<int>(u) + off.first;
                        const int nv = static_cast<int>(v) + off.second;
                        if (nu < 0 || nu >= static_cast<int>(w) || nv < 0 || nv >= static_cast<int>(h)) continue;
                        const std::size_t nidx = static_cast<std::size_t>(nv) * w + static_cast<std::size_t>(nu);
                        const Hypothesis& nb = state[nidx];
                        const double denom = dot(nb.normal, ray);
                        if (denom >= -1e-6) continue;
                        const double d_prop = (nb.depth * dot(nb.normal, rays[nidx])) / denom;
                        if (d_prop < depth_min || d_prop > depth_max || dot(nb.normal, uray) >= -0.05) continue;
                        cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                         d_prop, nb.normal.x, nb.normal.y, nb.normal.z});
                    }
                    FastRng rng(0x6c62272e07bb0142ULL ^
                                (static_cast<std::uint64_t>(idx) * 0xbf58476d1ce4e5b9ULL) ^
                                (static_cast<std::uint64_t>(iter) * 0x94d049bb133111ebULL) ^
                                (static_cast<std::uint64_t>(ref_idx) << 40));
                    if (iter == 0) {
                        const double dr = random_depth(rng, depth_min, depth_max, true);
                        const Vec3 nr = random_front_normal(rng, uray);
                        if (dr >= depth_min && dr <= depth_max && dot(nr, uray) < -0.05) {
                            cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                             dr, nr.x, nr.y, nr.z});
                        }
                    }
                    rngs.push_back(rng);
                    spans[k] = {begin_c, cands.size()};
                }

                std::vector<double> costs;
                bool sweep_ok = gpu_helper.eval_batch(cands, costs);
                if (sweep_ok) {
                    for (std::size_t k = 0; k < n_col; ++k) {
                        const std::size_t idx = pix_list[k];
                        Hypothesis best = state[idx];
                        for (std::size_t ci = spans[k].first; ci < spans[k].second; ++ci) {
                            if (costs[ci] < best.cost) {
                                best.depth = cands[ci].depth;
                                best.normal = {cands[ci].nx, cands[ci].ny, cands[ci].nz};
                                best.cost = costs[ci];
                            }
                        }
                        state[idx] = best;
                    }

                    for (double s : kRefineScales) {
                        cands.clear();
                        for (std::size_t k = 0; k < n_col; ++k) {
                            const std::size_t idx = pix_list[k];
                            const std::size_t v = idx / w;
                            const std::size_t u = idx % w;
                            const Hypothesis& best = state[idx];
                            const Vec3& uray = unit_rays[idx];
                            const std::size_t begin_c = cands.size();

                            const double d_span = std::min(0.5 * (depth_max - depth_min),
                                                           s * best.depth + 0.05 * s * (depth_max - depth_min));
                            const double d_pert = std::clamp(best.depth + rngs[k].uniform(-d_span, d_span),
                                                             depth_min, depth_max);
                            const Vec3 n_pert = normalize_vec({
                                best.normal.x + rngs[k].uniform(-s, s),
                                best.normal.y + rngs[k].uniform(-s, s),
                                best.normal.z + rngs[k].uniform(-s, s),
                            });
                            if (d_pert >= depth_min && d_pert <= depth_max && dot(best.normal, uray) < -0.05) {
                                cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                                 d_pert, best.normal.x, best.normal.y, best.normal.z});
                            }
                            if (best.depth >= depth_min && best.depth <= depth_max && dot(n_pert, uray) < -0.05) {
                                cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                                 best.depth, n_pert.x, n_pert.y, n_pert.z});
                            }
                            if (d_pert >= depth_min && d_pert <= depth_max && dot(n_pert, uray) < -0.05) {
                                cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                                 d_pert, n_pert.x, n_pert.y, n_pert.z});
                            }
                            spans[k] = {begin_c, cands.size()};
                        }
                        if (!gpu_helper.eval_batch(cands, costs)) {
                            sweep_ok = false;
                            break;
                        }
                        for (std::size_t k = 0; k < n_col; ++k) {
                            const std::size_t idx = pix_list[k];
                            Hypothesis best = state[idx];
                            for (std::size_t ci = spans[k].first; ci < spans[k].second; ++ci) {
                                if (costs[ci] < best.cost) {
                                    best.depth = cands[ci].depth;
                                    best.normal = {cands[ci].nx, cands[ci].ny, cands[ci].nz};
                                    best.cost = costs[ci];
                                }
                            }
                            state[idx] = best;
                        }
                    }
                    if (sweep_ok) continue;
                }
            }

            std::vector<Hypothesis> next_state = state;
            detail::partition(h, workers, [&](std::size_t yb, std::size_t ye, std::size_t) {
                PatchWorkspace ws;
                for (std::size_t v = yb; v < ye; ++v) {
                    const std::size_t u_start = (v + color) & 1u;
                    for (std::size_t u = u_start; u < w; u += 2) {
                        const std::size_t idx = v * w + u;
                        const Vec3& ray = rays[idx];
                        const Vec3& uray = unit_rays[idx];
                        Hypothesis best = state[idx];

                        build_bilateral_patch(ref_cam, u, v, window_radius, ws);

                        auto try_hyp = [&](double d_cand, const Vec3& n_cand) {
                            if (d_cand < depth_min || d_cand > depth_max) return;
                            if (dot(n_cand, uray) >= -0.05) return;
                            const double c = eval_photometric_cost(ref_cam, cams, rels, ray, d_cand, n_cand, ws, top_k);
                            if (c < best.cost) {
                                best.depth = d_cand;
                                best.normal = n_cand;
                                best.cost = c;
                            }
                        };

                        // Spatial propagation via 3D plane intersection (reads pre-sweep state, matching GPU)
                        for (const auto& off : kOffsets) {
                            const int nu = static_cast<int>(u) + off.first;
                            const int nv = static_cast<int>(v) + off.second;
                            if (nu < 0 || nu >= static_cast<int>(w) || nv < 0 || nv >= static_cast<int>(h)) continue;
                            const std::size_t nidx = static_cast<std::size_t>(nv) * w + static_cast<std::size_t>(nu);
                            const Hypothesis& nb = state[nidx];
                            const double denom = dot(nb.normal, ray);
                            if (denom >= -1e-6) continue;
                            const double d_prop = (nb.depth * dot(nb.normal, rays[nidx])) / denom;
                            try_hyp(d_prop, nb.normal);
                        }

                        // Multi-scale plane refinement perturbation
                        FastRng rng(0x6c62272e07bb0142ULL ^
                                    (static_cast<std::uint64_t>(idx) * 0xbf58476d1ce4e5b9ULL) ^
                                    (static_cast<std::uint64_t>(iter) * 0x94d049bb133111ebULL) ^
                                    (static_cast<std::uint64_t>(ref_idx) << 40));

                        if (iter == 0) {
                            const double dr = random_depth(rng, depth_min, depth_max, true);
                            const Vec3 nr = random_front_normal(rng, uray);
                            try_hyp(dr, nr);
                        }

                        for (double s : kRefineScales) {
                            const double orig_d = best.depth;
                            const Vec3 orig_n = best.normal;
                            const double d_span = std::min(0.5 * (depth_max - depth_min), s * orig_d + 0.05 * s * (depth_max - depth_min));
                            const double d_pert = std::clamp(orig_d + rng.uniform(-d_span, d_span), depth_min, depth_max);
                            const Vec3 n_pert = normalize_vec({
                                orig_n.x + rng.uniform(-s, s),
                                orig_n.y + rng.uniform(-s, s),
                                orig_n.z + rng.uniform(-s, s),
                            });
                            try_hyp(d_pert, orig_n);
                            try_hyp(orig_d, n_pert);
                            try_hyp(d_pert, n_pert);
                        }

                        next_state[idx] = best;
                    }
                }
            });
            state.swap(next_state);
        }
    }

    return state;
}

}  // namespace

PatchMatchMvsResult patchmatch_mvs(
    const std::vector<MvsImageView>& images,
    const double* intrinsics,
    const double* poses,
    double depth_min,
    double depth_max,
    std::size_t ref_index,
    int window_radius,
    int iterations,
    bool geometric_consistency) {
    const std::size_t m = images.size();
    if (m < 2) {
        throw std::invalid_argument("patchmatch_mvs requires at least 2 views");
    }
    if (!intrinsics || !poses) {
        throw std::invalid_argument("intrinsics and poses must not be null");
    }
    if (!std::isfinite(depth_min) || !std::isfinite(depth_max) || depth_min <= 0.0 || depth_min >= depth_max) {
        throw std::invalid_argument("depth_min and depth_max must be finite with 0 < depth_min < depth_max");
    }
    if (ref_index >= m) {
        throw std::invalid_argument("ref_index out of range");
    }
    if (window_radius < 1) {
        throw std::invalid_argument("window_radius must be >= 1");
    }
    if (iterations < 1) {
        throw std::invalid_argument("iterations must be >= 1");
    }

    std::vector<Camera> cams(m);
    for (std::size_t i = 0; i < m; ++i) {
        const MvsImageView& iv = images[i];
        if (!iv.data || iv.height == 0 || iv.width == 0) {
            throw std::invalid_argument("all images must be non-empty");
        }
        const std::size_t np = iv.height * iv.width;
        for (std::size_t k = 0; k < np; ++k) {
            if (!std::isfinite(iv.data[k])) {
                throw std::invalid_argument("images must contain only finite values");
            }
        }
        cams[i].img = iv.data;
        cams[i].height = iv.height;
        cams[i].width = iv.width;

        const double* kp = intrinsics + i * 9;
        for (int j = 0; j < 9; ++j) {
            if (!std::isfinite(kp[j])) {
                throw std::invalid_argument("intrinsics must contain only finite values");
            }
            cams[i].K[static_cast<std::size_t>(j)] = kp[j];
        }
        if (!invert_mat3(cams[i].K, cams[i].K_inv)) {
            throw std::invalid_argument("intrinsics matrix must be invertible");
        }

        const double* pp = poses + i * 16;
        for (int j = 0; j < 16; ++j) {
            if (!std::isfinite(pp[j])) {
                throw std::invalid_argument("poses must contain only finite values");
            }
        }
        cams[i].R_c2w = {
            pp[0], pp[1], pp[2],
            pp[4], pp[5], pp[6],
            pp[8], pp[9], pp[10]};
        cams[i].t_c2w = {pp[3], pp[7], pp[11]};
        if (!invert_mat3(cams[i].R_c2w, cams[i].R_w2c)) {
            throw std::invalid_argument("pose rotation matrix must be invertible");
        }
        cams[i].t_w2c = -1.0 * mul3(cams[i].R_w2c, cams[i].t_c2w);
    }

    std::vector<Hypothesis> ref_state = run_single_view_patchmatch(
        cams, ref_index, depth_min, depth_max, window_radius, iterations);

    const Camera& ref_cam = cams[ref_index];
    const std::size_t h = ref_cam.height;
    const std::size_t w = ref_cam.width;
    const std::size_t npix = h * w;

    PatchMatchMvsResult out;
    out.height = h;
    out.width = w;
    out.depth.resize(npix);
    out.normals.resize(npix * 3);
    out.confidence.resize(npix);

    if (!geometric_consistency) {
        for (std::size_t i = 0; i < npix; ++i) {
            out.depth[i] = ref_state[i].depth;
            out.normals[i * 3 + 0] = ref_state[i].normal.x;
            out.normals[i * 3 + 1] = ref_state[i].normal.y;
            out.normals[i * 3 + 2] = ref_state[i].normal.z;
            out.confidence[i] = std::clamp(1.0 - ref_state[i].cost, 0.0, 1.0);
        }
        return out;
    }

    // Select up to 4 nearest source views for geometric consistency
    struct SrcBaseline {
        double dist2 = 0.0;
        std::size_t idx = 0;
    };
    std::vector<SrcBaseline> src_list;
    src_list.reserve(m - 1);
    for (std::size_t s = 0; s < m; ++s) {
        if (s == ref_index) continue;
        const Vec3 dt = cams[s].t_c2w - ref_cam.t_c2w;
        src_list.push_back({norm2(dt), s});
    }
    std::sort(src_list.begin(), src_list.end(), [](const SrcBaseline& a, const SrcBaseline& b) {
        if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
        return a.idx < b.idx;
    });
    const std::size_t k_geo = std::min<std::size_t>(src_list.size(), 4);
    std::vector<std::size_t> geo_src_indices(k_geo);
    std::vector<std::vector<double>> src_depths(k_geo);
    for (std::size_t gi = 0; gi < k_geo; ++gi) {
        const std::size_t s_idx = src_list[gi].idx;
        geo_src_indices[gi] = s_idx;
        const auto s_state = run_single_view_patchmatch(
            cams, s_idx, depth_min, depth_max, window_radius, iterations);
        src_depths[gi].resize(s_state.size());
        for (std::size_t p = 0; p < s_state.size(); ++p) {
            src_depths[gi][p] = s_state[p].depth;
        }
    }

    // Build rels for ref_index photometric re-evaluation during geometric refinement
    std::vector<RelPose> rels;
    rels.reserve(m - 1);
    for (std::size_t s = 0; s < m; ++s) {
        if (s == ref_index) continue;
        RelPose rp;
        rp.src_idx = s;
        rp.R_sr = mul3(cams[s].R_w2c, ref_cam.R_c2w);
        rp.t_sr = mul3(cams[s].R_w2c, ref_cam.t_c2w - cams[s].t_c2w);
        rels.push_back(rp);
    }
    const std::size_t top_k = (m - 1 <= 2)
        ? (m - 1)
        : std::min<std::size_t>(m - 1, std::max<std::size_t>(2, (m + 1) / 2));

    std::vector<Vec3> rays(npix);
    std::vector<Vec3> unit_rays(npix);
    for (std::size_t v = 0; v < h; ++v) {
        for (std::size_t u = 0; u < w; ++u) {
            const std::size_t idx = v * w + u;
            rays[idx] = mul3(ref_cam.K_inv, Vec3{static_cast<double>(u), static_cast<double>(v), 1.0});
            unit_rays[idx] = normalize_vec(rays[idx]);
        }
    }

    const std::size_t patch_side = static_cast<std::size_t>(2 * window_radius + 1);
    const std::size_t gpu_work = npix * rels.size() * patch_side * patch_side;
    GpuMvsBatchHelper gpu_helper(ref_cam, cams, rels, window_radius, top_k, gpu_work);

    // One Red-Black geometric consistency refinement sweep
    const int workers = detail::active_workers(npix);
    constexpr std::array<std::pair<int, int>, 4> kNbr4 = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
    for (std::size_t color = 0; color < 2; ++color) {
        if (gpu_helper.active) {
            std::vector<std::size_t> pix_list;
            pix_list.reserve((npix + 1) / 2);
            for (std::size_t v = 0; v < h; ++v) {
                const std::size_t u_start = (v + color) & 1u;
                for (std::size_t u = u_start; u < w; u += 2) {
                    pix_list.push_back(v * w + u);
                }
            }
            const std::size_t n_col = pix_list.size();
            std::vector<gpu_heavy::MvsCandInput> cands;
            cands.reserve(n_col * 5);
            std::vector<std::pair<std::size_t, std::size_t>> spans(n_col);
            for (std::size_t k = 0; k < n_col; ++k) {
                const std::size_t idx = pix_list[k];
                const std::size_t v = idx / w;
                const std::size_t u = idx % w;
                const Vec3& ray = rays[idx];
                const Vec3& uray = unit_rays[idx];
                const std::size_t begin_c = cands.size();
                const Hypothesis& cur = ref_state[idx];
                cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                 cur.depth, cur.normal.x, cur.normal.y, cur.normal.z});
                for (const auto& off : kNbr4) {
                    const int nu = static_cast<int>(u) + off.first;
                    const int nv = static_cast<int>(v) + off.second;
                    if (nu < 0 || nu >= static_cast<int>(w) || nv < 0 || nv >= static_cast<int>(h)) continue;
                    const std::size_t nidx = static_cast<std::size_t>(nv) * w + static_cast<std::size_t>(nu);
                    const Hypothesis& nb = ref_state[nidx];
                    const double denom = dot(nb.normal, ray);
                    if (denom >= -1e-6) continue;
                    const double d_prop = (nb.depth * dot(nb.normal, rays[nidx])) / denom;
                    if (d_prop < depth_min || d_prop > depth_max || dot(nb.normal, uray) >= -0.05) continue;
                    cands.push_back({static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                                     d_prop, nb.normal.x, nb.normal.y, nb.normal.z});
                }
                spans[k] = {begin_c, cands.size()};
            }
            std::vector<double> pcosts;
            if (gpu_helper.eval_batch(cands, pcosts)) {
                detail::partition(n_col, workers, [&](std::size_t k0, std::size_t k1, std::size_t) {
                    PatchWorkspace ws;
                    for (std::size_t k = k0; k < k1; ++k) {
                        const std::size_t idx = pix_list[k];
                        const std::size_t v = idx / w;
                        const std::size_t u = idx % w;
                        const Vec3& ray = rays[idx];
                        Hypothesis best = ref_state[idx];
                        double best_joint = std::numeric_limits<double>::infinity();
                        for (std::size_t ci = spans[k].first; ci < spans[k].second; ++ci) {
                            const GeoCheckResult gc = eval_geometric_consistency(
                                ref_cam, cams, geo_src_indices, src_depths,
                                static_cast<double>(u), static_cast<double>(v), ray, cands[ci].depth, ws);
                            const double jc = 0.7 * pcosts[ci] + 0.3 * gc.geo_cost;
                            if (jc < best_joint) {
                                best_joint = jc;
                                best.depth = cands[ci].depth;
                                best.normal = {cands[ci].nx, cands[ci].ny, cands[ci].nz};
                            }
                        }
                        ref_state[idx] = best;
                    }
                });
                continue;
            }
        }
        detail::partition(h, workers, [&](std::size_t yb, std::size_t ye, std::size_t) {
            PatchWorkspace ws;
            for (std::size_t v = yb; v < ye; ++v) {
                const std::size_t u_start = (v + color) & 1u;
                for (std::size_t u = u_start; u < w; u += 2) {
                    const std::size_t idx = v * w + u;
                    const Vec3& ray = rays[idx];
                    const Vec3& uray = unit_rays[idx];
                    build_bilateral_patch(ref_cam, u, v, window_radius, ws);

                    auto eval_joint = [&](double d_cand, const Vec3& n_cand) -> double {
                        const double pc = eval_photometric_cost(ref_cam, cams, rels, ray, d_cand, n_cand, ws, top_k);
                        const GeoCheckResult gc = eval_geometric_consistency(
                            ref_cam, cams, geo_src_indices, src_depths,
                            static_cast<double>(u), static_cast<double>(v), ray, d_cand, ws);
                        return 0.7 * pc + 0.3 * gc.geo_cost;
                    };

                    Hypothesis best = ref_state[idx];
                    double best_joint = eval_joint(best.depth, best.normal);

                    for (const auto& off : kNbr4) {
                        const int nu = static_cast<int>(u) + off.first;
                        const int nv = static_cast<int>(v) + off.second;
                        if (nu < 0 || nu >= static_cast<int>(w) || nv < 0 || nv >= static_cast<int>(h)) continue;
                        const std::size_t nidx = static_cast<std::size_t>(nv) * w + static_cast<std::size_t>(nu);
                        const Hypothesis& nb = ref_state[nidx];
                        const double denom = dot(nb.normal, ray);
                        if (denom >= -1e-6) continue;
                        const double d_prop = (nb.depth * dot(nb.normal, rays[nidx])) / denom;
                        if (d_prop < depth_min || d_prop > depth_max || dot(nb.normal, uray) >= -0.05) continue;
                        const double jc = eval_joint(d_prop, nb.normal);
                        if (jc < best_joint) {
                            best_joint = jc;
                            best.depth = d_prop;
                            best.normal = nb.normal;
                        }
                    }
                    ref_state[idx] = best;
                }
            }
        });
    }

    // Final photometric + geometric confidence
    std::vector<double> final_pc;
    bool final_gpu = false;
    if (gpu_helper.active) {
        std::vector<gpu_heavy::MvsCandInput> fcands(npix);
        for (std::size_t v = 0; v < h; ++v) {
            for (std::size_t u = 0; u < w; ++u) {
                const std::size_t idx = v * w + u;
                const Hypothesis& hyp = ref_state[idx];
                fcands[idx] = {static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v),
                               hyp.depth, hyp.normal.x, hyp.normal.y, hyp.normal.z};
            }
        }
        final_gpu = gpu_helper.eval_batch(fcands, final_pc);
    }

    detail::partition(h, workers, [&](std::size_t yb, std::size_t ye, std::size_t) {
        PatchWorkspace ws;
        for (std::size_t v = yb; v < ye; ++v) {
            for (std::size_t u = 0; u < w; ++u) {
                const std::size_t idx = v * w + u;
                const Hypothesis& hyp = ref_state[idx];
                double pc = 0.0;
                if (final_gpu) {
                    pc = final_pc[idx];
                } else {
                    build_bilateral_patch(ref_cam, u, v, window_radius, ws);
                    pc = eval_photometric_cost(
                        ref_cam, cams, rels, rays[idx], hyp.depth, hyp.normal, ws, top_k);
                }
                const GeoCheckResult gc = eval_geometric_consistency(
                    ref_cam, cams, geo_src_indices, src_depths,
                    static_cast<double>(u), static_cast<double>(v), rays[idx], hyp.depth, ws);

                const double photo_conf = std::clamp(1.0 - pc, 0.0, 1.0);
                double conf = photo_conf;
                if (gc.n_checked > 0) {
                    const double ratio = static_cast<double>(gc.n_consistent) / static_cast<double>(gc.n_checked);
                    conf = (gc.n_consistent == 0) ? 0.0 : (photo_conf * (0.2 + 0.8 * ratio));
                } else {
                    conf = 0.0;
                }

                out.depth[idx] = hyp.depth;
                out.normals[idx * 3 + 0] = hyp.normal.x;
                out.normals[idx * 3 + 1] = hyp.normal.y;
                out.normals[idx * 3 + 2] = hyp.normal.z;
                out.confidence[idx] = conf;
            }
        }
    });

    return out;
}

}  // namespace slimcv::vision3d
