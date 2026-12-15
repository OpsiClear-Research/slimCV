#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {

namespace {

float lk_patch_grad_dot_scalar(
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    const float* warped,
    std::size_t count,
    float& out_bx,
    float& out_by) {
    float bx = 0.0f;
    float by = 0.0f;
    float l1 = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float diff = tpl[i] - warped[i];
        bx += tpl_dx[i] * diff;
        by += tpl_dy[i] * diff;
        l1 += std::abs(diff);
    }
    out_bx = bx;
    out_by = by;
    return l1;
}

template<class T>
void run_pyrlk_pass(
    const std::vector<detail::PyramidLevelF32>& pyr_prev,
    const std::vector<detail::PyramidLevelF32>& pyr_next,
    const std::vector<std::vector<float>>& prev_dx,
    const std::vector<std::vector<float>>& prev_dy,
    const T* prev_pts,
    const T* init_pts,
    T* out_pts,
    std::uint8_t* status,
    T* err,
    std::size_t num_pts,
    const PyrLkOptions& options,
    bool skip_inactive) {
    const int levels = static_cast<int>(pyr_prev.size());
    const int coarsest = levels - 1;
    const int win_w = options.win_w;
    const int win_h = options.win_h;
    const std::size_t win_area = static_cast<std::size_t>(win_w) * static_cast<std::size_t>(win_h);
    const double half_w = 0.5 * static_cast<double>(win_w - 1);
    const double half_h = 0.5 * static_cast<double>(win_h - 1);
    const double eps_sq = options.eps * options.eps;
    const std::size_t h0 = pyr_prev[0].height;
    const std::size_t w0 = pyr_prev[0].width;

    std::vector<float> dx_off(static_cast<std::size_t>(win_w));
    std::vector<float> dy_off(static_cast<std::size_t>(win_h));
    for (int c = 0; c < win_w; ++c) {
        dx_off[static_cast<std::size_t>(c)] = static_cast<float>(c) - static_cast<float>(half_w);
    }
    for (int r = 0; r < win_h; ++r) {
        dy_off[static_cast<std::size_t>(r)] = static_cast<float>(r) - static_cast<float>(half_h);
    }

#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
    const bool use_avx2 = slimcv::has_avx2() && win_area >= 16;
#endif

    const std::size_t work_units = num_pts * static_cast<std::size_t>(levels) * win_area *
        static_cast<std::size_t>(std::max(1, options.max_iters));
    const auto gpu_backend = slimcv::gpu::select_gpu_backend(work_units, 262144);
    if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
        std::vector<gpu_heavy::PyrLkLevelDesc> descs(static_cast<std::size_t>(levels));
        std::size_t total_pyr = 0;
        for (int l = 0; l < levels; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            descs[lu] = {total_pyr, pyr_prev[lu].height, pyr_prev[lu].width};
            total_pyr += pyr_prev[lu].height * pyr_prev[lu].width;
        }
        std::vector<float> flat_prev(total_pyr);
        std::vector<float> flat_next(total_pyr);
        std::vector<float> flat_dx(total_pyr);
        std::vector<float> flat_dy(total_pyr);
        for (int l = 0; l < levels; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const std::size_t cnt = pyr_prev[lu].height * pyr_prev[lu].width;
            std::memcpy(flat_prev.data() + descs[lu].offset, pyr_prev[lu].img.data(), cnt * sizeof(float));
            std::memcpy(flat_next.data() + descs[lu].offset, pyr_next[lu].img.data(), cnt * sizeof(float));
            std::memcpy(flat_dx.data() + descs[lu].offset, prev_dx[lu].data(), cnt * sizeof(float));
            std::memcpy(flat_dy.data() + descs[lu].offset, prev_dy[lu].data(), cnt * sizeof(float));
        }
        if (gpu_heavy::gpu_pyrlk_patch_refine(
                flat_prev.data(), flat_next.data(), flat_dx.data(), flat_dy.data(),
                descs.data(), descs.size(),
                prev_pts, init_pts, out_pts, status, err, num_pts,
                win_w, win_h, options.max_iters, options.eps, options.min_eig_threshold,
                skip_inactive, std::is_same_v<T, double>, gpu_backend)) {
            return;
        }
    }

    const int threads = (num_pts >= 32) ? std::max(1, slimcv::get_num_threads()) : 1;
    detail::partition(num_pts, threads, [&](std::size_t begin, std::size_t end, std::size_t) {
        std::vector<float> tpl(win_area);
        std::vector<float> tpl_dx(win_area);
        std::vector<float> tpl_dy(win_area);
        std::vector<float> warped(win_area);

        for (std::size_t i = begin; i < end; ++i) {
            if (skip_inactive && !status[i]) {
                continue;
            }
            const double px0 = static_cast<double>(prev_pts[2 * i]);
            const double py0 = static_cast<double>(prev_pts[2 * i + 1]);
            const double ix0 = static_cast<double>(init_pts[2 * i]);
            const double iy0 = static_cast<double>(init_pts[2 * i + 1]);

            if (!std::isfinite(px0) || !std::isfinite(py0) ||
                !std::isfinite(ix0) || !std::isfinite(iy0) ||
                px0 < -half_w || px0 > static_cast<double>(w0 - 1) + half_w ||
                py0 < -half_h || py0 > static_cast<double>(h0 - 1) + half_h) {
                status[i] = 0;
                out_pts[2 * i] = prev_pts[2 * i];
                out_pts[2 * i + 1] = prev_pts[2 * i + 1];
                if (err) err[i] = static_cast<T>(0);
                continue;
            }

            const double coarse_scale = std::ldexp(1.0, -coarsest);
            double u = ix0 * coarse_scale;
            double v = iy0 * coarse_scale;
            bool ok = true;
            double final_l1 = 0.0;

            for (int l = coarsest; l >= 0; --l) {
                if (l < coarsest) {
                    u *= 2.0;
                    v *= 2.0;
                }
                const auto& p_lvl = pyr_prev[static_cast<std::size_t>(l)];
                const auto& n_lvl = pyr_next[static_cast<std::size_t>(l)];
                const auto& dx_lvl = prev_dx[static_cast<std::size_t>(l)];
                const auto& dy_lvl = prev_dy[static_cast<std::size_t>(l)];
                const std::size_t hl = p_lvl.height;
                const std::size_t wl = p_lvl.width;

                const double scale_l = std::ldexp(1.0, -l);
                const float u0_f = static_cast<float>(px0 * scale_l);
                const float v0_f = static_cast<float>(py0 * scale_l);

                double gxx = 0.0;
                double gxy = 0.0;
                double gyy = 0.0;

                for (int r = 0; r < win_h; ++r) {
                    const float sy = v0_f + dy_off[static_cast<std::size_t>(r)];
                    const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(win_w);
                    for (int c = 0; c < win_w; ++c) {
                        const float sx = u0_f + dx_off[static_cast<std::size_t>(c)];
                        const std::size_t k = row_off + static_cast<std::size_t>(c);
                        const float tv = detail::sample_bilinear_f32(p_lvl.img.data(), hl, wl, sx, sy);
                        const float tx = detail::sample_bilinear_f32(dx_lvl.data(), hl, wl, sx, sy);
                        const float ty = detail::sample_bilinear_f32(dy_lvl.data(), hl, wl, sx, sy);
                        tpl[k] = tv;
                        tpl_dx[k] = tx;
                        tpl_dy[k] = ty;
                        gxx += static_cast<double>(tx) * static_cast<double>(tx);
                        gxy += static_cast<double>(tx) * static_cast<double>(ty);
                        gyy += static_cast<double>(ty) * static_cast<double>(ty);
                    }
                }

                const double tr = gxx + gyy;
                const double diff = gxx - gyy;
                const double disc = std::sqrt(diff * diff + 4.0 * gxy * gxy);
                const double lambda_min = 0.5 * (tr - disc) / static_cast<double>(win_area);
                const double det = gxx * gyy - gxy * gxy;

                if (l == 0) {
                    if (!std::isfinite(lambda_min) || lambda_min < options.min_eig_threshold || det <= 1e-20) {
                        ok = false;
                        break;
                    }
                } else {
                    if (!std::isfinite(lambda_min) || lambda_min < 1e-10 || det <= 1e-20) {
                        continue;
                    }
                }

                const double inv_det = 1.0 / det;
                const double min_x_lim = -static_cast<double>(win_w);
                const double max_x_lim = static_cast<double>(wl - 1) + static_cast<double>(win_w);
                const double min_y_lim = -static_cast<double>(win_h);
                const double max_y_lim = static_cast<double>(hl - 1) + static_cast<double>(win_h);

                for (int it = 0; it < options.max_iters; ++it) {
                    const float uf = static_cast<float>(u);
                    const float vf = static_cast<float>(v);
                    for (int r = 0; r < win_h; ++r) {
                        const float sy = vf + dy_off[static_cast<std::size_t>(r)];
                        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(win_w);
                        for (int c = 0; c < win_w; ++c) {
                            const float sx = uf + dx_off[static_cast<std::size_t>(c)];
                            warped[row_off + static_cast<std::size_t>(c)] =
                                detail::sample_bilinear_f32(n_lvl.img.data(), hl, wl, sx, sy);
                        }
                    }

                    float bx_f = 0.0f;
                    float by_f = 0.0f;
#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
                    if (use_avx2) {
                        (void)simd::lk_patch_grad_dot_avx2(
                            tpl.data(), tpl_dx.data(), tpl_dy.data(), warped.data(),
                            win_area, bx_f, by_f);
                    } else
#endif
                    {
                        (void)lk_patch_grad_dot_scalar(
                            tpl.data(), tpl_dx.data(), tpl_dy.data(), warped.data(),
                            win_area, bx_f, by_f);
                    }

                    const double bx = static_cast<double>(bx_f);
                    const double by = static_cast<double>(by_f);
                    const double du = (gyy * bx - gxy * by) * inv_det;
                    const double dv = (gxx * by - gxy * bx) * inv_det;
                    if (!std::isfinite(du) || !std::isfinite(dv)) {
                        ok = false;
                        break;
                    }
                    u += du;
                    v += dv;

                    if (u < min_x_lim || u > max_x_lim || v < min_y_lim || v > max_y_lim) {
                        ok = false;
                        break;
                    }
                    if (du * du + dv * dv < eps_sq) {
                        break;
                    }
                }

                if (!ok) {
                    break;
                }

                if (l == 0) {
                    if (u < -half_w || u > static_cast<double>(w0 - 1) + half_w ||
                        v < -half_h || v > static_cast<double>(h0 - 1) + half_h) {
                        ok = false;
                        break;
                    }
                    if (err) {
                        const float uf = static_cast<float>(u);
                        const float vf = static_cast<float>(v);
                        double l1 = 0.0;
                        for (int r = 0; r < win_h; ++r) {
                            const float sy = vf + dy_off[static_cast<std::size_t>(r)];
                            const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(win_w);
                            for (int c = 0; c < win_w; ++c) {
                                const float sx = uf + dx_off[static_cast<std::size_t>(c)];
                                const float wv = detail::sample_bilinear_f32(n_lvl.img.data(), hl, wl, sx, sy);
                                l1 += std::abs(static_cast<double>(tpl[row_off + static_cast<std::size_t>(c)] - wv));
                            }
                        }
                        final_l1 = l1 / static_cast<double>(win_area);
                    }
                }
            }

            if (ok) {
                status[i] = 1;
                out_pts[2 * i] = static_cast<T>(u);
                out_pts[2 * i + 1] = static_cast<T>(v);
                if (err) err[i] = static_cast<T>(final_l1);
            } else {
                status[i] = 0;
                out_pts[2 * i] = static_cast<T>(u);
                out_pts[2 * i + 1] = static_cast<T>(v);
                if (err) err[i] = static_cast<T>(0);
            }
        }
    });
}

void compute_pyramid_scharr(
    const std::vector<detail::PyramidLevelF32>& pyr,
    std::vector<std::vector<float>>& out_dx,
    std::vector<std::vector<float>>& out_dy) {
    const std::size_t levels = pyr.size();
    out_dx.resize(levels);
    out_dy.resize(levels);
    for (std::size_t l = 0; l < levels; ++l) {
        const std::size_t n = pyr[l].height * pyr[l].width;
        out_dx[l].resize(n);
        out_dy[l].resize(n);
        detail::compute_scharr_f32(
            pyr[l].img.data(), pyr[l].height, pyr[l].width,
            out_dx[l].data(), out_dy[l].data());
    }
}

} // namespace

template<class T>
bool optical_flow_pyrlk_into(
    const float* prev_img,
    const float* next_img,
    std::size_t height,
    std::size_t width,
    const T* prev_pts,
    T* next_pts,
    std::uint8_t* status,
    T* err,
    std::size_t num_pts,
    bool has_initial_guess,
    const PyrLkOptions& options) {
    if (!prev_img || !next_img || height < 2 || width < 2) {
        throw std::invalid_argument("optical_flow_pyrlk requires nonnull images with height >= 2 and width >= 2");
    }
    if (options.win_w < 1 || options.win_h < 1) {
        throw std::invalid_argument("optical_flow_pyrlk requires positive win_size");
    }
    if (options.max_level < 0 || options.max_iters < 1) {
        throw std::invalid_argument("optical_flow_pyrlk requires max_level >= 0 and max_iters >= 1");
    }
    if (!std::isfinite(options.eps) || options.eps < 0.0 ||
        !std::isfinite(options.min_eig_threshold) || options.min_eig_threshold < 0.0) {
        throw std::invalid_argument("optical_flow_pyrlk requires finite non-negative eps and min_eig_threshold");
    }
    if (options.fb_threshold >= 0.0 && !std::isfinite(options.fb_threshold)) {
        throw std::invalid_argument("optical_flow_pyrlk fb_threshold must be finite");
    }
    if (num_pts == 0) {
        return true;
    }
    if (!prev_pts || !next_pts || !status) {
        throw std::invalid_argument("optical_flow_pyrlk requires nonnull point and status buffers");
    }

    const std::size_t total_px = height * width;
    for (std::size_t i = 0; i < total_px; ++i) {
        if (!std::isfinite(prev_img[i]) || !std::isfinite(next_img[i])) {
            throw std::invalid_argument("optical_flow_pyrlk requires finite input images");
        }
    }

    auto pyr_prev = detail::build_gaussian_pyramid_f32(prev_img, height, width, options.max_level, 2);
    auto pyr_next = detail::build_gaussian_pyramid_f32(next_img, height, width, options.max_level, 2);

    std::vector<std::vector<float>> prev_dx, prev_dy;
    compute_pyramid_scharr(pyr_prev, prev_dx, prev_dy);

    const T* init_ptr = has_initial_guess ? next_pts : prev_pts;
    std::vector<T> init_copy;
    if (has_initial_guess) {
        init_copy.assign(next_pts, next_pts + 2 * num_pts);
        init_ptr = init_copy.data();
    }

    run_pyrlk_pass(
        pyr_prev, pyr_next, prev_dx, prev_dy,
        prev_pts, init_ptr, next_pts, status, err,
        num_pts, options, false);

    if (options.fb_threshold >= 0.0) {
        std::vector<std::vector<float>> next_dx, next_dy;
        compute_pyramid_scharr(pyr_next, next_dx, next_dy);

        std::vector<T> back_pts(2 * num_pts);
        std::vector<std::uint8_t> back_status(status, status + num_pts);
        // Initialize backward tracking at prev_pts? Actually standard FB check initializes
        // backward tracking at next_pts -> prev_pts (with prev_pts as guess or next_pts as guess).
        // Initializing at next_pts tests true bidirectional convergence without biasing toward prev_pts.
        run_pyrlk_pass<T>(
            pyr_next, pyr_prev, next_dx, next_dy,
            next_pts, next_pts, back_pts.data(), back_status.data(), nullptr,
            num_pts, options, true);

        const double fb_sq = options.fb_threshold * options.fb_threshold;
        for (std::size_t i = 0; i < num_pts; ++i) {
            if (!status[i]) continue;
            if (!back_status[i]) {
                status[i] = 0;
                continue;
            }
            const double dx = static_cast<double>(back_pts[2 * i]) - static_cast<double>(prev_pts[2 * i]);
            const double dy = static_cast<double>(back_pts[2 * i + 1]) - static_cast<double>(prev_pts[2 * i + 1]);
            if (!std::isfinite(dx) || !std::isfinite(dy) || (dx * dx + dy * dy) > fb_sq) {
                status[i] = 0;
            }
        }
    }

    return true;
}

template bool optical_flow_pyrlk_into<float>(
    const float*, const float*, std::size_t, std::size_t,
    const float*, float*, std::uint8_t*, float*, std::size_t, bool, const PyrLkOptions&);

template bool optical_flow_pyrlk_into<double>(
    const float*, const float*, std::size_t, std::size_t,
    const double*, double*, std::uint8_t*, double*, std::size_t, bool, const PyrLkOptions&);

} // namespace slimcv
