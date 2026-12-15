#include "slimcv/tracking_corr.hpp"
#include "slimcv/fft.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace slimcv::tracking {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

template <class T>
inline double sample_norm(T v) {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<double>(v) * (1.0 / 255.0);
    } else {
        return static_cast<double>(v);
    }
}

template <class T>
inline double sample_gray_bilinear(
    const T* img,
    std::size_t h,
    std::size_t w,
    std::size_t c,
    double y,
    double x) {
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const double wy = yc - static_cast<double>(y0);
    const double wx = xc - static_cast<double>(x0);

    auto read_px = [&](std::size_t py, std::size_t px) -> double {
        const T* p = img + (py * w + px) * c;
        if (c == 1) return sample_norm(p[0]);
        if (c >= 3) {
            return 0.299 * sample_norm(p[0]) +
                   0.587 * sample_norm(p[1]) +
                   0.114 * sample_norm(p[2]);
        }
        double acc = 0.0;
        for (std::size_t ch = 0; ch < c; ++ch) acc += sample_norm(p[ch]);
        return acc / static_cast<double>(c);
    };

    const double v00 = read_px(y0, x0);
    const double v01 = read_px(y0, x1);
    const double v10 = read_px(y1, x0);
    const double v11 = read_px(y1, x1);
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
           wy * ((1.0 - wx) * v10 + wx * v11);
}

template <class T>
std::vector<double> extract_color_patch(
    const T* img,
    std::size_t img_h,
    std::size_t img_w,
    std::size_t img_c,
    double cx,
    double cy,
    std::size_t patch_h,
    std::size_t patch_w,
    double scale,
    std::size_t out_c) {
    // Returns planar [out_c][patch_h * patch_w]
    const std::size_t n = patch_h * patch_w;
    std::vector<double> patch(out_c * n, 0.0);
    const double half_h = 0.5 * static_cast<double>(patch_h - 1);
    const double half_w = 0.5 * static_cast<double>(patch_w - 1);

    for (std::size_t py = 0; py < patch_h; ++py) {
        const double sy = cy + (static_cast<double>(py) - half_h) * scale;
        const double yc = std::clamp(sy, 0.0, static_cast<double>(img_h - 1));
        const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
        const std::size_t y1 = std::min(y0 + 1, img_h - 1);
        const double wy = yc - static_cast<double>(y0);

        for (std::size_t px = 0; px < patch_w; ++px) {
            const double sx = cx + (static_cast<double>(px) - half_w) * scale;
            const double xc = std::clamp(sx, 0.0, static_cast<double>(img_w - 1));
            const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
            const std::size_t x1 = std::min(x0 + 1, img_w - 1);
            const double wx = xc - static_cast<double>(x0);

            const std::size_t idx = py * patch_w + px;
            const T* p00 = img + (y0 * img_w + x0) * img_c;
            const T* p01 = img + (y0 * img_w + x1) * img_c;
            const T* p10 = img + (y1 * img_w + x0) * img_c;
            const T* p11 = img + (y1 * img_w + x1) * img_c;

            for (std::size_t ch = 0; ch < out_c; ++ch) {
                const std::size_t sch = (img_c == 1) ? 0 : std::min(ch, img_c - 1);
                const double v00 = sample_norm(p00[sch]);
                const double v01 = sample_norm(p01[sch]);
                const double v10 = sample_norm(p10[sch]);
                const double v11 = sample_norm(p11[sch]);
                patch[ch * n + idx] =
                    (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
                    wy * ((1.0 - wx) * v10 + wx * v11);
            }
        }
    }
    return patch;
}

std::vector<double> make_hann_2d(std::size_t h, std::size_t w) {
    std::vector<double> win(h * w, 1.0);
    std::vector<double> hy(h, 1.0);
    std::vector<double> hx(w, 1.0);
    if (h > 1) {
        for (std::size_t y = 0; y < h; ++y) {
            hy[y] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(y) / static_cast<double>(h - 1)));
        }
    }
    if (w > 1) {
        for (std::size_t x = 0; x < w; ++x) {
            hx[x] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(x) / static_cast<double>(w - 1)));
        }
    }
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            win[y * w + x] = hy[y] * hx[x];
        }
    }
    return win;
}

std::vector<std::complex<double>> make_gaussian_target_spec(
    std::size_t h,
    std::size_t w,
    double sigma) {
    const std::size_t n = h * w;
    std::vector<std::complex<double>> spatial(n);
    const double inv_2s2 = 0.5 / (sigma * sigma);
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t dy_u = std::min(y, h - y);
        const double dy = static_cast<double>(dy_u);
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t dx_u = std::min(x, w - x);
            const double dx = static_cast<double>(dx_u);
            spatial[y * w + x] = {std::exp(-(dy * dy + dx * dx) * inv_2s2), 0.0};
        }
    }
    std::vector<std::complex<double>> spec(n);
    const std::array<std::size_t, 2> shape = {h, w};
    fftn_into(spatial.data(), spec.data(), shape);
    return spec;
}

bool valid_bbox_for_image(BBox bbox, std::size_t h, std::size_t w) {
    if (h == 0 || w == 0) return false;
    if (!std::isfinite(bbox.x) || !std::isfinite(bbox.y) ||
        !std::isfinite(bbox.w) || !std::isfinite(bbox.h)) {
        return false;
    }
    if (bbox.w <= 0.0 || bbox.h <= 0.0) return false;
    if (bbox.x + bbox.w <= 0.0 || bbox.y + bbox.h <= 0.0) return false;
    if (bbox.x >= static_cast<double>(w) || bbox.y >= static_cast<double>(h)) return false;
    return true;
}

inline double parabolic_subpixel(double vm, double v0, double vp) {
    const double denom = 2.0 * v0 - vm - vp;
    if (denom <= 1e-12) return 0.0;
    const double delta = 0.5 * (vp - vm) / denom;
    return std::clamp(delta, -0.5, 0.5);
}

void find_response_shift(
    const std::vector<std::complex<double>>& resp_spatial,
    std::size_t h,
    std::size_t w,
    double& out_dy,
    double& out_dx,
    double& out_peak) {
    std::size_t best_y = 0;
    std::size_t best_x = 0;
    double best_val = resp_spatial[0].real();
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double val = resp_spatial[y * w + x].real();
            if (val > best_val) {
                best_val = val;
                best_y = y;
                best_x = x;
            }
        }
    }
    out_peak = best_val;
    if (!std::isfinite(best_val)) {
        out_dy = 0.0;
        out_dx = 0.0;
        return;
    }

    const std::size_t ym = (best_y == 0) ? (h - 1) : (best_y - 1);
    const std::size_t yp = (best_y + 1 == h) ? 0 : (best_y + 1);
    const std::size_t xm = (best_x == 0) ? (w - 1) : (best_x - 1);
    const std::size_t xp = (best_x + 1 == w) ? 0 : (best_x + 1);

    const double sub_y = parabolic_subpixel(
        resp_spatial[ym * w + best_x].real(), best_val, resp_spatial[yp * w + best_x].real());
    const double sub_x = parabolic_subpixel(
        resp_spatial[best_y * w + xm].real(), best_val, resp_spatial[best_y * w + xp].real());

    const double signed_y = (best_y <= h / 2)
        ? static_cast<double>(best_y)
        : static_cast<double>(best_y) - static_cast<double>(h);
    const double signed_x = (best_x <= w / 2)
        ? static_cast<double>(best_x)
        : static_cast<double>(best_x) - static_cast<double>(w);

    out_dy = signed_y + sub_y;
    out_dx = signed_x + sub_x;
}

// Compute 31-channel Felzenszwalb FHOG (for KCF) or unsigned N-bin HOG (for CSRT)
// patch is planar [patch_c][patch_h * patch_w] where patch_h = grid_h * cell_size, patch_w = grid_w * cell_size.
void extract_hog_cells(
    const double* patch,
    std::size_t patch_h,
    std::size_t patch_w,
    std::size_t patch_c,
    std::size_t cell_size,
    std::size_t grid_h,
    std::size_t grid_w,
    std::size_t num_bins,
    bool fhog_31,
    double* out_feats) {
    const std::size_t p_n = patch_h * patch_w;
    const std::size_t g_n = grid_h * grid_w;
    const std::size_t n_dir = fhog_31 ? (2 * num_bins) : num_bins;

    std::vector<double> hist(g_n * n_dir, 0.0);
    const double period = fhog_31 ? (2.0 * kPi) : kPi;
    const double bin_scale = static_cast<double>(n_dir) / period;

    for (std::size_t y = 0; y < patch_h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < patch_h) ? (y + 1) : (patch_h - 1);
        const std::size_t cy = std::min(y / cell_size, grid_h - 1);
        for (std::size_t x = 0; x < patch_w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < patch_w) ? (x + 1) : (patch_w - 1);
            const std::size_t cx = std::min(x / cell_size, grid_w - 1);

            double best_mag2 = -1.0;
            double best_gx = 0.0;
            double best_gy = 0.0;
            for (std::size_t ch = 0; ch < patch_c; ++ch) {
                const double* pl = patch + ch * p_n;
                const double gx = pl[y * patch_w + xp] - pl[y * patch_w + xm];
                const double gy = pl[yp * patch_w + x] - pl[ym * patch_w + x];
                const double m2 = gx * gx + gy * gy;
                if (m2 > best_mag2) {
                    best_mag2 = m2;
                    best_gx = gx;
                    best_gy = gy;
                }
            }

            const double mag = std::sqrt(std::max(0.0, best_mag2));
            if (mag <= 1e-12) continue;

            double ang = std::atan2(best_gy, best_gx);
            if (fhog_31) {
                if (ang < 0.0) ang += 2.0 * kPi;
            } else {
                if (ang < 0.0) ang += kPi;
                if (ang >= kPi) ang -= kPi;
            }
            const double fbin = ang * bin_scale;
            const std::size_t b0 = static_cast<std::size_t>(std::floor(fbin)) % n_dir;
            const std::size_t b1 = (b0 + 1) % n_dir;
            const double alpha = fbin - std::floor(fbin);

            const std::size_t cell_idx = cy * grid_w + cx;
            hist[cell_idx * n_dir + b0] += mag * (1.0 - alpha);
            hist[cell_idx * n_dir + b1] += mag * alpha;
        }
    }

    // Undirected L2 cell energy for 2x2 block normalization
    std::vector<double> cell_norm2(g_n, 0.0);
    for (std::size_t idx = 0; idx < g_n; ++idx) {
        double s = 0.0;
        if (fhog_31) {
            for (std::size_t b = 0; b < num_bins; ++b) {
                const double u = hist[idx * n_dir + b] + hist[idx * n_dir + b + num_bins];
                s += u * u;
            }
        } else {
            for (std::size_t b = 0; b < num_bins; ++b) {
                const double u = hist[idx * n_dir + b];
                s += u * u;
            }
        }
        cell_norm2[idx] = s;
    }

    const std::size_t out_ch = fhog_31 ? (3 * num_bins + 4) : num_bins;
    std::fill(out_feats, out_feats + out_ch * g_n, 0.0);

    for (std::size_t cy = 0; cy < grid_h; ++cy) {
        const std::size_t cy_m = (cy > 0) ? (cy - 1) : 0;
        const std::size_t cy_p = (cy + 1 < grid_h) ? (cy + 1) : (grid_h - 1);
        for (std::size_t cx = 0; cx < grid_w; ++cx) {
            const std::size_t cx_m = (cx > 0) ? (cx - 1) : 0;
            const std::size_t cx_p = (cx + 1 < grid_w) ? (cx + 1) : (grid_w - 1);
            const std::size_t cell_idx = cy * grid_w + cx;

            const double n_tl = cell_norm2[cy_m * grid_w + cx_m] + cell_norm2[cy_m * grid_w + cx] +
                                cell_norm2[cy * grid_w + cx_m] + cell_norm2[cell_idx];
            const double n_tr = cell_norm2[cy_m * grid_w + cx] + cell_norm2[cy_m * grid_w + cx_p] +
                                cell_norm2[cell_idx] + cell_norm2[cy * grid_w + cx_p];
            const double n_bl = cell_norm2[cy * grid_w + cx_m] + cell_norm2[cell_idx] +
                                cell_norm2[cy_p * grid_w + cx_m] + cell_norm2[cy_p * grid_w + cx];
            const double n_br = cell_norm2[cell_idx] + cell_norm2[cy * grid_w + cx_p] +
                                cell_norm2[cy_p * grid_w + cx] + cell_norm2[cy_p * grid_w + cx_p];

            const double inv_n[4] = {
                1.0 / std::sqrt(n_tl + 1e-8),
                1.0 / std::sqrt(n_tr + 1e-8),
                1.0 / std::sqrt(n_bl + 1e-8),
                1.0 / std::sqrt(n_br + 1e-8),
            };

            if (fhog_31) {
                double tex[4] = {0.0, 0.0, 0.0, 0.0};
                for (std::size_t b = 0; b < n_dir; ++b) {
                    const double val = hist[cell_idx * n_dir + b];
                    double acc = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const double h_norm = std::min(val * inv_n[k], 0.2);
                        acc += h_norm;
                        tex[k] += h_norm;
                    }
                    out_feats[b * g_n + cell_idx] = 0.5 * acc;
                }
                for (std::size_t b = 0; b < num_bins; ++b) {
                    const double u = hist[cell_idx * n_dir + b] + hist[cell_idx * n_dir + b + num_bins];
                    double acc = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        acc += std::min(u * inv_n[k], 0.2);
                    }
                    out_feats[(n_dir + b) * g_n + cell_idx] = 0.5 * acc;
                }
                for (int k = 0; k < 4; ++k) {
                    out_feats[(n_dir + num_bins + static_cast<std::size_t>(k)) * g_n + cell_idx] = 0.2357 * tex[k];
                }
            } else {
                for (std::size_t b = 0; b < num_bins; ++b) {
                    const double val = hist[cell_idx * n_dir + b];
                    double acc = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        acc += std::min(val * inv_n[k], 0.2);
                    }
                    out_feats[b * g_n + cell_idx] = 0.25 * acc;
                }
            }
        }
    }
}

void compute_features_fft(
    const double* feats_spatial,
    std::size_t grid_h,
    std::size_t grid_w,
    std::size_t feat_ch,
    std::vector<std::complex<double>>& out_spec) {
    const std::size_t g_n = grid_h * grid_w;
    out_spec.resize(feat_ch * g_n);
    std::vector<std::complex<double>> buf_in(g_n);
    const std::array<std::size_t, 2> shape = {grid_h, grid_w};
    for (std::size_t c = 0; c < feat_ch; ++c) {
        const double* src = feats_spatial + c * g_n;
        for (std::size_t i = 0; i < g_n; ++i) {
            buf_in[i] = {src[i], 0.0};
        }
        fftn_into(buf_in.data(), out_spec.data() + c * g_n, shape);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// TrackerMOSSE
// ---------------------------------------------------------------------------

template <class T>
bool TrackerMOSSE::init_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox bbox) {
    if (!image || channels == 0 || !valid_bbox_for_image(bbox, height, width)) {
        initialized_ = false;
        return false;
    }

    bbox_ = bbox;
    cx_ = std::clamp(bbox.x + 0.5 * bbox.w, 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(bbox.y + 0.5 * bbox.h, 0.0, static_cast<double>(height - 1));

    const std::size_t target_h = std::max<std::size_t>(
        16, static_cast<std::size_t>(std::llround(std::max(bbox.h * 2.0, bbox.h + 16.0))));
    const std::size_t target_w = std::max<std::size_t>(
        16, static_cast<std::size_t>(std::llround(std::max(bbox.w * 2.0, bbox.w + 16.0))));
    win_h_ = next_fast_len(target_h);
    win_w_ = next_fast_len(target_w);

    const std::size_t n = win_h_ * win_w_;
    hann_ = make_hann_2d(win_h_, win_w_);
    const double sigma_g = std::max(1.5, 0.1 * std::sqrt(bbox.w * bbox.h));
    g_spec_ = make_gaussian_target_spec(win_h_, win_w_, sigma_g);

    std::vector<double> patch(n);
    const double half_h = 0.5 * static_cast<double>(win_h_ - 1);
    const double half_w = 0.5 * static_cast<double>(win_w_ - 1);
    double sum = 0.0;
    for (std::size_t y = 0; y < win_h_; ++y) {
        const double sy = cy_ + (static_cast<double>(y) - half_h);
        for (std::size_t x = 0; x < win_w_; ++x) {
            const double sx = cx_ + (static_cast<double>(x) - half_w);
            const double v = std::log1p(std::max(0.0, sample_gray_bilinear(image, height, width, channels, sy, sx)));
            patch[y * win_w_ + x] = v;
            sum += v;
        }
    }
    const double mean = sum / static_cast<double>(n);
    double norm2 = 0.0;
    for (double& v : patch) {
        v -= mean;
        norm2 += v * v;
    }
    const double inv_norm = 1.0 / (std::sqrt(norm2) + 1e-5);
    std::vector<std::complex<double>> spatial(n);
    for (std::size_t i = 0; i < n; ++i) {
        spatial[i] = {patch[i] * inv_norm * hann_[i], 0.0};
    }

    std::vector<std::complex<double>> f_spec(n);
    const std::array<std::size_t, 2> shape = {win_h_, win_w_};
    fftn_into(spatial.data(), f_spec.data(), shape);

    double mean_pow = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mean_pow += std::norm(f_spec[i]);
    }
    mean_pow /= static_cast<double>(n);
    const double reg = std::max(1e-6, 1e-4 * mean_pow);

    num_a_.resize(n);
    den_b_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        num_a_[i] = g_spec_[i] * std::conj(f_spec[i]);
        den_b_[i] = std::norm(f_spec[i]) + reg;
    }

    initialized_ = true;
    return true;
}

template <class T>
bool TrackerMOSSE::update_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox& out_bbox) {
    if (!initialized_ || !image || height == 0 || width == 0 || channels == 0) {
        out_bbox = BBox{};
        return false;
    }

    const std::size_t n = win_h_ * win_w_;
    const double half_h = 0.5 * static_cast<double>(win_h_ - 1);
    const double half_w = 0.5 * static_cast<double>(win_w_ - 1);

    auto extract_prep_fft = [&](double center_x, double center_y, std::vector<std::complex<double>>& out_spec) {
        std::vector<double> patch(n);
        double sum = 0.0;
        for (std::size_t y = 0; y < win_h_; ++y) {
            const double sy = center_y + (static_cast<double>(y) - half_h);
            for (std::size_t x = 0; x < win_w_; ++x) {
                const double sx = center_x + (static_cast<double>(x) - half_w);
                const double v = std::log1p(std::max(0.0, sample_gray_bilinear(image, height, width, channels, sy, sx)));
                patch[y * win_w_ + x] = v;
                sum += v;
            }
        }
        const double mean = sum / static_cast<double>(n);
        double norm2 = 0.0;
        for (double& v : patch) {
            v -= mean;
            norm2 += v * v;
        }
        const double inv_norm = 1.0 / (std::sqrt(norm2) + 1e-5);
        std::vector<std::complex<double>> spatial(n);
        for (std::size_t i = 0; i < n; ++i) {
            spatial[i] = {patch[i] * inv_norm * hann_[i], 0.0};
        }
        out_spec.resize(n);
        const std::array<std::size_t, 2> shape = {win_h_, win_w_};
        fftn_into(spatial.data(), out_spec.data(), shape);
    };

    std::vector<std::complex<double>> f_spec;
    extract_prep_fft(cx_, cy_, f_spec);

    std::vector<std::complex<double>> resp_spec(n);
    std::vector<std::complex<double>> resp_spatial(n);
    for (std::size_t i = 0; i < n; ++i) {
        resp_spec[i] = (num_a_[i] / (den_b_[i] + 1e-8)) * f_spec[i];
    }
    const std::array<std::size_t, 2> shape = {win_h_, win_w_};
    ifftn_into(resp_spec.data(), resp_spatial.data(), shape);

    double dy = 0.0, dx = 0.0, peak = 0.0;
    find_response_shift(resp_spatial, win_h_, win_w_, dy, dx, peak);
    if (!std::isfinite(peak)) {
        out_bbox = BBox{};
        return false;
    }

    cx_ = std::clamp(cx_ + dx, 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(cy_ + dy, 0.0, static_cast<double>(height - 1));

    // Online MOSSE model update at new position
    std::vector<std::complex<double>> f_new;
    extract_prep_fft(cx_, cy_, f_new);
    double mean_pow = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mean_pow += std::norm(f_new[i]);
    }
    mean_pow /= static_cast<double>(n);
    const double reg = std::max(1e-6, 1e-4 * mean_pow);
    constexpr double kEta = 0.125;
    for (std::size_t i = 0; i < n; ++i) {
        num_a_[i] = (1.0 - kEta) * num_a_[i] + kEta * g_spec_[i] * std::conj(f_new[i]);
        den_b_[i] = (1.0 - kEta) * den_b_[i] + kEta * (std::norm(f_new[i]) + reg);
    }

    bbox_.x = cx_ - 0.5 * bbox_.w;
    bbox_.y = cy_ - 0.5 * bbox_.h;
    out_bbox = bbox_;
    return true;
}

bool TrackerMOSSE::init(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerMOSSE::init(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerMOSSE::init(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerMOSSE::update(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerMOSSE::update(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerMOSSE::update(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}

// ---------------------------------------------------------------------------
// TrackerKCF
// ---------------------------------------------------------------------------

TrackerKCF::TrackerKCF(std::string feature, double interp_factor, double sigma, double lam)
    : feature_(to_lower_ascii(std::move(feature))),
      interp_factor_(interp_factor),
      sigma_(sigma),
      lam_(lam) {
    if (feature_ == "hog") {
        use_hog_ = true;
    } else if (feature_ == "raw" || feature_ == "gray") {
        use_hog_ = false;
    } else {
        throw std::invalid_argument("TrackerKCF feature must be 'hog' or 'raw'");
    }
    if (!std::isfinite(interp_factor_) || interp_factor_ < 0.0 || interp_factor_ > 1.0) {
        throw std::invalid_argument("TrackerKCF interp_factor must be in [0, 1]");
    }
    if (!std::isfinite(sigma_) || sigma_ <= 0.0) {
        throw std::invalid_argument("TrackerKCF sigma must be > 0");
    }
    if (!std::isfinite(lam_) || lam_ <= 0.0) {
        throw std::invalid_argument("TrackerKCF lam must be > 0");
    }
}

std::vector<std::complex<double>> TrackerKCF::gaussian_kernel_correlation(
    const std::vector<std::complex<double>>& xf,
    const std::vector<std::complex<double>>& zf,
    double xx,
    double zz) const {
    const std::size_t g_n = grid_h_ * grid_w_;
    std::vector<std::complex<double>> cross_spec(g_n, {0.0, 0.0});
    for (std::size_t c = 0; c < feat_ch_; ++c) {
        const std::complex<double>* xp = xf.data() + c * g_n;
        const std::complex<double>* zp = zf.data() + c * g_n;
        for (std::size_t i = 0; i < g_n; ++i) {
            cross_spec[i] += xp[i] * std::conj(zp[i]);
        }
    }
    std::vector<std::complex<double>> cross_spatial(g_n);
    const std::array<std::size_t, 2> shape = {grid_h_, grid_w_};
    ifftn_into(cross_spec.data(), cross_spatial.data(), shape);

    const double inv_total = 1.0 / static_cast<double>(g_n * feat_ch_);
    const double inv_s2 = 1.0 / (sigma_ * sigma_);
    std::vector<std::complex<double>> k_spatial(g_n);
    for (std::size_t i = 0; i < g_n; ++i) {
        const double dist2 = std::max(0.0, (xx + zz - 2.0 * cross_spatial[i].real()) * inv_total);
        k_spatial[i] = {std::exp(-dist2 * inv_s2), 0.0};
    }
    std::vector<std::complex<double>> k_spec(g_n);
    fftn_into(k_spatial.data(), k_spec.data(), shape);
    return k_spec;
}

template <class T>
bool TrackerKCF::init_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox bbox) {
    if (!image || channels == 0 || !valid_bbox_for_image(bbox, height, width)) {
        initialized_ = false;
        return false;
    }

    bbox_ = bbox;
    cx_ = std::clamp(bbox.x + 0.5 * bbox.w, 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(bbox.y + 0.5 * bbox.h, 0.0, static_cast<double>(height - 1));

    constexpr double kPadding = 2.5;
    const double win_h_f = bbox.h * kPadding;
    const double win_w_f = bbox.w * kPadding;

    if (use_hog_) {
        const double min_dim = std::min(bbox.w, bbox.h);
        cell_size_ = (min_dim < 10.0) ? 1 : (min_dim < 24.0) ? 2 : 4;
        feat_ch_ = 31;
    } else {
        cell_size_ = (std::max(win_h_f, win_w_f) > 160.0) ? 2 : 1;
        feat_ch_ = (channels >= 3) ? 3 : 1;
    }

    grid_h_ = next_fast_len(std::max<std::size_t>(
        6, static_cast<std::size_t>(std::llround(win_h_f / static_cast<double>(cell_size_)))));
    grid_w_ = next_fast_len(std::max<std::size_t>(
        6, static_cast<std::size_t>(std::llround(win_w_f / static_cast<double>(cell_size_)))));

    const std::size_t g_n = grid_h_ * grid_w_;
    hann_ = make_hann_2d(grid_h_, grid_w_);
    const double obj_gh = bbox.h / static_cast<double>(cell_size_);
    const double obj_gw = bbox.w / static_cast<double>(cell_size_);
    const double output_sigma = std::max(0.5, std::sqrt(obj_gh * obj_gw) * 0.125);
    y_spec_ = make_gaussian_target_spec(grid_h_, grid_w_, output_sigma);

    const std::size_t patch_h = grid_h_ * cell_size_;
    const std::size_t patch_w = grid_w_ * cell_size_;
    const std::size_t patch_c = (channels >= 3) ? 3 : 1;
    auto patch = extract_color_patch(image, height, width, channels, cx_, cy_, patch_h, patch_w, 1.0, patch_c);

    z_spatial_.resize(feat_ch_ * g_n);
    if (use_hog_) {
        extract_hog_cells(patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, 9, true, z_spatial_.data());
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            for (std::size_t i = 0; i < g_n; ++i) {
                z_spatial_[c * g_n + i] *= hann_[i];
            }
        }
    } else {
        // Raw pixel features centered around 0
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            for (std::size_t gy = 0; gy < grid_h_; ++gy) {
                for (std::size_t gx = 0; gx < grid_w_; ++gx) {
                    const std::size_t py = gy * cell_size_;
                    const std::size_t px = gx * cell_size_;
                    const double v = patch[c * (patch_h * patch_w) + py * patch_w + px] - 0.5;
                    z_spatial_[c * g_n + gy * grid_w_ + gx] = v * hann_[gy * grid_w_ + gx];
                }
            }
        }
    }

    z_norm2_ = 0.0;
    for (double v : z_spatial_) {
        z_norm2_ += v * v;
    }
    compute_features_fft(z_spatial_.data(), grid_h_, grid_w_, feat_ch_, z_spec_);

    const auto kxx = gaussian_kernel_correlation(z_spec_, z_spec_, z_norm2_, z_norm2_);
    alpha_f_.resize(g_n);
    for (std::size_t i = 0; i < g_n; ++i) {
        alpha_f_[i] = y_spec_[i] / (kxx[i] + lam_);
    }

    initialized_ = true;
    return true;
}

template <class T>
bool TrackerKCF::update_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox& out_bbox) {
    if (!initialized_ || !image || height == 0 || width == 0 || channels == 0) {
        out_bbox = BBox{};
        return false;
    }

    const std::size_t g_n = grid_h_ * grid_w_;
    const std::size_t patch_h = grid_h_ * cell_size_;
    const std::size_t patch_w = grid_w_ * cell_size_;
    const std::size_t patch_c = (channels >= 3) ? 3 : 1;

    auto extract_feats = [&](double center_x, double center_y, std::vector<double>& feat_spatial,
                             std::vector<std::complex<double>>& feat_spec, double& norm2) {
        auto patch = extract_color_patch(image, height, width, channels, center_x, center_y, patch_h, patch_w, 1.0, patch_c);
        feat_spatial.resize(feat_ch_ * g_n);
        if (use_hog_) {
            extract_hog_cells(patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, 9, true, feat_spatial.data());
            for (std::size_t c = 0; c < feat_ch_; ++c) {
                for (std::size_t i = 0; i < g_n; ++i) {
                    feat_spatial[c * g_n + i] *= hann_[i];
                }
            }
        } else {
            for (std::size_t c = 0; c < feat_ch_; ++c) {
                for (std::size_t gy = 0; gy < grid_h_; ++gy) {
                    for (std::size_t gx = 0; gx < grid_w_; ++gx) {
                        const std::size_t py = gy * cell_size_;
                        const std::size_t px = gx * cell_size_;
                        const double v = patch[c * (patch_h * patch_w) + py * patch_w + px] - 0.5;
                        feat_spatial[c * g_n + gy * grid_w_ + gx] = v * hann_[gy * grid_w_ + gx];
                    }
                }
            }
        }
        norm2 = 0.0;
        for (double v : feat_spatial) {
            norm2 += v * v;
        }
        compute_features_fft(feat_spatial.data(), grid_h_, grid_w_, feat_ch_, feat_spec);
    };

    std::vector<double> x_spatial;
    std::vector<std::complex<double>> x_spec;
    double x_norm2 = 0.0;
    extract_feats(cx_, cy_, x_spatial, x_spec, x_norm2);

    const auto kxz = gaussian_kernel_correlation(x_spec, z_spec_, x_norm2, z_norm2_);
    std::vector<std::complex<double>> resp_spec(g_n);
    std::vector<std::complex<double>> resp_spatial(g_n);
    for (std::size_t i = 0; i < g_n; ++i) {
        resp_spec[i] = alpha_f_[i] * kxz[i];
    }
    const std::array<std::size_t, 2> shape = {grid_h_, grid_w_};
    ifftn_into(resp_spec.data(), resp_spatial.data(), shape);

    double dy_cells = 0.0, dx_cells = 0.0, peak = 0.0;
    find_response_shift(resp_spatial, grid_h_, grid_w_, dy_cells, dx_cells, peak);
    if (!std::isfinite(peak)) {
        out_bbox = BBox{};
        return false;
    }

    cx_ = std::clamp(cx_ + dx_cells * static_cast<double>(cell_size_), 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(cy_ + dy_cells * static_cast<double>(cell_size_), 0.0, static_cast<double>(height - 1));

    // Model update at detected position
    std::vector<double> new_spatial;
    std::vector<std::complex<double>> new_spec;
    double new_norm2 = 0.0;
    extract_feats(cx_, cy_, new_spatial, new_spec, new_norm2);

    const auto kxx = gaussian_kernel_correlation(new_spec, new_spec, new_norm2, new_norm2);
    const double eta = interp_factor_;
    z_norm2_ = 0.0;
    for (std::size_t i = 0; i < z_spatial_.size(); ++i) {
        z_spatial_[i] = (1.0 - eta) * z_spatial_[i] + eta * new_spatial[i];
        z_norm2_ += z_spatial_[i] * z_spatial_[i];
        z_spec_[i] = (1.0 - eta) * z_spec_[i] + eta * new_spec[i];
    }
    for (std::size_t i = 0; i < g_n; ++i) {
        const std::complex<double> alpha_new = y_spec_[i] / (kxx[i] + lam_);
        alpha_f_[i] = (1.0 - eta) * alpha_f_[i] + eta * alpha_new;
    }

    bbox_.x = cx_ - 0.5 * bbox_.w;
    bbox_.y = cy_ - 0.5 * bbox_.h;
    out_bbox = bbox_;
    return true;
}

bool TrackerKCF::init(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerKCF::init(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerKCF::init(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerKCF::update(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerKCF::update(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerKCF::update(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}

// ---------------------------------------------------------------------------
// TrackerCSRT
// ---------------------------------------------------------------------------

namespace {

std::vector<double> compute_spatial_reliability_mask(
    const double* patch,
    std::size_t patch_h,
    std::size_t patch_w,
    std::size_t patch_c,
    std::size_t cell_size,
    std::size_t grid_h,
    std::size_t grid_w,
    double obj_h_cells,
    double obj_w_cells) {
    const std::size_t p_n = patch_h * patch_w;
    const std::size_t g_n = grid_h * grid_w;
    constexpr int kBins = 16;
    const int hist_size = (patch_c >= 3) ? (kBins * kBins * kBins) : kBins;
    std::vector<double> fg_hist(static_cast<std::size_t>(hist_size), 1e-3);
    std::vector<double> bg_hist(static_cast<std::size_t>(hist_size), 1e-3);

    const double half_gh = 0.5 * static_cast<double>(grid_h);
    const double half_gw = 0.5 * static_cast<double>(grid_w);
    const double obj_ry = 0.5 * obj_h_cells;
    const double obj_rx = 0.5 * obj_w_cells;

    auto bin_index = [&](std::size_t py, std::size_t px) -> int {
        const std::size_t idx = py * patch_w + px;
        if (patch_c >= 3) {
            const int b0 = std::clamp(static_cast<int>(patch[0 * p_n + idx] * (kBins - 1)), 0, kBins - 1);
            const int b1 = std::clamp(static_cast<int>(patch[1 * p_n + idx] * (kBins - 1)), 0, kBins - 1);
            const int b2 = std::clamp(static_cast<int>(patch[2 * p_n + idx] * (kBins - 1)), 0, kBins - 1);
            return (b0 * kBins + b1) * kBins + b2;
        }
        return std::clamp(static_cast<int>(patch[idx] * (kBins - 1)), 0, kBins - 1);
    };

    double fg_sum = 0.0;
    double bg_sum = 0.0;
    for (std::size_t py = 0; py < patch_h; ++py) {
        const double cy = (static_cast<double>(py) + 0.5) / static_cast<double>(cell_size);
        const bool in_y = std::abs(cy - half_gh) <= obj_ry;
        for (std::size_t px = 0; px < patch_w; ++px) {
            const double cx = (static_cast<double>(px) + 0.5) / static_cast<double>(cell_size);
            const bool in_x = std::abs(cx - half_gw) <= obj_rx;
            const int b = bin_index(py, px);
            if (in_y && in_x) {
                fg_hist[static_cast<std::size_t>(b)] += 1.0;
                fg_sum += 1.0;
            } else {
                bg_hist[static_cast<std::size_t>(b)] += 1.0;
                bg_sum += 1.0;
            }
        }
    }
    fg_sum = std::max(1.0, fg_sum);
    bg_sum = std::max(1.0, bg_sum);

    std::vector<double> mask(g_n, 0.0);
    for (std::size_t gy = 0; gy < grid_h; ++gy) {
        const double dy = std::abs((static_cast<double>(gy) + 0.5) - half_gh) / std::max(0.5, obj_ry);
        for (std::size_t gx = 0; gx < grid_w; ++gx) {
            const double dx = std::abs((static_cast<double>(gx) + 0.5) - half_gw) / std::max(0.5, obj_rx);
            const std::size_t py = std::min(gy * cell_size + cell_size / 2, patch_h - 1);
            const std::size_t px = std::min(gx * cell_size + cell_size / 2, patch_w - 1);
            const int b = bin_index(py, px);
            const double p_fg = fg_hist[static_cast<std::size_t>(b)] / fg_sum;
            const double p_bg = bg_hist[static_cast<std::size_t>(b)] / bg_sum;
            const double post = p_fg / (p_fg + p_bg + 1e-12);
            if (dy <= 0.65 && dx <= 0.65) {
                mask[gy * grid_w + gx] = 1.0;
            } else if (dy <= 1.15 && dx <= 1.15) {
                mask[gy * grid_w + gx] = std::max(0.25, post);
            } else {
                mask[gy * grid_w + gx] = 0.0;
            }
        }
    }
    return mask;
}

} // namespace

TrackerCSRT::TrackerCSRT(int num_hog_bins, double padding)
    : num_hog_bins_(num_hog_bins), padding_(padding) {
    if (num_hog_bins_ < 1) {
        throw std::invalid_argument("TrackerCSRT num_hog_bins must be >= 1");
    }
    if (!std::isfinite(padding_) || padding_ < 1.0) {
        throw std::invalid_argument("TrackerCSRT padding must be >= 1.0");
    }
}

void TrackerCSRT::solve_admm_filters(
    const std::vector<std::complex<double>>& f_spec,
    const std::vector<double>& mask,
    std::vector<std::complex<double>>& h_spec) const {
    const std::size_t g_n = grid_h_ * grid_w_;
    const std::array<std::size_t, 2> shape = {grid_h_, grid_w_};

    std::vector<std::complex<double>> hc_spec(feat_ch_ * g_n, {0.0, 0.0});
    std::vector<std::complex<double>> l_spec(feat_ch_ * g_n, {0.0, 0.0});
    std::vector<std::complex<double>> rhs_buf(g_n);
    std::vector<std::complex<double>> spatial_buf(g_n);
    h_spec.assign(feat_ch_ * g_n, {0.0, 0.0});

    // Precompute ||f(omega)||^2 across channels at each frequency
    std::vector<double> f_pow(g_n, 0.0);
    for (std::size_t c = 0; c < feat_ch_; ++c) {
        const std::complex<double>* fp = f_spec.data() + c * g_n;
        for (std::size_t i = 0; i < g_n; ++i) {
            f_pow[i] += std::norm(fp[i]);
        }
    }

    constexpr double kLambda = 0.01;
    double mu = 5.0;
    constexpr double kBeta = 3.0;
    constexpr double kMuMax = 20.0;
    constexpr int kAdmmIters = 4;

    std::vector<std::complex<double>> b_all(feat_ch_ * g_n);
    std::vector<std::complex<double>> fhb(g_n);

    for (int it = 0; it < kAdmmIters; ++it) {
        // h-subproblem via Sherman-Morrison per frequency
        std::fill(fhb.begin(), fhb.end(), std::complex<double>(0.0, 0.0));
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            const std::complex<double>* fp = f_spec.data() + c * g_n;
            const std::complex<double>* hcp = hc_spec.data() + c * g_n;
            const std::complex<double>* lp = l_spec.data() + c * g_n;
            std::complex<double>* bp = b_all.data() + c * g_n;
            for (std::size_t i = 0; i < g_n; ++i) {
                const std::complex<double> b = fp[i] * std::conj(y_spec_[i]) + mu * hcp[i] - lp[i];
                bp[i] = b;
                fhb[i] += std::conj(fp[i]) * b;
            }
        }
        const double inv_mu = 1.0 / mu;
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            const std::complex<double>* fp = f_spec.data() + c * g_n;
            const std::complex<double>* bp = b_all.data() + c * g_n;
            std::complex<double>* hp = h_spec.data() + c * g_n;
            for (std::size_t i = 0; i < g_n; ++i) {
                const std::complex<double> corr = (fp[i] * fhb[i]) / (mu + f_pow[i]);
                hp[i] = (bp[i] - corr) * inv_mu;
            }
        }

        // hc-subproblem (spatial reliability mask + L2 regularization)
        const double inv_reg = 1.0 / (mu + kLambda);
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            const std::complex<double>* hp = h_spec.data() + c * g_n;
            const std::complex<double>* lp = l_spec.data() + c * g_n;
            std::complex<double>* hcp = hc_spec.data() + c * g_n;
            for (std::size_t i = 0; i < g_n; ++i) {
                rhs_buf[i] = mu * hp[i] + lp[i];
            }
            ifftn_into(rhs_buf.data(), spatial_buf.data(), shape);
            for (std::size_t i = 0; i < g_n; ++i) {
                spatial_buf[i] = {spatial_buf[i].real() * mask[i] * inv_reg, 0.0};
            }
            fftn_into(spatial_buf.data(), hcp, shape);
        }

        // Dual update
        for (std::size_t i = 0; i < l_spec.size(); ++i) {
            l_spec[i] += mu * (h_spec[i] - hc_spec[i]);
        }
        mu = std::min(kMuMax, mu * kBeta);
    }
}

template <class T>
bool TrackerCSRT::init_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox bbox) {
    if (!image || channels == 0 || !valid_bbox_for_image(bbox, height, width)) {
        initialized_ = false;
        return false;
    }

    bbox_ = bbox;
    init_w_ = bbox.w;
    init_h_ = bbox.h;
    scale_factor_ = 1.0;
    cx_ = std::clamp(bbox.x + 0.5 * bbox.w, 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(bbox.y + 0.5 * bbox.h, 0.0, static_cast<double>(height - 1));

    const double min_dim = std::min(bbox.w, bbox.h);
    cell_size_ = (min_dim < 10.0) ? 1 : (min_dim < 24.0) ? 2 : 4;

    grid_h_ = next_fast_len(std::max<std::size_t>(
        6, static_cast<std::size_t>(std::llround(bbox.h * padding_ / static_cast<double>(cell_size_)))));
    grid_w_ = next_fast_len(std::max<std::size_t>(
        6, static_cast<std::size_t>(std::llround(bbox.w * padding_ / static_cast<double>(cell_size_)))));

    const std::size_t g_n = grid_h_ * grid_w_;
    const std::size_t patch_h = grid_h_ * cell_size_;
    const std::size_t patch_w = grid_w_ * cell_size_;
    const std::size_t patch_c = (channels >= 3) ? 3 : 1;
    const std::size_t hog_ch = static_cast<std::size_t>(num_hog_bins_);
    feat_ch_ = hog_ch + patch_c;

    hann_ = make_hann_2d(grid_h_, grid_w_);
    const double obj_gh = bbox.h / static_cast<double>(cell_size_);
    const double obj_gw = bbox.w / static_cast<double>(cell_size_);
    const double output_sigma = std::max(0.5, std::sqrt(obj_gh * obj_gw) * 0.125);
    y_spec_ = make_gaussian_target_spec(grid_h_, grid_w_, output_sigma);

    auto patch = extract_color_patch(image, height, width, channels, cx_, cy_, patch_h, patch_w, 1.0, patch_c);
    mask_ = compute_spatial_reliability_mask(
        patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, obj_gh, obj_gw);

    std::vector<double> feats(feat_ch_ * g_n, 0.0);
    extract_hog_cells(patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, hog_ch, false, feats.data());
    for (std::size_t c = 0; c < patch_c; ++c) {
        for (std::size_t gy = 0; gy < grid_h_; ++gy) {
            for (std::size_t gx = 0; gx < grid_w_; ++gx) {
                const std::size_t py = gy * cell_size_;
                const std::size_t px = gx * cell_size_;
                feats[(hog_ch + c) * g_n + gy * grid_w_ + gx] =
                    patch[c * (patch_h * patch_w) + py * patch_w + px] - 0.5;
            }
        }
    }
    for (std::size_t c = 0; c < feat_ch_; ++c) {
        for (std::size_t i = 0; i < g_n; ++i) {
            feats[c * g_n + i] *= hann_[i];
        }
    }

    std::vector<std::complex<double>> f_spec;
    compute_features_fft(feats.data(), grid_h_, grid_w_, feat_ch_, f_spec);
    solve_admm_filters(f_spec, mask_, h_spec_);

    // Channel reliability weights from individual channel peak responses
    ch_weights_.assign(feat_ch_, 1.0 / static_cast<double>(feat_ch_));
    std::vector<std::complex<double>> resp_spec(g_n);
    std::vector<std::complex<double>> resp_spatial(g_n);
    const std::array<std::size_t, 2> shape = {grid_h_, grid_w_};
    double w_sum = 0.0;
    for (std::size_t c = 0; c < feat_ch_; ++c) {
        const std::complex<double>* fp = f_spec.data() + c * g_n;
        const std::complex<double>* hp = h_spec_.data() + c * g_n;
        for (std::size_t i = 0; i < g_n; ++i) {
            resp_spec[i] = fp[i] * std::conj(hp[i]);
        }
        ifftn_into(resp_spec.data(), resp_spatial.data(), shape);
        double max_r = 0.0;
        for (std::size_t i = 0; i < g_n; ++i) {
            max_r = std::max(max_r, resp_spatial[i].real());
        }
        ch_weights_[c] = std::max(1e-3, max_r);
        w_sum += ch_weights_[c];
    }
    for (double& w_c : ch_weights_) {
        w_c /= w_sum;
    }

    initialized_ = true;
    return true;
}

template <class T>
bool TrackerCSRT::update_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    BBox& out_bbox) {
    if (!initialized_ || !image || height == 0 || width == 0 || channels == 0) {
        out_bbox = BBox{};
        return false;
    }

    const std::size_t g_n = grid_h_ * grid_w_;
    const std::size_t patch_h = grid_h_ * cell_size_;
    const std::size_t patch_w = grid_w_ * cell_size_;
    const std::size_t patch_c = (channels >= 3) ? 3 : 1;
    const std::size_t hog_ch = static_cast<std::size_t>(num_hog_bins_);
    const std::array<std::size_t, 2> shape = {grid_h_, grid_w_};

    auto eval_response = [&](double center_x, double center_y, double scale,
                             std::vector<std::complex<double>>& out_f_spec,
                             std::vector<double>& out_patch,
                             double& dy_cells, double& dx_cells, double& peak) {
        out_patch = extract_color_patch(image, height, width, channels, center_x, center_y, patch_h, patch_w, scale, patch_c);
        std::vector<double> feats(feat_ch_ * g_n, 0.0);
        extract_hog_cells(out_patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, hog_ch, false, feats.data());
        for (std::size_t c = 0; c < patch_c; ++c) {
            for (std::size_t gy = 0; gy < grid_h_; ++gy) {
                for (std::size_t gx = 0; gx < grid_w_; ++gx) {
                    const std::size_t py = gy * cell_size_;
                    const std::size_t px = gx * cell_size_;
                    feats[(hog_ch + c) * g_n + gy * grid_w_ + gx] =
                        out_patch[c * (patch_h * patch_w) + py * patch_w + px] - 0.5;
                }
            }
        }
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            for (std::size_t i = 0; i < g_n; ++i) {
                feats[c * g_n + i] *= hann_[i];
            }
        }
        compute_features_fft(feats.data(), grid_h_, grid_w_, feat_ch_, out_f_spec);

        std::vector<std::complex<double>> resp_spec(g_n, {0.0, 0.0});
        for (std::size_t c = 0; c < feat_ch_; ++c) {
            const double wc = ch_weights_[c];
            const std::complex<double>* fp = out_f_spec.data() + c * g_n;
            const std::complex<double>* hp = h_spec_.data() + c * g_n;
            for (std::size_t i = 0; i < g_n; ++i) {
                resp_spec[i] += wc * fp[i] * std::conj(hp[i]);
            }
        }
        std::vector<std::complex<double>> resp_spatial(g_n);
        ifftn_into(resp_spec.data(), resp_spatial.data(), shape);
        find_response_shift(resp_spatial, grid_h_, grid_w_, dy_cells, dx_cells, peak);
    };

    const std::array<double, 3> scale_mults = {1.0, 0.98, 1.02};
    double best_peak = -1e30;
    double best_dy = 0.0;
    double best_dx = 0.0;
    double best_mult = 1.0;

    std::vector<std::complex<double>> f_spec;
    std::vector<double> patch;
    for (std::size_t si = 0; si < scale_mults.size(); ++si) {
        double dy_c = 0.0, dx_c = 0.0, pk = 0.0;
        eval_response(cx_, cy_, scale_factor_ * scale_mults[si], f_spec, patch, dy_c, dx_c, pk);
        const double weighted_pk = (si == 0) ? pk : (pk * 0.995);
        if (std::isfinite(pk) && weighted_pk > best_peak) {
            best_peak = weighted_pk;
            best_dy = dy_c;
            best_dx = dx_c;
            best_mult = scale_mults[si];
        }
    }

    if (!std::isfinite(best_peak) || best_peak < -1e20) {
        out_bbox = BBox{};
        return false;
    }

    const double step_scale = scale_factor_ * static_cast<double>(cell_size_);
    cx_ = std::clamp(cx_ + best_dx * step_scale, 0.0, static_cast<double>(width - 1));
    cy_ = std::clamp(cy_ + best_dy * step_scale, 0.0, static_cast<double>(height - 1));
    scale_factor_ = std::clamp(scale_factor_ * (1.0 + 0.5 * (best_mult - 1.0)), 0.25, 4.0);

    // Re-extract at updated position & solve ADMM update
    double dummy_dy = 0.0, dummy_dx = 0.0, dummy_pk = 0.0;
    eval_response(cx_, cy_, scale_factor_, f_spec, patch, dummy_dy, dummy_dx, dummy_pk);

    const double obj_gh = init_h_ / static_cast<double>(cell_size_);
    const double obj_gw = init_w_ / static_cast<double>(cell_size_);
    auto new_mask = compute_spatial_reliability_mask(
        patch.data(), patch_h, patch_w, patch_c, cell_size_, grid_h_, grid_w_, obj_gh, obj_gw);

    std::vector<std::complex<double>> h_new;
    solve_admm_filters(f_spec, new_mask, h_new);

    constexpr double kEta = 0.02;
    for (std::size_t i = 0; i < h_spec_.size(); ++i) {
        h_spec_[i] = (1.0 - kEta) * h_spec_[i] + kEta * h_new[i];
    }
    for (std::size_t i = 0; i < mask_.size(); ++i) {
        mask_[i] = (1.0 - kEta) * mask_[i] + kEta * new_mask[i];
    }

    bbox_.w = std::max(2.0, init_w_ * scale_factor_);
    bbox_.h = std::max(2.0, init_h_ * scale_factor_);
    bbox_.x = cx_ - 0.5 * bbox_.w;
    bbox_.y = cy_ - 0.5 * bbox_.h;

    out_bbox = bbox_;
    return true;
}

bool TrackerCSRT::init(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerCSRT::init(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerCSRT::init(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox bbox) {
    return init_impl(image, h, w, c, bbox);
}
bool TrackerCSRT::update(const std::uint8_t* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerCSRT::update(const float* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}
bool TrackerCSRT::update(const double* image, std::size_t h, std::size_t w, std::size_t c, BBox& out_bbox) {
    return update_impl(image, h, w, c, out_bbox);
}

// ---------------------------------------------------------------------------
// MeanShift & CamShift
// ---------------------------------------------------------------------------

namespace {

template <class T>
MeanShiftResult mean_shift_impl(
    const T* prob_image,
    std::size_t height,
    std::size_t width,
    BBox window,
    int max_iters,
    double eps) {
    if (!prob_image || height == 0 || width == 0) {
        throw std::invalid_argument("mean_shift_track requires a non-empty prob_image");
    }
    if (max_iters < 0) {
        throw std::invalid_argument("mean_shift_track max_iters must be >= 0");
    }
    if (!std::isfinite(eps) || eps < 0.0) {
        throw std::invalid_argument("mean_shift_track eps must be >= 0");
    }

    const int H = static_cast<int>(height);
    const int W = static_cast<int>(width);
    int win_w = std::max(1, static_cast<int>(std::llround(window.w)));
    int win_h = std::max(1, static_cast<int>(std::llround(window.h)));
    win_w = std::min(win_w, W);
    win_h = std::min(win_h, H);

    int cur_x = std::clamp(static_cast<int>(std::llround(window.x)), 0, W - win_w);
    int cur_y = std::clamp(static_cast<int>(std::llround(window.y)), 0, H - win_h);

    const double eps2 = eps * eps;
    int iters = 0;

    for (int it = 0; it < max_iters; ++it) {
        ++iters;
        double m00 = 0.0;
        double m10 = 0.0;
        double m01 = 0.0;

        for (int y = cur_y; y < cur_y + win_h; ++y) {
            const T* row = prob_image + static_cast<std::size_t>(y) * width;
            for (int x = cur_x; x < cur_x + win_w; ++x) {
                const double v = std::max(0.0, static_cast<double>(row[x]));
                m00 += v;
                m10 += static_cast<double>(x) * v;
                m01 += static_cast<double>(y) * v;
            }
        }

        if (m00 <= 1e-15) {
            break;
        }

        const double xc = m10 / m00;
        const double yc = m01 / m00;
        const int dx = static_cast<int>(std::llround(xc - (static_cast<double>(cur_x) + 0.5 * static_cast<double>(win_w - 1))));
        const int dy = static_cast<int>(std::llround(yc - (static_cast<double>(cur_y) + 0.5 * static_cast<double>(win_h - 1))));

        const int nx = std::clamp(cur_x + dx, 0, W - win_w);
        const int ny = std::clamp(cur_y + dy, 0, H - win_h);
        const bool stationary = (nx == cur_x && ny == cur_y);
        const double step2 = static_cast<double>((nx - cur_x) * (nx - cur_x) + (ny - cur_y) * (ny - cur_y));
        cur_x = nx;
        cur_y = ny;

        if (stationary || step2 < eps2) {
            break;
        }
    }

    MeanShiftResult res;
    res.window = {
        static_cast<double>(cur_x),
        static_cast<double>(cur_y),
        static_cast<double>(win_w),
        static_cast<double>(win_h)
    };
    res.iters = iters;
    return res;
}

template <class T>
CamShiftResult camshift_impl(
    const T* prob_image,
    std::size_t height,
    std::size_t width,
    BBox window,
    int max_iters,
    double eps) {
    const auto ms = mean_shift_impl(prob_image, height, width, window, max_iters, eps);
    const int H = static_cast<int>(height);
    const int W = static_cast<int>(width);

    const int wx = static_cast<int>(ms.window.x);
    const int wy = static_cast<int>(ms.window.y);
    const int ww = static_cast<int>(ms.window.w);
    const int wh = static_cast<int>(ms.window.h);

    const int margin = std::clamp(static_cast<int>(std::llround(0.1 * std::max(ww, wh))), 1, 4);
    const int x0 = std::max(0, wx - margin);
    const int y0 = std::max(0, wy - margin);
    const int x1 = std::min(W, wx + ww + margin);
    const int y1 = std::min(H, wy + wh + margin);

    double m00 = 0.0, m10 = 0.0, m01 = 0.0;
    double m20 = 0.0, m11 = 0.0, m02 = 0.0;
    for (int y = y0; y < y1; ++y) {
        const T* row = prob_image + static_cast<std::size_t>(y) * width;
        const double dy = static_cast<double>(y);
        for (int x = x0; x < x1; ++x) {
            const double v = std::max(0.0, static_cast<double>(row[x]));
            const double dx = static_cast<double>(x);
            m00 += v;
            m10 += dx * v;
            m01 += dy * v;
            m20 += dx * dx * v;
            m11 += dx * dy * v;
            m02 += dy * dy * v;
        }
    }

    CamShiftResult out;
    if (m00 <= 1e-15) {
        out.ellipse = {
            ms.window.x + 0.5 * ms.window.w,
            ms.window.y + 0.5 * ms.window.h,
            0.0,
            0.0,
            0.0
        };
        out.window = ms.window;
        return out;
    }

    const double cx = m10 / m00;
    const double cy = m01 / m00;
    const double a = std::max(0.0, m20 / m00 - cx * cx);
    const double b = 2.0 * (m11 / m00 - cx * cy);
    const double c = std::max(0.0, m02 / m00 - cy * cy);

    const double disc = std::hypot(b, a - c);
    const double lam1 = std::max(0.0, 0.5 * ((a + c) + disc));
    const double lam2 = std::max(0.0, 0.5 * ((a + c) - disc));
    const double theta = 0.5 * std::atan2(b, a - c);

    const double ell_w = 4.0 * std::sqrt(lam1);
    const double ell_h = 4.0 * std::sqrt(lam2);
    const double angle_deg = theta * (180.0 / kPi);

    const double cos_t = std::abs(std::cos(theta));
    const double sin_t = std::abs(std::sin(theta));
    const double bw = std::max(1.0, std::min(static_cast<double>(W), ell_w * cos_t + ell_h * sin_t));
    const double bh = std::max(1.0, std::min(static_cast<double>(H), ell_w * sin_t + ell_h * cos_t));
    const double bx = std::clamp(cx - 0.5 * bw, 0.0, static_cast<double>(W) - bw);
    const double by = std::clamp(cy - 0.5 * bh, 0.0, static_cast<double>(H) - bh);

    out.ellipse = {cx, cy, ell_w, ell_h, angle_deg};
    out.window = {bx, by, bw, bh};
    return out;
}

} // namespace

MeanShiftResult mean_shift_track(
    const std::uint8_t* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return mean_shift_impl(prob_image, height, width, window, max_iters, eps);
}
MeanShiftResult mean_shift_track(
    const float* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return mean_shift_impl(prob_image, height, width, window, max_iters, eps);
}
MeanShiftResult mean_shift_track(
    const double* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return mean_shift_impl(prob_image, height, width, window, max_iters, eps);
}

CamShiftResult camshift(
    const std::uint8_t* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return camshift_impl(prob_image, height, width, window, max_iters, eps);
}
CamShiftResult camshift(
    const float* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return camshift_impl(prob_image, height, width, window, max_iters, eps);
}
CamShiftResult camshift(
    const double* prob_image, std::size_t height, std::size_t width,
    BBox window, int max_iters, double eps) {
    return camshift_impl(prob_image, height, width, window, max_iters, eps);
}

} // namespace slimcv::tracking
