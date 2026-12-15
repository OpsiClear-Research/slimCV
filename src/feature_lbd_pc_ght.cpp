#include "slimcv/vision_detectors_c6.hpp"
#include "slimcv/fft.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void l2_normalize_clamp(std::vector<double>& v, double clamp_val) noexcept {
    double n2 = 0.0;
    for (double x : v) n2 += x * x;
    if (n2 <= 1e-24) {
        std::fill(v.begin(), v.end(), 0.0);
        return;
    }
    double inv_n = 1.0 / std::sqrt(n2);
    for (double& x : v) x = std::min(x * inv_n, clamp_val);

    n2 = 0.0;
    for (double x : v) n2 += x * x;
    if (n2 <= 1e-24) {
        std::fill(v.begin(), v.end(), 0.0);
        return;
    }
    inv_n = 1.0 / std::sqrt(n2);
    for (double& x : v) x *= inv_n;
}

inline double sample_bilinear_clamped(
    const double* img, std::size_t h, std::size_t w, double y, double x) noexcept {
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(yc);
    const std::size_t x0 = static_cast<std::size_t>(xc);
    const std::size_t y1 = std::min(h - 1, y0 + 1);
    const std::size_t x1 = std::min(w - 1, x0 + 1);
    const double fy = yc - static_cast<double>(y0);
    const double fx = xc - static_cast<double>(x0);
    const double v00 = img[y0 * w + x0];
    const double v01 = img[y0 * w + x1];
    const double v10 = img[y1 * w + x0];
    const double v11 = img[y1 * w + x1];
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
           fy * ((1.0 - fx) * v10 + fx * v11);
}

} // namespace

// ---------------------------------------------------------------------------
// 2. Line Band Descriptor (LBD)
// ---------------------------------------------------------------------------

std::vector<double> compute_lbd(
    const double* image,
    std::size_t height,
    std::size_t width,
    const double* lines,
    std::size_t n_lines,
    int n_bands,
    int band_width) {

    if (!image) {
        throw std::invalid_argument("compute_lbd: image must not be null");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("compute_lbd: image dimensions must be positive");
    }
    if (n_lines > 0 && !lines) {
        throw std::invalid_argument("compute_lbd: lines must not be null when n_lines > 0");
    }
    if (n_bands < 1) {
        throw std::invalid_argument("compute_lbd: n_bands must be >= 1");
    }
    if (band_width < 1) {
        throw std::invalid_argument("compute_lbd: band_width must be >= 1");
    }

    const std::size_t desc_dim = static_cast<std::size_t>(n_bands) * 8;
    std::vector<double> out(n_lines * desc_dim, 0.0);
    if (n_lines == 0) return out;

    const std::size_t hw = height * width;
    const int h_i = static_cast<int>(height);
    const int w_i = static_cast<int>(width);

    // Light 3x3 Gaussian smoothing before gradients for rotation isotropy
    std::vector<double> smooth(hw, 0.0);
    for (int y = 0; y < h_i; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(h_i - 1, y + 1);
        for (int x = 0; x < w_i; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(w_i - 1, x + 1);
            const double val =
                (image[static_cast<std::size_t>(ym) * width + static_cast<std::size_t>(xm)] +
                 2.0 * image[static_cast<std::size_t>(ym) * width + static_cast<std::size_t>(x)] +
                 image[static_cast<std::size_t>(ym) * width + static_cast<std::size_t>(xp)] +
                 2.0 * image[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xm)] +
                 4.0 * image[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] +
                 2.0 * image[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xp)] +
                 image[static_cast<std::size_t>(yp) * width + static_cast<std::size_t>(xm)] +
                 2.0 * image[static_cast<std::size_t>(yp) * width + static_cast<std::size_t>(x)] +
                 image[static_cast<std::size_t>(yp) * width + static_cast<std::size_t>(xp)]) * (1.0 / 16.0);
            smooth[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = val;
        }
    }

    std::vector<double> gy(hw, 0.0);
    std::vector<double> gx(hw, 0.0);
    for (int y = 0; y < h_i; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(h_i - 1, y + 1);
        const double dy_scale = (yp == ym) ? 1.0 : (yp - ym == 1 ? 1.0 : 0.5);
        for (int x = 0; x < w_i; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(w_i - 1, x + 1);
            const double dx_scale = (xp == xm) ? 1.0 : (xp - xm == 1 ? 1.0 : 0.5);
            const std::size_t idx = static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x);
            gx[idx] = (smooth[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xp)] -
                       smooth[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xm)]) * dx_scale;
            gy[idx] = (smooth[static_cast<std::size_t>(yp) * width + static_cast<std::size_t>(x)] -
                       smooth[static_cast<std::size_t>(ym) * width + static_cast<std::size_t>(x)]) * dy_scale;
        }
    }

    const double sigma_g = std::max(1.0, 0.5 * static_cast<double>(n_bands * band_width - 1));
    const double inv_2sg2 = 1.0 / (2.0 * sigma_g * sigma_g);
    const double sigma_l = static_cast<double>(band_width);
    const double inv_2sl2 = 1.0 / (2.0 * sigma_l * sigma_l);
    const double half_bands = 0.5 * static_cast<double>(n_bands - 1);

    std::vector<double> means(static_cast<std::size_t>(n_bands) * 4, 0.0);
    std::vector<double> stds(static_cast<std::size_t>(n_bands) * 4, 0.0);
    std::vector<std::array<double, 4>> row_stats;

    for (std::size_t li = 0; li < n_lines; ++li) {
        const double y1 = lines[4 * li + 0];
        const double x1 = lines[4 * li + 1];
        const double y2 = lines[4 * li + 2];
        const double x2 = lines[4 * li + 3];
        if (!std::isfinite(y1) || !std::isfinite(x1) || !std::isfinite(y2) || !std::isfinite(x2)) {
            continue;
        }
        const double dy = y2 - y1;
        const double dx = x2 - x1;
        const double len = std::hypot(dy, dx);
        if (len < 1e-6) continue;

        const double dl_y = dy / len;
        const double dl_x = dx / len;
        const double do_y = -dx / len;
        const double do_x = dy / len;

        const int n_steps = std::max(1, static_cast<int>(std::ceil(len)));
        const double dt = len / static_cast<double>(n_steps);
        row_stats.resize(static_cast<std::size_t>(n_steps));

        std::fill(means.begin(), means.end(), 0.0);
        std::fill(stds.begin(), stds.end(), 0.0);

        for (int b = 0; b < n_bands; ++b) {
            const double cj = (static_cast<double>(b) - half_bands) * static_cast<double>(band_width);
            for (int k = 0; k < n_steps; ++k) {
                const double t = (static_cast<double>(k) + 0.5) * dt;
                const double base_y = y1 + t * dl_y;
                const double base_x = x1 + t * dl_x;

                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, sw = 0.0;
                for (int off = -band_width; off <= band_width; ++off) {
                    const double s = cj + static_cast<double>(off);
                    const double py = base_y + s * do_y;
                    const double px = base_x + s * do_x;
                    if (py < 0.0 || py > static_cast<double>(height - 1) ||
                        px < 0.0 || px > static_cast<double>(width - 1)) {
                        continue;
                    }
                    const double fg = std::exp(-(s * s) * inv_2sg2);
                    const double fl = std::exp(-(static_cast<double>(off * off)) * inv_2sl2);
                    const double w = fg * fl;

                    const double gvy = sample_bilinear_clamped(gy.data(), height, width, py, px);
                    const double gvx = sample_bilinear_clamped(gx.data(), height, width, py, px);
                    const double g_dl = gvy * dl_y + gvx * dl_x;
                    const double g_do = gvy * do_y + gvx * do_x;

                    if (g_dl >= 0.0) s0 += w * g_dl;
                    else s1 += w * (-g_dl);
                    if (g_do >= 0.0) s2 += w * g_do;
                    else s3 += w * (-g_do);
                    sw += w;
                }
                if (sw > 1e-12) {
                    const double inv_sw = 1.0 / sw;
                    row_stats[static_cast<std::size_t>(k)] = {
                        s0 * inv_sw, s1 * inv_sw, s2 * inv_sw, s3 * inv_sw};
                } else {
                    row_stats[static_cast<std::size_t>(k)] = {0.0, 0.0, 0.0, 0.0};
                }
            }

            const std::size_t boff = static_cast<std::size_t>(b) * 4;
            for (int c = 0; c < 4; ++c) {
                double m = 0.0;
                for (int k = 0; k < n_steps; ++k) m += row_stats[static_cast<std::size_t>(k)][static_cast<std::size_t>(c)];
                m /= static_cast<double>(n_steps);
                double var = 0.0;
                for (int k = 0; k < n_steps; ++k) {
                    const double diff = row_stats[static_cast<std::size_t>(k)][static_cast<std::size_t>(c)] - m;
                    var += diff * diff;
                }
                var /= static_cast<double>(n_steps);
                means[boff + static_cast<std::size_t>(c)] = m;
                stds[boff + static_cast<std::size_t>(c)] = std::sqrt(var);
            }
        }

        l2_normalize_clamp(means, 0.4);
        l2_normalize_clamp(stds, 0.4);

        double* dst = out.data() + li * desc_dim;
        double norm2 = 0.0;
        for (int b = 0; b < n_bands; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * 4;
            const std::size_t doff = static_cast<std::size_t>(b) * 8;
            for (int c = 0; c < 4; ++c) {
                const double mv = means[boff + static_cast<std::size_t>(c)];
                const double sv = stds[boff + static_cast<std::size_t>(c)];
                dst[doff + static_cast<std::size_t>(c)] = mv;
                dst[doff + 4 + static_cast<std::size_t>(c)] = sv;
                norm2 += mv * mv + sv * sv;
            }
        }
        if (norm2 > 1e-24) {
            const double inv_n = 1.0 / std::sqrt(norm2);
            for (std::size_t j = 0; j < desc_dim; ++j) {
                dst[j] *= inv_n;
            }
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// 3. LBD Matching (L2 + Lowe ratio test + cross-check)
// ---------------------------------------------------------------------------

LbdMatchResult match_lbd(
    const double* desc1,
    std::size_t n1,
    const double* desc2,
    std::size_t n2,
    std::size_t dim,
    double ratio_thresh) {

    if (dim == 0) {
        throw std::invalid_argument("match_lbd: descriptor dimension must be positive");
    }
    if (!std::isfinite(ratio_thresh) || ratio_thresh <= 0.0) {
        throw std::invalid_argument("match_lbd: ratio_thresh must be finite and positive");
    }
    if (n1 > 0 && !desc1) {
        throw std::invalid_argument("match_lbd: desc1 must not be null");
    }
    if (n2 > 0 && !desc2) {
        throw std::invalid_argument("match_lbd: desc2 must not be null");
    }

    LbdMatchResult result;
    if (n1 == 0 || n2 == 0) return result;

    std::vector<double> dists(n1 * n2, 0.0);
    for (std::size_t i = 0; i < n1; ++i) {
        const double* p1 = desc1 + i * dim;
        for (std::size_t j = 0; j < n2; ++j) {
            const double* p2 = desc2 + j * dim;
            double s = 0.0;
            for (std::size_t k = 0; k < dim; ++k) {
                const double d = p1[k] - p2[k];
                s += d * d;
            }
            dists[i * n2 + j] = std::sqrt(s);
        }
    }

    std::vector<std::size_t> best1_for_2(n2, 0);
    for (std::size_t j = 0; j < n2; ++j) {
        double best_d = std::numeric_limits<double>::infinity();
        std::size_t best_i = 0;
        for (std::size_t i = 0; i < n1; ++i) {
            const double d = dists[i * n2 + j];
            if (d < best_d) {
                best_d = d;
                best_i = i;
            }
        }
        best1_for_2[j] = best_i;
    }

    struct MatchItem {
        std::int64_t i1;
        std::int64_t i2;
        double dist;
    };
    std::vector<MatchItem> items;

    for (std::size_t i = 0; i < n1; ++i) {
        double d1 = std::numeric_limits<double>::infinity();
        double d2 = std::numeric_limits<double>::infinity();
        std::size_t j1 = 0;
        for (std::size_t j = 0; j < n2; ++j) {
            const double d = dists[i * n2 + j];
            if (d < d1) {
                d2 = d1;
                d1 = d;
                j1 = j;
            } else if (d < d2) {
                d2 = d;
            }
        }
        if (!std::isfinite(d1)) continue;
        if (n2 >= 2 && d1 > ratio_thresh * d2) continue;
        if (best1_for_2[j1] != i) continue;
        items.push_back(MatchItem{static_cast<std::int64_t>(i), static_cast<std::int64_t>(j1), d1});
    }

    std::sort(items.begin(), items.end(),
              [](const MatchItem& a, const MatchItem& b) { return a.dist < b.dist; });

    result.matches.reserve(items.size() * 2);
    result.distances.reserve(items.size());
    for (const auto& m : items) {
        result.matches.push_back(m.i1);
        result.matches.push_back(m.i2);
        result.distances.push_back(m.dist);
    }
    return result;
}

// ---------------------------------------------------------------------------
// 4. Phase Congruency (Kovesi 2D Log-Gabor Filterbank)
// ---------------------------------------------------------------------------

PhaseCongruencyResult phase_congruency(
    const double* image,
    std::size_t height,
    std::size_t width,
    const PhaseCongruencyOptions& options) {

    if (!image) {
        throw std::invalid_argument("phase_congruency: image must not be null");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("phase_congruency: image dimensions must be positive");
    }
    if (options.n_scale < 1) {
        throw std::invalid_argument("phase_congruency: n_scale must be >= 1");
    }
    if (options.n_orient < 1) {
        throw std::invalid_argument("phase_congruency: n_orient must be >= 1");
    }
    if (!std::isfinite(options.min_wave_length) || options.min_wave_length <= 0.0) {
        throw std::invalid_argument("phase_congruency: min_wave_length must be positive");
    }
    if (!std::isfinite(options.mult) || options.mult <= 1.0) {
        throw std::invalid_argument("phase_congruency: mult must be > 1.0");
    }
    if (!std::isfinite(options.sigma_onf) || options.sigma_onf <= 0.0 || options.sigma_onf >= 1.0) {
        throw std::invalid_argument("phase_congruency: sigma_onf must be in (0, 1)");
    }
    if (!std::isfinite(options.k) || options.k < 0.0) {
        throw std::invalid_argument("phase_congruency: k must be non-negative");
    }

    const std::size_t hw = height * width;
    PhaseCongruencyResult res;
    res.height = height;
    res.width = width;
    res.pc.assign(hw, 0.0);
    res.orientation.assign(hw, 0.0);
    res.feature_type.assign(hw, 0.0);

    double min_v = image[0], max_v = image[0];
    for (std::size_t i = 1; i < hw; ++i) {
        if (std::isfinite(image[i])) {
            min_v = std::min(min_v, image[i]);
            max_v = std::max(max_v, image[i]);
        }
    }
    if (max_v - min_v <= 1e-15) {
        return res;
    }

    std::vector<std::complex<double>> img_c(hw);
    std::vector<std::complex<double>> img_fft(hw);
    for (std::size_t i = 0; i < hw; ++i) {
        img_c[i] = std::complex<double>(std::isfinite(image[i]) ? image[i] : 0.0, 0.0);
    }
    const std::array<std::size_t, 2> shape{height, width};
    slimcv::fftn_into(img_c.data(), img_fft.data(), shape);

    // Precompute frequency grid (radius, theta, lowpass filter)
    std::vector<double> radius(hw, 0.0);
    std::vector<double> sin_th(hw, 0.0);
    std::vector<double> cos_th(hw, 0.0);
    std::vector<double> lowpass(hw, 1.0);

    const double inv_h = 1.0 / static_cast<double>(height);
    const double inv_w = 1.0 / static_cast<double>(width);
    const std::size_t half_h = (height + 1) / 2;
    const std::size_t half_w = (width + 1) / 2;

    for (std::size_t r = 0; r < height; ++r) {
        const double uy = (r < half_h)
            ? static_cast<double>(r) * inv_h
            : (static_cast<double>(r) - static_cast<double>(height)) * inv_h;
        for (std::size_t c = 0; c < width; ++c) {
            const double ux = (c < half_w)
                ? static_cast<double>(c) * inv_w
                : (static_cast<double>(c) - static_cast<double>(width)) * inv_w;
            const std::size_t idx = r * width + c;
            const double rad = std::hypot(uy, ux);
            radius[idx] = (idx == 0) ? 1.0 : rad;
            const double th = std::atan2(-uy, ux);
            sin_th[idx] = std::sin(th);
            cos_th[idx] = std::cos(th);
            if (idx > 0) {
                const double ratio = rad / 0.45;
                lowpass[idx] = 1.0 / (1.0 + std::pow(ratio, 30.0));
            }
        }
    }

    const double log_sigma = std::log(options.sigma_onf);
    const double denom_rad = 2.0 * log_sigma * log_sigma;
    std::vector<std::vector<double>> log_gabor(static_cast<std::size_t>(options.n_scale),
                                               std::vector<double>(hw, 0.0));
    for (int s = 0; s < options.n_scale; ++s) {
        const double wavelength = options.min_wave_length * std::pow(options.mult, static_cast<double>(s));
        const double fo = 1.0 / wavelength;
        auto& lg = log_gabor[static_cast<std::size_t>(s)];
        for (std::size_t i = 1; i < hw; ++i) {
            const double lratio = std::log(radius[i] / fo);
            lg[i] = std::exp(-(lratio * lratio) / denom_rad) * lowpass[i];
        }
    }

    const double theta_sigma = (kPi / static_cast<double>(options.n_orient)) / 1.2;
    const double denom_ang = 2.0 * theta_sigma * theta_sigma;
    constexpr double kCutOff = 0.5;
    constexpr double kSigmoidG = 10.0;

    std::vector<double> total_energy(hw, 0.0);
    std::vector<double> total_sum_an(hw, 0.0);
    std::vector<double> covx2(hw, 0.0);
    std::vector<double> covy2(hw, 0.0);
    std::vector<double> covxy(hw, 0.0);
    std::vector<double> best_orient_energy(hw, -1.0);
    std::vector<double> best_sum_e(hw, 0.0);
    std::vector<double> best_sum_o(hw, 0.0);

    std::vector<double> spread(hw, 0.0);
    std::vector<std::complex<double>> filt_spec(hw);
    std::vector<std::vector<std::complex<double>>> eo(
        static_cast<std::size_t>(options.n_scale),
        std::vector<std::complex<double>>(hw));

    std::vector<double> sum_e(hw, 0.0);
    std::vector<double> sum_o(hw, 0.0);
    std::vector<double> sum_an(hw, 0.0);
    std::vector<double> max_an(hw, 0.0);
    std::vector<double> a0_buf(hw, 0.0);

    // First pass finds global amplitude scale so eps is scale/contrast-invariant
    double global_max_an = 0.0;
    std::vector<std::vector<double>> pc_per_orient(
        static_cast<std::size_t>(options.n_orient), std::vector<double>(hw, 0.0));
    std::vector<double> energy_o(hw, 0.0);

    for (int o = 0; o < options.n_orient; ++o) {
        const double angl = static_cast<double>(o) * (kPi / static_cast<double>(options.n_orient));
        const double cos_a = std::cos(angl);
        const double sin_a = std::sin(angl);

        for (std::size_t i = 0; i < hw; ++i) {
            const double ds = sin_th[i] * cos_a - cos_th[i] * sin_a;
            const double dc = cos_th[i] * cos_a + sin_th[i] * sin_a;
            const double dtheta = std::abs(std::atan2(ds, dc));
            spread[i] = std::exp(-(dtheta * dtheta) / denom_ang);
        }

        std::fill(sum_e.begin(), sum_e.end(), 0.0);
        std::fill(sum_o.begin(), sum_o.end(), 0.0);
        std::fill(sum_an.begin(), sum_an.end(), 0.0);
        std::fill(max_an.begin(), max_an.end(), 0.0);

        for (int s = 0; s < options.n_scale; ++s) {
            const auto& lg = log_gabor[static_cast<std::size_t>(s)];
            for (std::size_t i = 0; i < hw; ++i) {
                filt_spec[i] = img_fft[i] * (lg[i] * spread[i]);
            }
            slimcv::ifftn_into(filt_spec.data(), eo[static_cast<std::size_t>(s)].data(), shape);
            const auto& eo_s = eo[static_cast<std::size_t>(s)];
            for (std::size_t i = 0; i < hw; ++i) {
                const double re = eo_s[i].real();
                const double im = eo_s[i].imag();
                const double amp = std::hypot(re, im);
                sum_e[i] += re;
                sum_o[i] += im;
                sum_an[i] += amp;
                if (amp > max_an[i]) max_an[i] = amp;
                if (s == 0) a0_buf[i] = amp;
            }
        }

        // Rayleigh median noise estimation on smallest scale
        std::nth_element(a0_buf.begin(), a0_buf.begin() + hw / 2, a0_buf.end());
        const double median_a0 = a0_buf[hw / 2];
        const double tau = median_a0 / std::sqrt(std::log(4.0));
        double sum_tau = 0.0;
        double factor = 1.0;
        for (int s = 0; s < options.n_scale; ++s) {
            sum_tau += tau * factor;
            factor /= options.mult;
        }
        const double est_noise_mean = sum_tau * std::sqrt(kPi * 0.5);
        const double est_noise_sigma = sum_tau * std::sqrt((4.0 - kPi) * 0.5);
        const double noise_T = est_noise_mean + options.k * est_noise_sigma;

        double local_max_an = 0.0;
        for (std::size_t i = 0; i < hw; ++i) {
            if (sum_an[i] > local_max_an) local_max_an = sum_an[i];
        }
        if (local_max_an > global_max_an) global_max_an = local_max_an;
        const double eps = std::max(1e-15, 1e-6 * local_max_an);

        for (std::size_t i = 0; i < hw; ++i) {
            const double x_en = std::hypot(sum_e[i], sum_o[i]) + eps;
            const double mean_e = sum_e[i] / x_en;
            const double mean_o = sum_o[i] / x_en;

            double energy = 0.0;
            for (int s = 0; s < options.n_scale; ++s) {
                const auto& c = eo[static_cast<std::size_t>(s)][i];
                const double re = c.real();
                const double im = c.imag();
                energy += (re * mean_e + im * mean_o) - std::abs(re * mean_o - im * mean_e);
            }
            energy = std::max(energy - noise_T, 0.0);

            double weight = 1.0;
            if (options.n_scale > 1) {
                const double width_val =
                    (sum_an[i] / (max_an[i] + eps) - 1.0) / static_cast<double>(options.n_scale - 1);
                weight = 1.0 / (1.0 + std::exp(kSigmoidG * (kCutOff - width_val)));
            }

            const double w_energy = weight * energy;
            const double pc_o = std::clamp(w_energy / (sum_an[i] + eps), 0.0, 1.0);
            pc_per_orient[static_cast<std::size_t>(o)][i] = pc_o;
            total_energy[i] += w_energy;
            total_sum_an[i] += sum_an[i];

            const double pcx = pc_o * cos_a;
            const double pcy = pc_o * sin_a;
            covx2[i] += pcx * pcx;
            covy2[i] += pcy * pcy;
            covxy[i] += pcx * pcy;

            if (w_energy > best_orient_energy[i]) {
                best_orient_energy[i] = w_energy;
                best_sum_e[i] = sum_e[i];
                best_sum_o[i] = sum_o[i];
            }
            energy_o[i] = w_energy;
        }
    }

    const double eps_global = std::max(1e-15, 1e-6 * global_max_an);
    for (std::size_t i = 0; i < hw; ++i) {
        const double pc = std::clamp(total_energy[i] / (total_sum_an[i] + eps_global), 0.0, 1.0);
        res.pc[i] = pc;
        if (pc > 1e-12) {
            double ang = 0.5 * std::atan2(2.0 * covxy[i], covx2[i] - covy2[i]);
            if (ang < 0.0) ang += kPi;
            if (ang >= kPi) ang -= kPi;
            res.orientation[i] = ang;
            res.feature_type[i] = std::atan2(best_sum_e[i], std::abs(best_sum_o[i]));
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// 5. Generalized Hough Transform (Ballard R-table)
// ---------------------------------------------------------------------------

namespace {

struct EdgePoint {
    double y;
    double x;
    int bin;
    bool isotropic;
};

std::vector<EdgePoint> extract_edge_points(
    const double* edge_map,
    std::size_t height,
    std::size_t width,
    int n_bins) {

    const std::size_t hw = height * width;
    double max_val = 0.0;
    for (std::size_t i = 0; i < hw; ++i) {
        if (std::isfinite(edge_map[i]) && edge_map[i] > max_val) {
            max_val = edge_map[i];
        }
    }
    if (max_val <= 0.0) return {};

    const double thresh = 0.25 * max_val;
    std::vector<std::uint8_t> mask(hw, 0);
    for (std::size_t i = 0; i < hw; ++i) {
        if (std::isfinite(edge_map[i]) && edge_map[i] > thresh) {
            mask[i] = 1;
        }
    }

    std::vector<EdgePoint> pts;
    const int h_i = static_cast<int>(height);
    const int w_i = static_cast<int>(width);

    for (int y = 0; y < h_i; ++y) {
        for (int x = 0; x < w_i; ++x) {
            if (!mask[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)]) continue;

            // Local 5x5 covariance of edge points gives tangent/normal even for 1-px thin edges
            double sum_w = 0.0, mean_dy = 0.0, mean_dx = 0.0;
            const int y0 = std::max(0, y - 2);
            const int y1 = std::min(h_i - 1, y + 2);
            const int x0 = std::max(0, x - 2);
            const int x1 = std::min(w_i - 1, x + 2);

            for (int ny = y0; ny <= y1; ++ny) {
                for (int nx = x0; nx <= x1; ++nx) {
                    if (mask[static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx)]) {
                        const double dy = static_cast<double>(ny - y);
                        const double dx = static_cast<double>(nx - x);
                        const double val = edge_map[static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx)];
                        sum_w += val;
                        mean_dy += val * dy;
                        mean_dx += val * dx;
                    }
                }
            }
            mean_dy /= sum_w;
            mean_dx /= sum_w;

            double cxx = 0.0, cyy = 0.0, cxy = 0.0;
            for (int ny = y0; ny <= y1; ++ny) {
                for (int nx = x0; nx <= x1; ++nx) {
                    if (mask[static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx)]) {
                        const double dy = static_cast<double>(ny - y) - mean_dy;
                        const double dx = static_cast<double>(nx - x) - mean_dx;
                        const double val = edge_map[static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx)];
                        cyy += val * dy * dy;
                        cxx += val * dx * dx;
                        cxy += val * dy * dx;
                    }
                }
            }

            const double trace = cyy + cxx;
            const double diff = cyy - cxx;
            const double eig_gap = std::hypot(diff, 2.0 * cxy);
            if (trace <= 1e-12 || eig_gap <= 0.1 * trace) {
                pts.push_back(EdgePoint{static_cast<double>(y), static_cast<double>(x), 0, true});
            } else {
                // Tangent direction in [0, pi)
                double phi = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
                if (phi < 0.0) phi += kPi;
                if (phi >= kPi) phi -= kPi;
                int bin = static_cast<int>(std::floor(phi * static_cast<double>(n_bins) / kPi));
                if (bin >= n_bins) bin = n_bins - 1;
                if (bin < 0) bin = 0;
                pts.push_back(EdgePoint{static_cast<double>(y), static_cast<double>(x), bin, false});
            }
        }
    }
    return pts;
}

} // namespace

GeneralizedHoughResult hough_generalized(
    const double* image_edges,
    std::size_t height,
    std::size_t width,
    const double* template_edges,
    std::size_t t_height,
    std::size_t t_width,
    const GeneralizedHoughOptions& options) {

    if (!image_edges || !template_edges) {
        throw std::invalid_argument("hough_generalized: image_edges and template_edges must not be null");
    }
    if (height == 0 || width == 0 || t_height == 0 || t_width == 0) {
        throw std::invalid_argument("hough_generalized: dimensions must be positive");
    }
    if (!std::isfinite(options.angle_step) || options.angle_step <= 0.0) {
        throw std::invalid_argument("hough_generalized: angle_step must be positive");
    }
    if (!std::isfinite(options.scale_min) || !std::isfinite(options.scale_max) ||
        !std::isfinite(options.scale_step) || options.scale_min <= 0.0 ||
        options.scale_max < options.scale_min || options.scale_step <= 0.0) {
        throw std::invalid_argument("hough_generalized: invalid scale range");
    }
    if (!std::isfinite(options.threshold) || options.threshold <= 0.0 || options.threshold > 1.0) {
        throw std::invalid_argument("hough_generalized: threshold must be in (0, 1]");
    }

    constexpr int kBins = 36; // 5 deg per bin over [0, 180)
    const auto tpl_pts = extract_edge_points(template_edges, t_height, t_width, kBins);
    const auto img_pts = extract_edge_points(image_edges, height, width, kBins);

    GeneralizedHoughResult result;
    if (tpl_pts.empty() || img_pts.empty()) {
        return result;
    }

    const double cy_t = 0.5 * static_cast<double>(t_height - 1);
    const double cx_t = 0.5 * static_cast<double>(t_width - 1);

    struct RTableEntry {
        double dy;
        double dx;
    };
    std::vector<std::vector<RTableEntry>> r_table(kBins);
    std::vector<RTableEntry> iso_entries;
    for (const auto& tp : tpl_pts) {
        const RTableEntry e{tp.y - cy_t, tp.x - cx_t};
        if (tp.isotropic) {
            iso_entries.push_back(e);
        } else {
            r_table[static_cast<std::size_t>(tp.bin)].push_back(e);
        }
    }

    // Also pre-group image points by orientation bin
    std::vector<std::vector<std::pair<double, double>>> img_by_bin(kBins);
    std::vector<std::pair<double, double>> img_iso;
    for (const auto& ip : img_pts) {
        if (ip.isotropic) {
            img_iso.emplace_back(ip.y, ip.x);
        } else {
            img_by_bin[static_cast<std::size_t>(ip.bin)].emplace_back(ip.y, ip.x);
        }
    }

    const double inv_tpl_count = 1.0 / static_cast<double>(tpl_pts.size());
    const std::size_t hw = height * width;
    std::vector<double> acc(hw, 0.0);

    struct Cand {
        double y;
        double x;
        double scale;
        double angle;
        double score;
    };
    std::vector<Cand> cands;

    std::vector<double> angles;
    for (double a = 0.0; a < 360.0 - 1e-9; a += options.angle_step) {
        angles.push_back(a);
    }
    if (angles.empty()) angles.push_back(0.0);

    std::vector<double> scales;
    for (double s = options.scale_min; s <= options.scale_max + 1e-9; s += options.scale_step) {
        scales.push_back(s);
    }
    if (scales.empty()) scales.push_back(options.scale_min);

    const int h_i = static_cast<int>(height);
    const int w_i = static_cast<int>(width);

    for (double scale : scales) {
        for (double ang_deg : angles) {
            std::fill(acc.begin(), acc.end(), 0.0);
            const double rad = ang_deg * (kPi / 180.0);
            const double ca = std::cos(rad);
            const double sa = std::sin(rad);

            // Offset in bin index corresponding to `rad` mod pi
            double rad_mod = std::fmod(rad, kPi);
            if (rad_mod < 0.0) rad_mod += kPi;
            const int bin_shift = static_cast<int>(std::llround(rad_mod * static_cast<double>(kBins) / kPi));

            auto splat_vote = [&](double cy_v, double cx_v) {
                const int y0 = static_cast<int>(std::floor(cy_v));
                const int x0 = static_cast<int>(std::floor(cx_v));
                for (int dy = 0; dy <= 1; ++dy) {
                    const int yy = y0 + dy;
                    if (yy < 0 || yy >= h_i) continue;
                    for (int dx = 0; dx <= 1; ++dx) {
                        const int xx = x0 + dx;
                        if (xx < 0 || xx >= w_i) continue;
                        acc[static_cast<std::size_t>(yy) * width + static_cast<std::size_t>(xx)] += 1.0;
                    }
                }
            };

            for (int tb = 0; tb < kBins; ++tb) {
                const auto& entries = r_table[static_cast<std::size_t>(tb)];
                if (entries.empty()) continue;

                const int ib_center = (tb + bin_shift) % kBins;
                // Check center bin and +-1 adjacent bin for orientation discretization tolerance
                for (int db = -1; db <= 1; ++db) {
                    const int ib = (ib_center + db + kBins) % kBins;
                    const auto& pts_b = img_by_bin[static_cast<std::size_t>(ib)];
                    if (pts_b.empty()) continue;

                    for (const auto& e : entries) {
                        // Rotate vector (dy, dx) by angle rad (standard CCW in (x, y)):
                        // dx' = dx * cos - dy * sin, dy' = dx * sin + dy * cos
                        const double rdx = scale * (e.dx * ca - e.dy * sa);
                        const double rdy = scale * (e.dx * sa + e.dy * ca);
                        for (const auto& ip : pts_b) {
                            splat_vote(ip.first - rdy, ip.second - rdx);
                        }
                    }
                }
            }

            if (!iso_entries.empty() && !img_iso.empty()) {
                for (const auto& e : iso_entries) {
                    const double rdx = scale * (e.dx * ca - e.dy * sa);
                    const double rdy = scale * (e.dx * sa + e.dy * ca);
                    for (const auto& ip : img_iso) {
                        splat_vote(ip.first - rdy, ip.second - rdx);
                    }
                }
            }

            const double min_votes = options.threshold * static_cast<double>(tpl_pts.size());
            for (int y = 0; y < h_i; ++y) {
                for (int x = 0; x < w_i; ++x) {
                    const double v = acc[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)];
                    if (v < min_votes) continue;

                    // 3x3 local maximum check in (y, x)
                    bool is_max = true;
                    for (int ny = std::max(0, y - 1); ny <= std::min(h_i - 1, y + 1) && is_max; ++ny) {
                        for (int nx = std::max(0, x - 1); nx <= std::min(w_i - 1, x + 1); ++nx) {
                            if (ny == y && nx == x) continue;
                            if (acc[static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx)] > v) {
                                is_max = false;
                                break;
                            }
                        }
                    }
                    if (!is_max) continue;

                    const double score = std::min(1.0, v * inv_tpl_count);
                    cands.push_back(Cand{
                        static_cast<double>(y), static_cast<double>(x), scale, ang_deg, score});
                }
            }
        }
    }

    // Sort descending by score and apply spatial NMS
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.scale < b.scale;
    });

    const double base_diag = std::hypot(static_cast<double>(t_height), static_cast<double>(t_width));
    std::vector<Cand> kept;
    for (const auto& c : cands) {
        const double r_nms = std::max(4.0, 0.35 * base_diag * c.scale);
        bool suppressed = false;
        for (const auto& k : kept) {
            if (std::hypot(c.y - k.y, c.x - k.x) < r_nms) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(c);
        }
    }

    result.detections.reserve(kept.size() * 4);
    result.scores.reserve(kept.size());
    for (const auto& k : kept) {
        result.detections.push_back(k.y);
        result.detections.push_back(k.x);
        result.detections.push_back(k.scale);
        result.detections.push_back(k.angle);
        result.scores.push_back(k.score);
    }
    return result;
}

} // namespace slimcv
