#include <slimcv/akaze.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kSigma0 = 1.6;
constexpr int kMldbTotalPairs = 162;  // C(4,2) + C(9,2) + C(16,2) = 6 + 36 + 120

inline int clamp_index(int i, int n) noexcept {
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

inline int reflect_index(int i, int n) noexcept {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

std::vector<float> gaussian_blur_f32(
    const float* src, int rows, int cols, double sigma) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    std::vector<float> out(src, src + n);
    if (sigma <= 0.0 || rows == 0 || cols == 0) {
        return out;
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.5 * sigma)));
    std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1));
    double wsum = 0.0;
    const double inv_2var = -0.5 / (sigma * sigma);
    for (int k = -radius; k <= radius; ++k) {
        const double w = std::exp(inv_2var * static_cast<double>(k * k));
        kernel[static_cast<std::size_t>(k + radius)] = static_cast<float>(w);
        wsum += w;
    }
    const float inv_sum = static_cast<float>(1.0 / wsum);
    for (float& w : kernel) {
        w *= inv_sum;
    }

    std::vector<float> tmp(n);
    for (int r = 0; r < rows; ++r) {
        const float* srow = src + static_cast<std::size_t>(r) * cols;
        float* drow = tmp.data() + static_cast<std::size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                acc += kernel[static_cast<std::size_t>(k + radius)]
                    * srow[reflect_index(c + k, cols)];
            }
            drow[c] = acc;
        }
    }
    for (int r = 0; r < rows; ++r) {
        float* drow = out.data() + static_cast<std::size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int rr = reflect_index(r + k, rows);
                acc += kernel[static_cast<std::size_t>(k + radius)]
                    * tmp[static_cast<std::size_t>(rr) * cols + c];
            }
            drow[c] = acc;
        }
    }
    return out;
}

void scharr_gradients(
    const float* src, int rows, int cols, int step,
    std::vector<float>& lx, std::vector<float>& ly) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    lx.resize(n);
    ly.resize(n);
    const float inv_norm = 1.0f / (32.0f * static_cast<float>(step));

    for (int r = 0; r < rows; ++r) {
        const int rm = clamp_index(r - step, rows);
        const int rp = clamp_index(r + step, rows);
        const float* row_m = src + static_cast<std::size_t>(rm) * cols;
        const float* row_0 = src + static_cast<std::size_t>(r) * cols;
        const float* row_p = src + static_cast<std::size_t>(rp) * cols;
        float* dx_row = lx.data() + static_cast<std::size_t>(r) * cols;
        float* dy_row = ly.data() + static_cast<std::size_t>(r) * cols;

        for (int c = 0; c < cols; ++c) {
            const int cm = clamp_index(c - step, cols);
            const int cp = clamp_index(c + step, cols);
            const float gx =
                3.0f * (row_m[cp] - row_m[cm]) +
                10.0f * (row_0[cp] - row_0[cm]) +
                3.0f * (row_p[cp] - row_p[cm]);
            const float gy =
                3.0f * (row_p[cm] - row_m[cm]) +
                10.0f * (row_p[c] - row_m[c]) +
                3.0f * (row_p[cp] - row_m[cp]);
            dx_row[c] = gx * inv_norm;
            dy_row[c] = gy * inv_norm;
        }
    }
}

float compute_contrast_k(const float* lx, const float* ly, int rows, int cols) {
    constexpr int kBins = 300;
    std::array<std::size_t, kBins> hist{};
    float gmax = 0.0f;

    const int r0 = (rows > 2) ? 1 : 0;
    const int r1 = (rows > 2) ? (rows - 1) : rows;
    const int c0 = (cols > 2) ? 1 : 0;
    const int c1 = (cols > 2) ? (cols - 1) : cols;

    for (int r = r0; r < r1; ++r) {
        for (int c = c0; c < c1; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            const float mag = std::sqrt(lx[idx] * lx[idx] + ly[idx] * ly[idx]);
            if (mag > gmax) gmax = mag;
        }
    }
    if (gmax <= 1e-6f) {
        return 1e-5f;
    }

    std::size_t total = 0;
    const float scale = static_cast<float>(kBins) / gmax;
    for (int r = r0; r < r1; ++r) {
        for (int c = c0; c < c1; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            const float mag = std::sqrt(lx[idx] * lx[idx] + ly[idx] * ly[idx]);
            if (mag > 0.0f) {
                const int bin = std::min(kBins - 1, static_cast<int>(mag * scale));
                ++hist[static_cast<std::size_t>(bin)];
                ++total;
            }
        }
    }
    if (total == 0) {
        return 1e-5f;
    }

    const std::size_t target = static_cast<std::size_t>(0.70 * static_cast<double>(total));
    std::size_t accum = 0;
    int chosen = kBins - 1;
    for (int b = 0; b < kBins; ++b) {
        accum += hist[static_cast<std::size_t>(b)];
        if (accum >= target) {
            chosen = b;
            break;
        }
    }
    return std::max(1e-5f, gmax * (static_cast<float>(chosen) + 0.5f) / static_cast<float>(kBins));
}

void compute_diffusivity(
    const float* lx, const float* ly, std::size_t count,
    float k, AkazeDiffusivity kind, std::vector<float>& flow) {
    flow.resize(count);
    const float inv_k2 = 1.0f / (k * k);
    for (std::size_t i = 0; i < count; ++i) {
        const float g2 = lx[i] * lx[i] + ly[i] * ly[i];
        const float s = g2 * inv_k2;
        float c = 1.0f;
        switch (kind) {
            case AkazeDiffusivity::pm_g1:
                c = std::exp(-s);
                break;
            case AkazeDiffusivity::pm_g2:
                c = 1.0f / (1.0f + s);
                break;
            case AkazeDiffusivity::weickert: {
                if (s > 1e-3f) {
                    const float s2 = s * s;
                    const float s4 = s2 * s2;
                    c = 1.0f - std::exp(-3.315f / s4);
                } else {
                    c = 1.0f;
                }
                break;
            }
            case AkazeDiffusivity::charbonnier:
                c = 1.0f / std::sqrt(1.0f + s);
                break;
        }
        flow[i] = c;
    }
}

std::vector<float> fed_tau_by_process_time(double total_time) {
    std::vector<float> taus;
    if (total_time <= 0.0) {
        return taus;
    }
    constexpr double tau_max = 0.25;
    const int n = std::max(
        1, static_cast<int>(std::ceil(-0.5 + 0.5 * std::sqrt(1.0 + 12.0 * total_time / tau_max))));
    std::vector<double> raw(static_cast<std::size_t>(n));
    double sum_tau = 0.0;
    const double denom = static_cast<double>(4 * n + 2);
    for (int j = 0; j < n; ++j) {
        const double c = std::cos(kPi * static_cast<double>(2 * j + 1) / denom);
        const double tj = tau_max / (2.0 * c * c);
        raw[static_cast<std::size_t>(j)] = tj;
        sum_tau += tj;
    }
    const double scale = total_time / sum_tau;
    for (double& v : raw) {
        v *= scale;
    }
    // Alternating large/small (Leja-like) ordering for numerical stability.
    taus.reserve(static_cast<std::size_t>(n));
    int lo = 0;
    int hi = n - 1;
    while (lo <= hi) {
        taus.push_back(static_cast<float>(raw[static_cast<std::size_t>(hi--)]));
        if (lo <= hi) {
            taus.push_back(static_cast<float>(raw[static_cast<std::size_t>(lo++)]));
        }
    }
    return taus;
}

void nld_step_scalar(
    const float* lt, const float* flow, float* lstep, int rows, int cols, float tau) {
    for (int r = 0; r < rows; ++r) {
        const int rm = (r > 0) ? (r - 1) : 0;
        const int rp = (r + 1 < rows) ? (r + 1) : (rows - 1);
        const float* lt_m = lt + static_cast<std::size_t>(rm) * cols;
        const float* lt_0 = lt + static_cast<std::size_t>(r) * cols;
        const float* lt_p = lt + static_cast<std::size_t>(rp) * cols;
        const float* fl_m = flow + static_cast<std::size_t>(rm) * cols;
        const float* fl_0 = flow + static_cast<std::size_t>(r) * cols;
        const float* fl_p = flow + static_cast<std::size_t>(rp) * cols;
        float* dst = lstep + static_cast<std::size_t>(r) * cols;

        for (int c = 0; c < cols; ++c) {
            const int cm = (c > 0) ? (c - 1) : 0;
            const int cp = (c + 1 < cols) ? (c + 1) : (cols - 1);
            const float fc = fl_0[c];
            const float lc = lt_0[c];
            const float div =
                0.5f * ((fl_m[c] + fc) * (lt_m[c] - lc) +
                        (fl_p[c] + fc) * (lt_p[c] - lc) +
                        (fl_0[cm] + fc) * (lt_0[cm] - lc) +
                        (fl_0[cp] + fc) * (lt_0[cp] - lc));
            dst[c] = lc + tau * div;
        }
    }
}

std::vector<float> downsample_2x(const float* src, int rows, int cols, int& out_rows, int& out_cols) {
    out_rows = rows / 2;
    out_cols = cols / 2;
    std::vector<float> dst(static_cast<std::size_t>(out_rows) * out_cols);
    for (int r = 0; r < out_rows; ++r) {
        const float* r0 = src + static_cast<std::size_t>(2 * r) * cols;
        const float* r1 = src + static_cast<std::size_t>(2 * r + 1) * cols;
        float* out = dst.data() + static_cast<std::size_t>(r) * out_cols;
        for (int c = 0; c < out_cols; ++c) {
            const int c2 = 2 * c;
            out[c] = 0.25f * (r0[c2] + r0[c2 + 1] + r1[c2] + r1[c2 + 1]);
        }
    }
    return dst;
}

struct ScaleLevel {
    int octave = 0;
    int sublevel = 0;
    int rows = 0;
    int cols = 0;
    double sigma_local = 0.0;
    double sigma_global = 0.0;
    int step = 1;
    std::vector<float> lt;
    std::vector<float> lx;
    std::vector<float> ly;
    std::vector<float> det;
};

void compute_doh_response(ScaleLevel& lvl) {
    const int rows = lvl.rows;
    const int cols = lvl.cols;
    const int h = std::max(1, static_cast<int>(std::lround(lvl.sigma_local)));
    lvl.step = h;
    scharr_gradients(lvl.lt.data(), rows, cols, h, lvl.lx, lvl.ly);

    std::vector<float> lxx, lxy, lyx, lyy;
    scharr_gradients(lvl.lx.data(), rows, cols, h, lxx, lxy);
    scharr_gradients(lvl.ly.data(), rows, cols, h, lyx, lyy);

    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    lvl.det.resize(n);
    const float s4 = static_cast<float>(
        lvl.sigma_local * lvl.sigma_local * lvl.sigma_local * lvl.sigma_local);
    for (std::size_t i = 0; i < n; ++i) {
        const float cross = 0.5f * (lxy[i] + lyx[i]);
        lvl.det[i] = s4 * (lxx[i] * lyy[i] - cross * cross);
    }
}

inline float sample_bilinear(const float* img, int rows, int cols, double y, double x) noexcept {
    const double yc = std::clamp(y, 0.0, static_cast<double>(rows - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(cols - 1));
    const int y0 = static_cast<int>(std::floor(yc));
    const int x0 = static_cast<int>(std::floor(xc));
    const int y1 = std::min(y0 + 1, rows - 1);
    const int x1 = std::min(x0 + 1, cols - 1);
    const float fy = static_cast<float>(yc - y0);
    const float fx = static_cast<float>(xc - x0);
    const float v00 = img[static_cast<std::size_t>(y0) * cols + x0];
    const float v01 = img[static_cast<std::size_t>(y0) * cols + x1];
    const float v10 = img[static_cast<std::size_t>(y1) * cols + x0];
    const float v11 = img[static_cast<std::size_t>(y1) * cols + x1];
    const float top = v00 + fx * (v01 - v00);
    const float bot = v10 + fx * (v11 - v10);
    return top + fy * (bot - top);
}

double compute_main_orientation(
    const ScaleLevel& lvl, double ry, double rx) noexcept {
    constexpr int kBins = 60;
    std::array<double, kBins> sum_x{};
    std::array<double, kBins> sum_y{};

    const double s = lvl.sigma_local;
    const double inv_2var = -0.5 / ((2.5 * s) * (2.5 * s));
    const int radius = 6;
    for (int iy = -radius; iy <= radius; ++iy) {
        for (int ix = -radius; ix <= radius; ++ix) {
            const int r2 = iy * iy + ix * ix;
            if (r2 > radius * radius) continue;
            const double dy = static_cast<double>(iy) * s;
            const double dx = static_cast<double>(ix) * s;
            const double sy = ry + dy;
            const double sx = rx + dx;
            if (sy < 0.0 || sy >= lvl.rows || sx < 0.0 || sx >= lvl.cols) continue;
            const double gx = sample_bilinear(lvl.lx.data(), lvl.rows, lvl.cols, sy, sx);
            const double gy = sample_bilinear(lvl.ly.data(), lvl.rows, lvl.cols, sy, sx);
            const double w = std::exp(inv_2var * (dx * dx + dy * dy));
            const double wx = w * gx;
            const double wy = w * gy;
            double ang = std::atan2(wy, wx);
            if (ang < 0.0) ang += 2.0 * kPi;
            const int bin = std::clamp(
                static_cast<int>(ang * (static_cast<double>(kBins) / (2.0 * kPi))), 0, kBins - 1);
            sum_x[static_cast<std::size_t>(bin)] += wx;
            sum_y[static_cast<std::size_t>(bin)] += wy;
        }
    }

    // Sliding 60-degree window (10 bins out of 60).
    constexpr int kWin = kBins / 6;
    double best_norm2 = -1.0;
    double best_x = 1.0;
    double best_y = 0.0;
    for (int start = 0; start < kBins; ++start) {
        double ax = 0.0;
        double ay = 0.0;
        for (int j = 0; j < kWin; ++j) {
            const int b = (start + j) % kBins;
            ax += sum_x[static_cast<std::size_t>(b)];
            ay += sum_y[static_cast<std::size_t>(b)];
        }
        const double n2 = ax * ax + ay * ay;
        if (n2 > best_norm2) {
            best_norm2 = n2;
            best_x = ax;
            best_y = ay;
        }
    }
    if (best_norm2 <= 0.0) {
        return 0.0;
    }
    return std::atan2(best_y, best_x);
}

struct MldbBitSpec {
    std::uint8_t grid_idx;
    std::uint8_t cell_a;
    std::uint8_t cell_b;
    std::uint8_t channel;
};

std::vector<MldbBitSpec> build_mldb_bit_table(int descriptor_size, int channels) {
    std::vector<MldbBitSpec> all_bits;
    all_bits.reserve(static_cast<std::size_t>(kMldbTotalPairs * channels));
    constexpr int kGrids[3] = {2, 3, 4};
    for (int gi = 0; gi < 3; ++gi) {
        const int ncells = kGrids[gi] * kGrids[gi];
        for (int a = 0; a < ncells; ++a) {
            for (int b = a + 1; b < ncells; ++b) {
                for (int ch = 0; ch < channels; ++ch) {
                    all_bits.push_back({
                        static_cast<std::uint8_t>(gi),
                        static_cast<std::uint8_t>(a),
                        static_cast<std::uint8_t>(b),
                        static_cast<std::uint8_t>(ch)});
                }
            }
        }
    }
    if (descriptor_size == 0 || static_cast<std::size_t>(descriptor_size) == all_bits.size()) {
        return all_bits;
    }
    // Deterministic strided selection across all grids/channels.
    std::vector<MldbBitSpec> selected;
    selected.reserve(static_cast<std::size_t>(descriptor_size));
    const std::size_t total = all_bits.size();
    std::vector<std::uint8_t> used(total, 0);
    std::size_t pos = 0;
    const std::size_t step = std::max<std::size_t>(1, total / static_cast<std::size_t>(descriptor_size));
    for (int i = 0; i < descriptor_size; ++i) {
        while (used[pos]) {
            pos = (pos + 1) % total;
        }
        used[pos] = 1;
        selected.push_back(all_bits[pos]);
        pos = (pos + step) % total;
    }
    return selected;
}

void compute_mldb_descriptor(
    const ScaleLevel& lvl, double ry, double rx, double angle,
    int channels, const std::vector<MldbBitSpec>& bit_table, std::uint8_t* out_bytes) {
    const double co = std::cos(angle);
    const double si = std::sin(angle);
    const double patch_radius = 10.0 * lvl.sigma_local;
    const double patch_size = 2.0 * patch_radius;

    // Maximum cells = 16 (for 4x4 grid).
    std::array<std::array<float, 3>, 16> grid_means[3]{};
    constexpr int kGrids[3] = {2, 3, 4};

    for (int gi = 0; gi < 3; ++gi) {
        const int g = kGrids[gi];
        const double cell_size = patch_size / static_cast<double>(g);
        const int sub = (g == 4) ? 2 : 3;
        const float inv_samples = 1.0f / static_cast<float>(sub * sub);

        for (int cy = 0; cy < g; ++cy) {
            for (int cx = 0; cx < g; ++cx) {
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                float sum2 = 0.0f;
                for (int sy_i = 0; sy_i < sub; ++sy_i) {
                    const double ly_off = -patch_radius
                        + (static_cast<double>(cy) + (static_cast<double>(sy_i) + 0.5) / sub) * cell_size;
                    for (int sx_i = 0; sx_i < sub; ++sx_i) {
                        const double lx_off = -patch_radius
                            + (static_cast<double>(cx) + (static_cast<double>(sx_i) + 0.5) / sub) * cell_size;
                        const double py = ry + (lx_off * si + ly_off * co);
                        const double px = rx + (lx_off * co - ly_off * si);

                        if (channels == 1) {
                            sum0 += sample_bilinear(lvl.lt.data(), lvl.rows, lvl.cols, py, px);
                        } else {
                            const float gx = sample_bilinear(lvl.lx.data(), lvl.rows, lvl.cols, py, px);
                            const float gy = sample_bilinear(lvl.ly.data(), lvl.rows, lvl.cols, py, px);
                            const float rx_grad = static_cast<float>(gx * co + gy * si);
                            const float ry_grad = static_cast<float>(-gx * si + gy * co);
                            if (channels == 3) {
                                sum0 += sample_bilinear(lvl.lt.data(), lvl.rows, lvl.cols, py, px);
                                sum1 += rx_grad;
                                sum2 += ry_grad;
                            } else {
                                sum0 += rx_grad;
                                sum1 += ry_grad;
                            }
                        }
                    }
                }
                const int cell_idx = cy * g + cx;
                grid_means[gi][static_cast<std::size_t>(cell_idx)][0] = sum0 * inv_samples;
                grid_means[gi][static_cast<std::size_t>(cell_idx)][1] = sum1 * inv_samples;
                grid_means[gi][static_cast<std::size_t>(cell_idx)][2] = sum2 * inv_samples;
            }
        }
    }

    const std::size_t nbytes = (bit_table.size() + 7) / 8;
    std::fill_n(out_bytes, nbytes, std::uint8_t{0});
    for (std::size_t bit_idx = 0; bit_idx < bit_table.size(); ++bit_idx) {
        const auto& spec = bit_table[bit_idx];
        const float va = grid_means[spec.grid_idx][spec.cell_a][spec.channel];
        const float vb = grid_means[spec.grid_idx][spec.cell_b][spec.channel];
        if (va > vb) {
            out_bytes[bit_idx >> 3] |= static_cast<std::uint8_t>(1u << (bit_idx & 7u));
        }
    }
}

}  // namespace

AkazeResult akaze_detect_and_compute(
    const void* image, std::size_t rows, std::size_t cols, PixelType type,
    const AkazeOptions& options) {
    if (!std::isfinite(options.threshold) || options.threshold < 0.0) {
        throw std::invalid_argument("AKAZE threshold must be finite and non-negative");
    }
    if (options.n_octaves < 1 || options.n_octaves > 16) {
        throw std::invalid_argument("AKAZE n_octaves must be between 1 and 16");
    }
    if (options.n_sublevels < 1 || options.n_sublevels > 16) {
        throw std::invalid_argument("AKAZE n_sublevels must be between 1 and 16");
    }
    if (options.descriptor_channels < 1 || options.descriptor_channels > 3) {
        throw std::invalid_argument("AKAZE descriptor_channels must be 1, 2, or 3");
    }
    const int max_bits = kMldbTotalPairs * options.descriptor_channels;
    if (options.descriptor_size < 0 || options.descriptor_size > max_bits) {
        throw std::invalid_argument("AKAZE descriptor_size out of valid range");
    }
    if (rows == 0 || cols == 0) {
        AkazeResult empty;
        const std::size_t bits = options.descriptor_size == 0
            ? static_cast<std::size_t>(max_bits)
            : static_cast<std::size_t>(options.descriptor_size);
        empty.descriptor_bytes = (bits + 7) / 8;
        return empty;
    }
    if (!image) {
        throw std::invalid_argument("AKAZE image pointer must not be null");
    }

    const std::size_t n = rows * cols;
    std::vector<float> input(n);
    convert_into(image, input.data(), n, type, PixelType::float32);
    if (type == PixelType::float32 || type == PixelType::float64) {
        for (float v : input) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("AKAZE requires a finite image");
            }
        }
    }

    const std::vector<MldbBitSpec> bit_table =
        build_mldb_bit_table(options.descriptor_size, options.descriptor_channels);
    const std::size_t desc_bytes = (bit_table.size() + 7) / 8;

    if (rows < 5 || cols < 5) {
        AkazeResult empty;
        empty.descriptor_bytes = desc_bytes;
        return empty;
    }

    // Build nonlinear scale space via O(sqrt(T)) Fast Explicit Diffusion (FED).
    std::vector<ScaleLevel> levels;
    levels.reserve(static_cast<std::size_t>(options.n_octaves) * options.n_sublevels);

    int cur_rows = static_cast<int>(rows);
    int cur_cols = static_cast<int>(cols);
    std::vector<float> octave_img = gaussian_blur_f32(input.data(), cur_rows, cur_cols, kSigma0);

    for (int o = 0; o < options.n_octaves; ++o) {
        if (o > 0 && (cur_rows < 8 || cur_cols < 8)) {
            break;
        }
        const double octave_scale = std::pow(2.0, static_cast<double>(o));
        std::vector<float> lt = octave_img;
        std::vector<float> lstep(lt.size());
        double t_prev = 0.5 * kSigma0 * kSigma0;

        for (int s = 0; s < options.n_sublevels; ++s) {
            const double sigma_local = kSigma0 * std::pow(
                2.0, static_cast<double>(s) / static_cast<double>(options.n_sublevels));
            const double t_curr = 0.5 * sigma_local * sigma_local;
            const double dt = t_curr - t_prev;
            t_prev = t_curr;

            if (dt > 0.0) {
                std::vector<float> smooth = gaussian_blur_f32(lt.data(), cur_rows, cur_cols, 1.0);
                std::vector<float> lx, ly, flow;
                scharr_gradients(smooth.data(), cur_rows, cur_cols, 1, lx, ly);
                const float k = compute_contrast_k(lx.data(), ly.data(), cur_rows, cur_cols);
                compute_diffusivity(lx.data(), ly.data(), lt.size(), k, options.diffusivity, flow);

                const std::vector<float> taus = fed_tau_by_process_time(dt);
                for (float tau : taus) {
                    nld_step_scalar(lt.data(), flow.data(), lstep.data(), cur_rows, cur_cols, tau);
                    std::swap(lt, lstep);
                }
            }

            ScaleLevel lvl;
            lvl.octave = o;
            lvl.sublevel = s;
            lvl.rows = cur_rows;
            lvl.cols = cur_cols;
            lvl.sigma_local = sigma_local;
            lvl.sigma_global = sigma_local * octave_scale;
            lvl.lt = lt;
            compute_doh_response(lvl);
            levels.push_back(std::move(lvl));
        }

        if (o + 1 < options.n_octaves) {
            if (cur_rows / 2 < 8 || cur_cols / 2 < 8) {
                break;
            }
            // Evolve to start of next octave (2 * kSigma0) before 2x downsampling.
            const double sigma_next = 2.0 * kSigma0;
            const double dt_next = 0.5 * sigma_next * sigma_next - t_prev;
            if (dt_next > 0.0) {
                std::vector<float> smooth = gaussian_blur_f32(lt.data(), cur_rows, cur_cols, 1.0);
                std::vector<float> lx, ly, flow;
                scharr_gradients(smooth.data(), cur_rows, cur_cols, 1, lx, ly);
                const float k = compute_contrast_k(lx.data(), ly.data(), cur_rows, cur_cols);
                compute_diffusivity(lx.data(), ly.data(), lt.size(), k, options.diffusivity, flow);
                const std::vector<float> taus = fed_tau_by_process_time(dt_next);
                for (float tau : taus) {
                    nld_step_scalar(lt.data(), flow.data(), lstep.data(), cur_rows, cur_cols, tau);
                    std::swap(lt, lstep);
                }
            }
            int next_rows = 0;
            int next_cols = 0;
            octave_img = downsample_2x(lt.data(), cur_rows, cur_cols, next_rows, next_cols);
            cur_rows = next_rows;
            cur_cols = next_cols;
        }
    }

    // Multiscale extrema detection + 2D quadratic subpixel refinement.
    struct RawKeypoint {
        double row;
        double col;
        double scale;
        double angle;
        double response;
        std::size_t level_idx;
        double local_row;
        double local_col;
    };
    std::vector<RawKeypoint> kps;

    const float thresh_f = static_cast<float>(options.threshold);
    for (std::size_t li = 0; li < levels.size(); ++li) {
        const ScaleLevel& lvl = levels[li];
        const int h = lvl.rows;
        const int w = lvl.cols;
        const int border = std::max(2, lvl.step);
        if (h <= 2 * border || w <= 2 * border) {
            continue;
        }

        const float* det = lvl.det.data();
        for (int r = border; r < h - border; ++r) {
            for (int c = border; c < w - border; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * w + c;
                const float val = det[idx];
                if (val <= thresh_f) continue;

                // 3x3 spatial local maximum (tie-break in raster order).
                const float* prev = det + idx - w;
                const float* curr = det + idx;
                const float* next = det + idx + w;
                if (!(val > prev[-1] && val > prev[0] && val > prev[1] &&
                      val > curr[-1] && val >= curr[1] &&
                      val >= next[-1] && val >= next[0] && val >= next[1])) {
                    continue;
                }

                // Cross-scale extrema check against neighbor scale levels.
                auto beats_neighbor_level = [&](std::size_t ni) -> bool {
                    const ScaleLevel& n_lvl = levels[ni];
                    const double ratio = std::pow(2.0, lvl.octave - n_lvl.octave);
                    const int nr = static_cast<int>(std::lround(r * ratio));
                    const int nc = static_cast<int>(std::lround(c * ratio));
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int rr = nr + dr;
                        if (rr < 0 || rr >= n_lvl.rows) continue;
                        for (int dc = -1; dc <= 1; ++dc) {
                            const int cc = nc + dc;
                            if (cc < 0 || cc >= n_lvl.cols) continue;
                            const float nval = n_lvl.det[static_cast<std::size_t>(rr) * n_lvl.cols + cc];
                            if (ni < li ? (nval >= val) : (nval > val)) {
                                return false;
                            }
                        }
                    }
                    return true;
                };

                if (li > 0 && !beats_neighbor_level(li - 1)) continue;
                if (li + 1 < levels.size() && !beats_neighbor_level(li + 1)) continue;

                // 2D quadratic Taylor refinement of DoH response.
                const double gr = 0.5 * (next[0] - prev[0]);
                const double gc = 0.5 * (curr[1] - curr[-1]);
                const double hrr = next[0] - 2.0 * val + prev[0];
                const double hcc = curr[1] - 2.0 * val + curr[-1];
                const double hrc = 0.25 * (next[1] - next[-1] - prev[1] + prev[-1]);
                const double hdet = hrr * hcc - hrc * hrc;

                double dr = 0.0;
                double dc = 0.0;
                double refined_val = static_cast<double>(val);
                if (hrr < 0.0 && hdet > 1e-12) {
                    const double cand_dr = -(hcc * gr - hrc * gc) / hdet;
                    const double cand_dc = -(-hrc * gr + hrr * gc) / hdet;
                    if (std::abs(cand_dr) < 1.0 && std::abs(cand_dc) < 1.0) {
                        dr = cand_dr;
                        dc = cand_dc;
                        refined_val = static_cast<double>(val)
                            + 0.5 * (gr * dr + gc * dc);
                    }
                }

                const double ry = static_cast<double>(r) + dr;
                const double rx = static_cast<double>(c) + dc;
                const double oct_scale = std::pow(2.0, static_cast<double>(lvl.octave));
                const double img_y = ry * oct_scale;
                const double img_x = rx * oct_scale;
                if (img_y < 0.0 || img_y >= static_cast<double>(rows) ||
                    img_x < 0.0 || img_x >= static_cast<double>(cols)) {
                    continue;
                }

                const double angle = compute_main_orientation(lvl, ry, rx);
                kps.push_back({
                    img_y, img_x, lvl.sigma_global, angle, refined_val, li, ry, rx});
            }
        }
    }

    // Sort by response descending, then row, col, scale for deterministic order.
    std::sort(kps.begin(), kps.end(), [](const RawKeypoint& a, const RawKeypoint& b) {
        if (a.response != b.response) return a.response > b.response;
        if (a.row != b.row) return a.row < b.row;
        if (a.col != b.col) return a.col < b.col;
        return a.scale < b.scale;
    });

    AkazeResult result;
    result.count = kps.size();
    result.descriptor_bytes = desc_bytes;
    result.keypoints.resize(result.count * 2);
    result.scales.resize(result.count);
    result.angles.resize(result.count);
    result.responses.resize(result.count);
    result.descriptors.resize(result.count * desc_bytes);

    for (std::size_t i = 0; i < result.count; ++i) {
        const RawKeypoint& kp = kps[i];
        result.keypoints[2 * i] = kp.row;
        result.keypoints[2 * i + 1] = kp.col;
        result.scales[i] = kp.scale;
        result.angles[i] = kp.angle;
        result.responses[i] = kp.response;
        compute_mldb_descriptor(
            levels[kp.level_idx], kp.local_row, kp.local_col, kp.angle,
            options.descriptor_channels, bit_table,
            result.descriptors.data() + i * desc_bytes);
    }

    return result;
}

}  // namespace slimcv
