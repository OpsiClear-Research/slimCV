#include "slimcv/tracking.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
void mog2_process_c1_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows);

void mog2_process_c3_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows);

void knn_count_matches_c1_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    const float* samples,
    std::size_t n_samples,
    float dist2_threshold,
    std::int32_t* out_counts);

void knn_count_matches_c3_avx2(
    const float* row_in,
    std::size_t n_pixels,
    std::size_t stride_N,
    std::size_t pixel_offset,
    const float* samples,
    std::size_t n_samples,
    float dist2_threshold,
    std::int32_t* out_counts);
} // namespace slimcv::simd
#endif

namespace slimcv::tracking {
namespace {

constexpr std::size_t kMaxModes = 5;
constexpr float kVarInit = 15.0f;
constexpr float kVarMin = 4.0f;
constexpr float kVarMax = 75.0f;
constexpr float kBgRatio = 0.9f;
constexpr float kCt = 0.05f;
constexpr float kTau = 0.5f;

inline std::uint32_t xorshift32(std::uint64_t a, std::uint64_t b) noexcept {
    std::uint32_t x = static_cast<std::uint32_t>(a * 0x9E3779B1u + b * 0x85EBCA77u + 0xC2B2AE3Du);
    if (x == 0) x = 0x27D4EB2Du;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

inline std::uint8_t clamp_u8(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return static_cast<std::uint8_t>(std::lround(v));
}

template <typename T>
inline void load_row_f32(const T* src, std::size_t count, float* dst) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

inline void mog2_scalar_pixel_any(
    const float* pix,
    std::size_t C,
    std::size_t stride_N,
    std::size_t idx,
    float* weights,
    float* vars,
    float* means,
    std::uint8_t* nmodes,
    std::uint8_t* out_mask,
    float alpha,
    float var_threshold,
    bool detect_shadows,
    std::vector<float>& m_local) {
    std::size_t m = static_cast<std::size_t>(nmodes[idx]);
    if (m == 0) {
        if (alpha > 0.0f) {
            weights[idx] = 1.0f;
            vars[idx] = kVarInit;
            for (std::size_t c = 0; c < C; ++c) {
                means[c * stride_N + idx] = pix[c];
            }
            for (std::size_t k = 1; k < kMaxModes; ++k) {
                weights[k * stride_N + idx] = 0.0f;
                vars[k * stride_N + idx] = kVarInit;
                for (std::size_t c = 0; c < C; ++c) {
                    means[(k * C + c) * stride_N + idx] = 0.0f;
                }
            }
            nmodes[idx] = 1;
        }
        out_mask[idx] = 0;
        return;
    }

    int matched = -1;
    bool is_bg = false;
    float cum_w = 0.0f;
    float w_local[kMaxModes];
    float v_local[kMaxModes];
    m_local.resize(kMaxModes * C);

    for (std::size_t k = 0; k < m; ++k) {
        w_local[k] = weights[k * stride_N + idx];
        v_local[k] = vars[k * stride_N + idx];
        float d2 = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            const float mu = means[(k * C + c) * stride_N + idx];
            m_local[k * C + c] = mu;
            const float diff = pix[c] - mu;
            d2 += diff * diff;
        }
        if (matched < 0 && d2 < var_threshold * v_local[k]) {
            matched = static_cast<int>(k);
            if (cum_w < kBgRatio) {
                is_bg = true;
            }
        }
        cum_w += w_local[k];
    }

    std::uint8_t label = is_bg ? 0u : 255u;
    if (!is_bg && detect_shadows) {
        float x_norm2 = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            x_norm2 += pix[c] * pix[c];
        }
        float bg_w = 0.0f;
        for (std::size_t k = 0; k < m && bg_w < kBgRatio; ++k) {
            float mu_norm2 = 0.0f;
            float dot = 0.0f;
            for (std::size_t c = 0; c < C; ++c) {
                const float mu = m_local[k * C + c];
                mu_norm2 += mu * mu;
                dot += pix[c] * mu;
            }
            if (mu_norm2 > 1e-6f) {
                const float a = dot / mu_norm2;
                if (a >= kTau && a <= 1.0f) {
                    const float d_chrom2 = std::max(0.0f, x_norm2 - a * dot);
                    if (d_chrom2 < var_threshold * v_local[k]) {
                        label = 127u;
                        break;
                    }
                }
            }
            bg_w += w_local[k];
        }
    }
    out_mask[idx] = label;

    if (alpha <= 0.0f) {
        return;
    }

    const float one_minus_alpha = 1.0f - alpha;
    const float prune_bias = alpha * kCt;

    if (matched >= 0) {
        const std::size_t mk = static_cast<std::size_t>(matched);
        float d2_match = 0.0f;
        for (std::size_t c = 0; c < C; ++c) {
            const float diff = pix[c] - m_local[mk * C + c];
            d2_match += diff * diff;
        }
        for (std::size_t k = 0; k < m; ++k) {
            if (k == mk) {
                w_local[k] = one_minus_alpha * w_local[k] + alpha - prune_bias;
            } else {
                w_local[k] = one_minus_alpha * w_local[k] - prune_bias;
            }
        }
        const float w_safe = std::max(w_local[mk], 1e-4f);
        const float rho = std::clamp(alpha / w_safe, alpha, 1.0f);
        for (std::size_t c = 0; c < C; ++c) {
            m_local[mk * C + c] += rho * (pix[c] - m_local[mk * C + c]);
        }
        v_local[mk] = std::clamp(v_local[mk] + rho * (d2_match - v_local[mk]), kVarMin, kVarMax);
    } else {
        for (std::size_t k = 0; k < m; ++k) {
            w_local[k] = one_minus_alpha * w_local[k] - prune_bias;
        }
        const std::size_t slot = (m < kMaxModes) ? m++ : (kMaxModes - 1);
        w_local[slot] = alpha;
        v_local[slot] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[slot * C + c] = pix[c];
        }
    }

    std::size_t keep = 0;
    float w_sum = 0.0f;
    for (std::size_t k = 0; k < m; ++k) {
        if (w_local[k] > 0.0f) {
            if (keep != k) {
                w_local[keep] = w_local[k];
                v_local[keep] = v_local[k];
                for (std::size_t c = 0; c < C; ++c) {
                    m_local[keep * C + c] = m_local[k * C + c];
                }
            }
            w_sum += w_local[keep];
            ++keep;
        }
    }
    if (keep == 0) {
        keep = 1;
        w_local[0] = 1.0f;
        v_local[0] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[c] = pix[c];
        }
    } else {
        const float inv_sum = 1.0f / w_sum;
        for (std::size_t k = 0; k < keep; ++k) {
            w_local[k] *= inv_sum;
        }
    }

    std::vector<float> mk_buf(C);
    for (std::size_t k = 1; k < keep; ++k) {
        const float wk = w_local[k];
        const float vk = v_local[k];
        for (std::size_t c = 0; c < C; ++c) {
            mk_buf[c] = m_local[k * C + c];
        }
        std::size_t j = k;
        while (j > 0 && w_local[j - 1] < wk) {
            w_local[j] = w_local[j - 1];
            v_local[j] = v_local[j - 1];
            for (std::size_t c = 0; c < C; ++c) {
                m_local[j * C + c] = m_local[(j - 1) * C + c];
            }
            --j;
        }
        w_local[j] = wk;
        v_local[j] = vk;
        for (std::size_t c = 0; c < C; ++c) {
            m_local[j * C + c] = mk_buf[c];
        }
    }

    nmodes[idx] = static_cast<std::uint8_t>(keep);
    for (std::size_t k = 0; k < keep; ++k) {
        weights[k * stride_N + idx] = w_local[k];
        vars[k * stride_N + idx] = v_local[k];
        for (std::size_t c = 0; c < C; ++c) {
            means[(k * C + c) * stride_N + idx] = m_local[k * C + c];
        }
    }
    for (std::size_t k = keep; k < kMaxModes; ++k) {
        weights[k * stride_N + idx] = 0.0f;
        vars[k * stride_N + idx] = kVarInit;
        for (std::size_t c = 0; c < C; ++c) {
            means[(k * C + c) * stride_N + idx] = 0.0f;
        }
    }
}

void validate_apply_args(
    const void* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::uint8_t* out_mask,
    double learning_rate) {
    if (!image || !out_mask) {
        throw std::invalid_argument("image and out_mask must not be null");
    }
    if (height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("image height, width, and channels must be positive");
    }
    if (std::isnan(learning_rate) || learning_rate > 1.0) {
        throw std::invalid_argument("learning_rate must be <= 1.0 (or < 0 for automatic)");
    }
}

} // namespace

// ---------------- BackgroundSubtractorMOG2 ----------------

BackgroundSubtractorMOG2::BackgroundSubtractorMOG2(int history, double var_threshold, bool detect_shadows)
    : history_(history),
      var_threshold_(var_threshold),
      detect_shadows_(detect_shadows) {
    if (history_ < 1) {
        throw std::invalid_argument("history must be >= 1");
    }
    if (!std::isfinite(var_threshold_) || var_threshold_ <= 0.0) {
        throw std::invalid_argument("var_threshold must be positive and finite");
    }
}

void BackgroundSubtractorMOG2::ensure_initialized(std::size_t height, std::size_t width, std::size_t channels) {
    if (!initialized_) {
        height_ = height;
        width_ = width;
        channels_ = channels;
        const std::size_t n = height * width;
        weights_.assign(kMaxModes * n, 0.0f);
        vars_.assign(kMaxModes * n, kVarInit);
        means_.assign(kMaxModes * channels * n, 0.0f);
        nmodes_.assign(n, 0);
        initialized_ = true;
    } else if (height != height_ || width != width_ || channels != channels_) {
        throw std::invalid_argument("input image shape/channels do not match initialized frame size");
    }
}

template <typename T>
static void mog2_apply_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::uint8_t* out_mask,
    double learning_rate,
    int history,
    double var_threshold,
    bool detect_shadows,
    std::size_t& nframes,
    std::vector<float>& weights,
    std::vector<float>& vars,
    std::vector<float>& means,
    std::vector<std::uint8_t>& nmodes) {
    ++nframes;
    const float alpha = (learning_rate < 0.0)
        ? (1.0f / static_cast<float>(std::min<std::size_t>(nframes, static_cast<std::size_t>(history))))
        : static_cast<float>(learning_rate);
    const float var_thr = static_cast<float>(var_threshold);
    const std::size_t N = height * width;

    const bool use_avx2 = slimcv::has_avx2() && (channels == 1 || channels == 3);
    const int workers = slimcv::detail::active_workers(N * channels * 4);

    slimcv::detail::partition(height, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        std::vector<float> row_f32(width * channels);
        std::vector<float> m_scratch;
        for (std::size_t r = r_begin; r < r_end; ++r) {
            const std::size_t pix_off = r * width;
            load_row_f32(image + pix_off * channels, width * channels, row_f32.data());
#ifdef SLIMCV_AVX2
            if (use_avx2 && channels == 1) {
                slimcv::simd::mog2_process_c1_avx2(
                    row_f32.data(), width, N, pix_off,
                    weights.data(), vars.data(), means.data(), nmodes.data(), out_mask,
                    alpha, var_thr, detect_shadows);
                continue;
            }
            if (use_avx2 && channels == 3) {
                slimcv::simd::mog2_process_c3_avx2(
                    row_f32.data(), width, N, pix_off,
                    weights.data(), vars.data(), means.data(), nmodes.data(), out_mask,
                    alpha, var_thr, detect_shadows);
                continue;
            }
#else
            (void)use_avx2;
#endif
            for (std::size_t c = 0; c < width; ++c) {
                mog2_scalar_pixel_any(
                    row_f32.data() + c * channels, channels, N, pix_off + c,
                    weights.data(), vars.data(), means.data(), nmodes.data(), out_mask,
                    alpha, var_thr, detect_shadows, m_scratch);
            }
        }
    });
}

void BackgroundSubtractorMOG2::apply(
    const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    mog2_apply_impl(image, height, width, channels, out_mask, learning_rate,
                    history_, var_threshold_, detect_shadows_, nframes_,
                    weights_, vars_, means_, nmodes_);
}

void BackgroundSubtractorMOG2::apply(
    const float* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    mog2_apply_impl(image, height, width, channels, out_mask, learning_rate,
                    history_, var_threshold_, detect_shadows_, nframes_,
                    weights_, vars_, means_, nmodes_);
}

void BackgroundSubtractorMOG2::apply(
    const double* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    mog2_apply_impl(image, height, width, channels, out_mask, learning_rate,
                    history_, var_threshold_, detect_shadows_, nframes_,
                    weights_, vars_, means_, nmodes_);
}

void BackgroundSubtractorMOG2::get_background_image(std::uint8_t* out_bg) const {
    if (!initialized_) {
        throw std::runtime_error("BackgroundSubtractorMOG2 has not processed any frames yet");
    }
    if (!out_bg) {
        throw std::invalid_argument("out_bg must not be null");
    }
    const std::size_t N = height_ * width_;
    std::vector<float> acc(channels_, 0.0f);
    for (std::size_t p = 0; p < N; ++p) {
        const std::size_t m = static_cast<std::size_t>(nmodes_[p]);
        if (m == 0) {
            for (std::size_t c = 0; c < channels_; ++c) {
                out_bg[p * channels_ + c] = 0;
            }
            continue;
        }
        std::fill(acc.begin(), acc.end(), 0.0f);
        float sum_w = 0.0f;
        for (std::size_t k = 0; k < m; ++k) {
            const float wk = weights_[k * N + p];
            for (std::size_t c = 0; c < channels_; ++c) {
                acc[c] += wk * means_[(k * channels_ + c) * N + p];
            }
            sum_w += wk;
            if (sum_w >= kBgRatio) {
                break;
            }
        }
        const float inv_w = (sum_w > 1e-6f) ? (1.0f / sum_w) : 0.0f;
        for (std::size_t c = 0; c < channels_; ++c) {
            out_bg[p * channels_ + c] = clamp_u8(acc[c] * inv_w);
        }
    }
}

// ---------------- BackgroundSubtractorKNN ----------------

BackgroundSubtractorKNN::BackgroundSubtractorKNN(
    int history,
    double dist2_threshold,
    bool detect_shadows,
    int n_samples,
    int knn_samples)
    : history_(history),
      dist2_threshold_(dist2_threshold),
      detect_shadows_(detect_shadows),
      n_samples_(n_samples),
      knn_samples_(knn_samples) {
    if (history_ < 1) {
        throw std::invalid_argument("history must be >= 1");
    }
    if (!std::isfinite(dist2_threshold_) || dist2_threshold_ <= 0.0) {
        throw std::invalid_argument("dist2_threshold must be positive and finite");
    }
    if (n_samples_ < 1 || n_samples_ > 255) {
        throw std::invalid_argument("n_samples must be in [1, 255]");
    }
    if (knn_samples_ < 1 || knn_samples_ > n_samples_) {
        throw std::invalid_argument("knn_samples must be in [1, n_samples]");
    }
}

void BackgroundSubtractorKNN::ensure_initialized(std::size_t height, std::size_t width, std::size_t channels) {
    if (!initialized_) {
        height_ = height;
        width_ = width;
        channels_ = channels;
        const std::size_t N = height * width;
        const std::size_t S = static_cast<std::size_t>(n_samples_);
        samples_.assign(S * channels * N, 0.0f);
        is_bg_.assign(S * N, 0);
        sample_count_.assign(N, 0);
        next_slot_.assign(N, 0);
        initialized_ = true;
    } else if (height != height_ || width != width_ || channels != channels_) {
        throw std::invalid_argument("input image shape/channels do not match initialized frame size");
    }
}

template <typename T>
static void knn_apply_impl(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::uint8_t* out_mask,
    double learning_rate,
    int history,
    double dist2_threshold,
    bool detect_shadows,
    int n_samples,
    int knn_samples,
    std::size_t& nframes,
    std::vector<float>& samples,
    std::vector<std::uint8_t>& is_bg_flags,
    std::vector<std::uint8_t>& sample_count,
    std::vector<std::uint8_t>& next_slot) {
    ++nframes;
    const float alpha = (learning_rate < 0.0)
        ? (1.0f / static_cast<float>(std::min<std::size_t>(nframes, static_cast<std::size_t>(history))))
        : static_cast<float>(learning_rate);
    const float dist2_thr = static_cast<float>(dist2_threshold);
    const std::size_t N = height * width;
    const std::size_t S = static_cast<std::size_t>(n_samples);

    const float p_rep_bg = std::min(1.0f, alpha * static_cast<float>(n_samples));
    const float p_rep_fg = (alpha >= 0.5f) ? p_rep_bg : (0.25f * p_rep_bg);

    const bool use_avx2 = slimcv::has_avx2() && (channels == 1 || channels == 3);
    const int workers = slimcv::detail::active_workers(N * S * channels);

    slimcv::detail::partition(height, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        std::vector<float> row_f32(width * channels);
        std::vector<std::int32_t> row_counts(width, 0);

        for (std::size_t r = r_begin; r < r_end; ++r) {
            const std::size_t pix_off = r * width;
            load_row_f32(image + pix_off * channels, width * channels, row_f32.data());

            bool row_all_full = true;
            for (std::size_t c = 0; c < width; ++c) {
                if (sample_count[pix_off + c] < S) {
                    row_all_full = false;
                    break;
                }
            }

            if (row_all_full) {
#ifdef SLIMCV_AVX2
                if (use_avx2 && channels == 1) {
                    slimcv::simd::knn_count_matches_c1_avx2(
                        row_f32.data(), width, N, pix_off,
                        samples.data(), S, dist2_thr, row_counts.data());
                } else if (use_avx2 && channels == 3) {
                    slimcv::simd::knn_count_matches_c3_avx2(
                        row_f32.data(), width, N, pix_off,
                        samples.data(), S, dist2_thr, row_counts.data());
                } else
#else
                (void)use_avx2;
#endif
                {
                    for (std::size_t col = 0; col < width; ++col) {
                        const std::size_t idx = pix_off + col;
                        const float* px = row_f32.data() + col * channels;
                        std::int32_t cnt = 0;
                        for (std::size_t s = 0; s < S; ++s) {
                            float d2 = 0.0f;
                            for (std::size_t ch = 0; ch < channels; ++ch) {
                                const float diff = px[ch] - samples[(s * channels + ch) * N + idx];
                                d2 += diff * diff;
                            }
                            if (d2 < dist2_thr) {
                                ++cnt;
                            }
                        }
                        row_counts[col] = cnt;
                    }
                }
            }

            for (std::size_t col = 0; col < width; ++col) {
                const std::size_t idx = pix_off + col;
                const float* px = row_f32.data() + col * channels;
                const std::size_t sc = static_cast<std::size_t>(sample_count[idx]);

                if (sc == 0) {
                    if (alpha > 0.0f) {
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            samples[ch * N + idx] = px[ch];
                        }
                        is_bg_flags[idx] = 1;
                        sample_count[idx] = 1;
                        next_slot[idx] = static_cast<std::uint8_t>(1 % S);
                    }
                    out_mask[idx] = 0;
                    continue;
                }

                std::int32_t cnt = 0;
                if (row_all_full) {
                    cnt = row_counts[col];
                } else {
                    for (std::size_t s = 0; s < sc; ++s) {
                        float d2 = 0.0f;
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            const float diff = px[ch] - samples[(s * channels + ch) * N + idx];
                            d2 += diff * diff;
                        }
                        if (d2 < dist2_thr) {
                            ++cnt;
                        }
                    }
                }

                const int effective_k = std::min(knn_samples, static_cast<int>(sc));
                const bool matched_bg = (cnt >= effective_k);
                std::uint8_t label = matched_bg ? 0u : 255u;

                if (!matched_bg && detect_shadows) {
                    float x_norm2 = 0.0f;
                    for (std::size_t ch = 0; ch < channels; ++ch) {
                        x_norm2 += px[ch] * px[ch];
                    }
                    int shadow_cnt = 0;
                    for (std::size_t s = 0; s < sc; ++s) {
                        float s_norm2 = 0.0f;
                        float dot = 0.0f;
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            const float sv = samples[(s * channels + ch) * N + idx];
                            s_norm2 += sv * sv;
                            dot += px[ch] * sv;
                        }
                        if (s_norm2 > 1e-6f) {
                            const float a = dot / s_norm2;
                            if (a >= kTau && a <= 1.0f) {
                                const float d_chrom2 = std::max(0.0f, x_norm2 - a * dot);
                                if (d_chrom2 < dist2_thr) {
                                    ++shadow_cnt;
                                    if (shadow_cnt >= effective_k) {
                                        label = 127u;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                out_mask[idx] = label;

                if (alpha <= 0.0f) {
                    continue;
                }

                if (sc < S) {
                    for (std::size_t ch = 0; ch < channels; ++ch) {
                        samples[(sc * channels + ch) * N + idx] = px[ch];
                    }
                    is_bg_flags[sc * N + idx] = matched_bg ? 1u : 0u;
                    sample_count[idx] = static_cast<std::uint8_t>(sc + 1);
                    next_slot[idx] = static_cast<std::uint8_t>((sc + 1) % S);
                } else {
                    const float prob = matched_bg ? p_rep_bg : p_rep_fg;
                    const std::uint32_t rv = xorshift32(nframes, idx);
                    const float u = static_cast<float>(rv & 0x00FFFFFFu) * (1.0f / 16777216.0f);
                    if (prob >= 1.0f || u < prob) {
                        const std::size_t slot = static_cast<std::size_t>(rv % static_cast<std::uint32_t>(S));
                        for (std::size_t ch = 0; ch < channels; ++ch) {
                            samples[(slot * channels + ch) * N + idx] = px[ch];
                        }
                        is_bg_flags[slot * N + idx] = matched_bg ? 1u : 0u;
                    }
                }
            }
        }
    });
}

void BackgroundSubtractorKNN::apply(
    const std::uint8_t* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    knn_apply_impl(image, height, width, channels, out_mask, learning_rate,
                   history_, dist2_threshold_, detect_shadows_, n_samples_, knn_samples_,
                   nframes_, samples_, is_bg_, sample_count_, next_slot_);
}

void BackgroundSubtractorKNN::apply(
    const float* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    knn_apply_impl(image, height, width, channels, out_mask, learning_rate,
                   history_, dist2_threshold_, detect_shadows_, n_samples_, knn_samples_,
                   nframes_, samples_, is_bg_, sample_count_, next_slot_);
}

void BackgroundSubtractorKNN::apply(
    const double* image, std::size_t height, std::size_t width, std::size_t channels,
    std::uint8_t* out_mask, double learning_rate) {
    validate_apply_args(image, height, width, channels, out_mask, learning_rate);
    ensure_initialized(height, width, channels);
    knn_apply_impl(image, height, width, channels, out_mask, learning_rate,
                   history_, dist2_threshold_, detect_shadows_, n_samples_, knn_samples_,
                   nframes_, samples_, is_bg_, sample_count_, next_slot_);
}

void BackgroundSubtractorKNN::get_background_image(std::uint8_t* out_bg) const {
    if (!initialized_) {
        throw std::runtime_error("BackgroundSubtractorKNN has not processed any frames yet");
    }
    if (!out_bg) {
        throw std::invalid_argument("out_bg must not be null");
    }
    const std::size_t N = height_ * width_;
    std::vector<float> acc(channels_, 0.0f);
    for (std::size_t p = 0; p < N; ++p) {
        const std::size_t sc = static_cast<std::size_t>(sample_count_[p]);
        if (sc == 0) {
            for (std::size_t ch = 0; ch < channels_; ++ch) {
                out_bg[p * channels_ + ch] = 0;
            }
            continue;
        }
        std::fill(acc.begin(), acc.end(), 0.0f);
        std::size_t bg_cnt = 0;
        for (std::size_t s = 0; s < sc; ++s) {
            if (is_bg_[s * N + p] != 0) {
                for (std::size_t ch = 0; ch < channels_; ++ch) {
                    acc[ch] += samples_[(s * channels_ + ch) * N + p];
                }
                ++bg_cnt;
            }
        }
        if (bg_cnt == 0) {
            for (std::size_t s = 0; s < sc; ++s) {
                for (std::size_t ch = 0; ch < channels_; ++ch) {
                    acc[ch] += samples_[(s * channels_ + ch) * N + p];
                }
            }
            bg_cnt = sc;
        }
        const float inv = 1.0f / static_cast<float>(bg_cnt);
        for (std::size_t ch = 0; ch < channels_; ++ch) {
            out_bg[p * channels_ + ch] = clamp_u8(acc[ch] * inv);
        }
    }
}

} // namespace slimcv::tracking
