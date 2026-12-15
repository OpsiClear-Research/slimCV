#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slimcv {

/// Supported wavelet families for DWT, IDWT, wavedec, waverec, SWT, and wavelet denoising.
enum class WaveletKind {
    haar,
    db1 = haar,
    db2, db3, db4, db5, db6, db7, db8, db9, db10,
    sym2, sym3, sym4, sym5, sym6, sym7, sym8,
    coif1, coif2, coif3, coif4, coif5,
    bior53,  ///< CDF 5/3 ("bior2.2", "bior5.3", "cdf53")
    rbio53,  ///< Reverse CDF 5/3 ("rbio2.2", "rbio5.3")
    bior97,  ///< CDF 9/7 ("bior4.4", "bior9.7", "cdf97")
    rbio97   ///< Reverse CDF 9/7 ("rbio4.4", "rbio9.7")
};

/// Signal extension modes for wavelet transforms.
enum class WaveletMode {
    symmetric,     ///< Half-sample symmetric: d c b a | a b c d | d c b a
    reflect,       ///< Whole-sample symmetric: d c b | a b c d | c b a
    zero,          ///< Zero padding: 0 0 | a b c d | 0 0
    constant,      ///< Edge replication: a a | a b c d | d d
    periodic,      ///< Circular wrap: c d | a b c d | a b
    periodization  ///< Compact ceil(n / 2) circular wrap
};

/// Parse a wavelet name (e.g. "haar", "db1".."db10", "sym2".."sym8", "coif1".."coif5",
/// "bior2.2"/"bior5.3", "bior4.4"/"bior9.7", "rbio*"). Throws std::invalid_argument on unknown names.
WaveletKind parse_wavelet(std::string_view name);

/// Parse a boundary extension mode ("symmetric", "reflect", "zero", "constant", "edge",
/// "periodic", "periodization"). Throws std::invalid_argument on unknown modes.
WaveletMode parse_wavelet_mode(std::string_view mode);

/// True for Sweldens lifting wavelets (CDF 5/3 and CDF 9/7, forward and reverse).
bool wavelet_is_lifting(WaveletKind kind) noexcept;

/// True for integer lossless CDF 5/3 lifting wavelets ("bior2.2"/"bior5.3"/"rbio2.2"/"rbio5.3").
bool wavelet_supports_integer(WaveletKind kind) noexcept;

/// True for orthogonal wavelets (Haar/db/sym/coif).
bool wavelet_is_orthogonal(WaveletKind kind) noexcept;

/// Effective filter length (2 for Haar, 2*N for dbN/symN, 6*N for coifN, 5 for CDF 5/3, 9 for CDF 9/7).
std::size_t wavelet_filter_length(WaveletKind kind) noexcept;

/// Return analysis lowpass/highpass taps for orthogonal FIR wavelets (empty for pure lifting wavelets).
std::span<const double> wavelet_dec_lo(WaveletKind kind) noexcept;
std::span<const double> wavelet_dec_hi(WaveletKind kind) noexcept;

/// Return (lo_len, hi_len) along a 1D axis of length n.
std::pair<std::size_t, std::size_t> dwt_axis_lengths(
    std::size_t n, WaveletKind kind, WaveletMode mode) noexcept;

/// Return reconstructed length along a 1D axis from (lo_len, hi_len).
std::size_t idwt_axis_length(
    std::size_t lo_len, std::size_t hi_len, WaveletKind kind, WaveletMode mode) noexcept;

/// Maximum useful decomposition level for a 1D axis of length n.
std::size_t dwt_max_level(std::size_t n, WaveletKind kind) noexcept;

/// Maximum useful decomposition level across the selected transform axes.
std::size_t dwt_max_level(
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind) noexcept;

/// 1D forward DWT (contiguous float/double). Output buffers must have size (lo_len, hi_len).
void dwt_1d(const float* in, float* lo, float* hi, std::size_t n,
            WaveletKind kind, WaveletMode mode = WaveletMode::symmetric);
void dwt_1d(const double* in, double* lo, double* hi, std::size_t n,
            WaveletKind kind, WaveletMode mode = WaveletMode::symmetric);

/// 1D inverse DWT (contiguous float/double). out must have size out_len (typically idwt_axis_length).
void idwt_1d(const float* lo, const float* hi, float* out,
             std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
             WaveletKind kind, WaveletMode mode = WaveletMode::symmetric);
void idwt_1d(const double* lo, const double* hi, double* out,
             std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
             WaveletKind kind, WaveletMode mode = WaveletMode::symmetric);

/// Exact integer CDF 5/3 (bior5.3 / bior2.2 / rbio5.3 / rbio2.2) 1D lifting transforms.
void dwt_1d_cdf53_i16(const std::int16_t* in, std::int32_t* lo, std::int32_t* hi,
                      std::size_t n, WaveletKind kind = WaveletKind::bior53,
                      WaveletMode mode = WaveletMode::symmetric);
void idwt_1d_cdf53_i16(const std::int32_t* lo, const std::int32_t* hi, std::int16_t* out,
                       std::size_t lo_len, std::size_t hi_len,
                       WaveletKind kind = WaveletKind::bior53,
                       WaveletMode mode = WaveletMode::symmetric);
void dwt_1d_cdf53_i32(const std::int32_t* in, std::int32_t* lo, std::int32_t* hi,
                      std::size_t n, WaveletKind kind = WaveletKind::bior53,
                      WaveletMode mode = WaveletMode::symmetric);
void idwt_1d_cdf53_i32(const std::int32_t* lo, const std::int32_t* hi, std::int32_t* out,
                       std::size_t lo_len, std::size_t hi_len,
                       WaveletKind kind = WaveletKind::bior53,
                       WaveletMode mode = WaveletMode::symmetric);

/// A single wavelet subband in ND decomposition.
template <class T>
struct WaveletSubband {
    std::string key;                 ///< Subband label using 'a' (approx) and 'd' (detail) per transformed axis
    std::vector<std::size_t> shape;  ///< Full tensor shape of this subband
    std::vector<T> data;             ///< Row-major C-contiguous payload
};

/// Multi-level ND wavelet decomposition: approx at coarsest scale, details[0..level-1] coarse to fine.
template <class T>
struct WaveletDecomposition {
    std::vector<std::size_t> approx_shape;
    std::vector<T> approx;
    std::vector<std::vector<WaveletSubband<T>>> details;
};

/// Single-level ND DWT across `axes`. Returns 2^len(axes) subbands ordered lexicographically ("aa..a" .. "dd..d").
template <class T>
std::vector<WaveletSubband<T>> dwt_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode = WaveletMode::symmetric);

/// Single-level ND integer CDF 5/3 DWT (int16 or int32 input -> int32 lossless subbands).
std::vector<WaveletSubband<std::int32_t>> dwt_nd_cdf53_i16(
    const std::int16_t* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind = WaveletKind::bior53,
    WaveletMode mode = WaveletMode::symmetric);

std::vector<WaveletSubband<std::int32_t>> dwt_nd_cdf53_i32(
    const std::int32_t* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind = WaveletKind::bior53,
    WaveletMode mode = WaveletMode::symmetric);

/// Single-level ND IDWT from subbands (order independent, keyed by 'a'/'d' strings).
template <class T>
std::vector<T> idwt_nd(
    std::span<const WaveletSubband<T>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape);

/// Single-level ND integer CDF 5/3 IDWT (int32 subbands -> int16 or int32 output).
std::vector<std::int16_t> idwt_nd_cdf53_i16(
    std::span<const WaveletSubband<std::int32_t>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape);

std::vector<std::int32_t> idwt_nd_cdf53_i32(
    std::span<const WaveletSubband<std::int32_t>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape);

/// Multi-level ND wavedec (level < 0 selects dwt_max_level).
template <class T>
WaveletDecomposition<T> wavedec_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    int level = -1,
    WaveletMode mode = WaveletMode::symmetric);

/// Multi-level ND waverec matching wavedec_nd.
template <class T>
std::vector<T> waverec_nd(
    const WaveletDecomposition<T>& decomp,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape);

/// Undecimated Stationary Wavelet Transform (algorithme a trous) for 1D or 2D axes.
/// Returns `level` entries ordered coarse-to-fine, matching PyWavelets swt/swt2.
template <class T>
std::vector<std::vector<WaveletSubband<T>>> swt_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    int level = 1,
    int start_level = 0);

/// General ND wavelet denoising supporting all wavelets, 1D/2D/3D volumes, and optional YCbCr colorspace.
template <class T>
bool denoise_wavelet_nd(
    const T* image,
    T* out,
    std::span<const std::size_t> spatial_shape,
    std::size_t channels,
    WaveletKind kind,
    int levels,
    double sigma,
    bool automatic_sigma,
    bool soft,
    bool bayes,
    bool convert2ycbcr = false,
    bool rescale_sigma = true,
    const double* channel_sigmas = nullptr);

}  // namespace slimcv
