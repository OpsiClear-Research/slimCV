#include "slimcv/wavelets.hpp"
#include "slimcv/color.hpp"
#include "slimcv/runtime.hpp"

#include "border_index.hpp"
#include "execution.hpp"
#include "slimcv/gaussian_nd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace slimcv {

#if defined(SLIMCV_AVX2)
namespace detail::wavelets_avx2 {
std::size_t dwt_fir_interior(const double*, double*, double*, std::size_t, std::size_t,
                             const double*, const double*, std::size_t) noexcept;
std::size_t dwt_fir_interior(const float*, float*, float*, std::size_t, std::size_t,
                             const double*, const double*, std::size_t) noexcept;
std::size_t idwt_fir_interior(const double*, const double*, double*, std::size_t,
                              const double*, const double*, std::size_t) noexcept;
std::size_t idwt_fir_interior(const float*, const float*, float*, std::size_t,
                              const double*, const double*, std::size_t) noexcept;
std::size_t lifting_split(const double*, double*, double*, std::size_t) noexcept;
std::size_t lifting_split(const float*, float*, float*, std::size_t) noexcept;
std::size_t lifting_merge(const double*, const double*, double*, std::size_t) noexcept;
std::size_t lifting_merge(const float*, const float*, float*, std::size_t) noexcept;
std::size_t lifting_step_pair(double*, const double*, std::size_t, double) noexcept;
std::size_t lifting_step_pair(float*, const float*, std::size_t, float) noexcept;
std::size_t lifting_scale(double*, double*, std::size_t, std::size_t, double, double) noexcept;
std::size_t lifting_scale(float*, float*, std::size_t, std::size_t, float, float) noexcept;
void cdf53_forward_i16_avx2(const std::int16_t*, std::int32_t*, std::int32_t*, std::size_t) noexcept;
void cdf53_inverse_i16_avx2(const std::int32_t*, const std::int32_t*, std::int16_t*, std::size_t) noexcept;
std::size_t swt_1d_interior(const double*, double*, double*, std::size_t, std::size_t,
                            const double*, const double*, std::size_t) noexcept;
std::size_t swt_1d_interior(const float*, float*, float*, std::size_t, std::size_t,
                            const double*, const double*, std::size_t) noexcept;
}  // namespace detail::wavelets_avx2
#endif

namespace {

constexpr double k_sqrt2 = 1.4142135623730950488016887242097;
constexpr double k_inv_sqrt2 = 0.70710678118654752440084436210485;

// Daubechies-Sweldens CDF 9/7 lifting parameters (normalized to L2 DC gain sqrt(2)).
constexpr double k_cdf97_alpha = -1.5861343420599235584283;
constexpr double k_cdf97_beta  = -0.0529801185729614146241;
constexpr double k_cdf97_gamma =  0.8829110755309332959198;
constexpr double k_cdf97_delta =  0.4435068520439711521156;
constexpr double k_cdf97_k     =  1.1496043988602411597951;
constexpr double k_cdf97_inv_k =  0.8698644516247812712959;

// Daubechies analysis lowpasses (80-digit algebraic factorization, IEEE-754 rounded).
constexpr std::array<double, 2> k_db1_dec_lo{0.70710678118654752, 0.70710678118654752};
constexpr std::array<double, 4> k_db2_dec_lo{-0.12940952255126037, 0.2241438680420134, 0.8365163037378079, 0.48296291314453416};
constexpr std::array<double, 6> k_db3_dec_lo{0.035226291885709533, -0.085441273882026658, -0.13501102001025458, 0.45987750211849154, 0.80689150931109255, 0.33267055295008263};
constexpr std::array<double, 8> k_db4_dec_lo{-0.010597401785069032, 0.032883011666885197, 0.030841381835560764, -0.18703481171909309, -0.027983769416859854, 0.63088076792985892, 0.71484657055291567, 0.23037781330889651};
constexpr std::array<double, 10> k_db5_dec_lo{0.0033357252854737712, -0.012580751999081999, -0.0062414902127982744, 0.077571493840045719, -0.032244869584638375, -0.24229488706638203, 0.13842814590132074, 0.72430852843777294, 0.60382926979718965, 0.16010239797419293};
constexpr std::array<double, 12> k_db6_dec_lo{-0.0010773010853084796, 0.0047772575109455108, 0.00055384220116149613, -0.03158203931748603, 0.027522865530305727, 0.097501605587323043, -0.12976686756726194, -0.22626469396543983, 0.31525035170919763, 0.75113390802109536, 0.49462389039845306, 0.11154074335010947};
constexpr std::array<double, 14> k_db7_dec_lo{0.00035371379997452024, -0.0018016407040474908, 0.00042957797292136651, 0.01255099855609984, -0.016574541630666881, -0.038029936935014413, 0.080612609151083078, 0.071309219266830259, -0.22403618499387498, -0.14390600392856498, 0.46978228740519312, 0.72913209084623509, 0.39653931948191729, 0.077852054085009184};
constexpr std::array<double, 16> k_db8_dec_lo{-0.00011747678412476953, 0.00067544940645056933, -0.00039174037337694705, -0.0048703529934515741, 0.0087460940474057766, 0.013981027917398282, -0.044088253930794755, -0.017369301001807547, 0.12874742662047847, 0.00047248457391328279, -0.28401554296154691, -0.015829105256349306, 0.58535468365420673, 0.67563073629728976, 0.31287159091429995, 0.054415842243104008};
constexpr std::array<double, 18> k_db9_dec_lo{3.9347320316271603e-05, -0.00025196318894271012, 0.00023038576352319597, 0.0018476468830562265, -0.0042815036824634303, -0.0047232047577513972, 0.022361662123679096, 0.00025094711483145197, -0.067632829061329974, 0.03072568147933338, 0.14854074933810638, -0.096840783222976456, -0.29327378327917492, 0.13319738582500756, 0.65728807805130052, 0.60482312369011115, 0.24383467461259034, 0.038077947363878345};
constexpr std::array<double, 20> k_db10_dec_lo{-1.3264202894521244e-05, 9.3588670320069592e-05, -0.00011646685512928545, -0.00068585669495971162, 0.0019924052951850561, 0.0013953517470529011, -0.010733175483330575, 0.0036065535669561697, 0.033212674059341002, -0.029457536821875813, -0.071394147166397082, 0.093057364603572348, 0.12736934033579325, -0.19594627437737705, -0.24984642432731538, 0.28117234366057747, 0.68845903945360354, 0.52720118893172563, 0.1881768000776915, 0.026670057900555554};

// PyWavelets Symlet analysis phases. Its tabulated h has small orthogonality
// errors. To keep the adjoint an inverse, these taps include the minimum-norm
// correction J delta = e_0 - r, where r[j] = sum_i h[i] h[i+2j] and J = dr/dh.
// The remaining quadratic error is below double precision.
constexpr std::array<double, 8> k_sym4_dec_lo{
    -0.0757657147892121, -0.02963552764588044, 0.49761866763193585, 0.8037387518056863,
    0.29785779560531017, -0.09921954357666343, -0.012603967261960149, 0.032223100603878875};
constexpr std::array<double, 10> k_sym5_dec_lo{
    0.02733306834508963, 0.029519490925785853, -0.03913424930243438, 0.19939753397736387,
    0.7234076904024845, 0.6339789634582659, 0.016602105764476342, -0.17532808990850582,
    -0.02110183402474151, 0.019538882735310677};
constexpr std::array<double, 12> k_sym6_dec_lo{
    0.015404109326971827, 0.003490712084123567, -0.11799011114804396, -0.048311742585407984,
    0.4910559419266163, 0.7876411410298514, 0.3379294217276307, -0.07263752278620701,
    -0.021060292512235016, 0.044724901770547575, 0.0017677118641926512, -0.007800708324944987};
constexpr std::array<double, 14> k_sym7_dec_lo{
    0.0026818145683071034, -0.0010473848887456116, -0.012636303403323319, 0.03051551316609178,
    0.06789269350158823, -0.049552834937255145, 0.017441255086552206, 0.5361019170918535,
    0.7677643170034902, 0.2886296317514627, -0.14004724044327255, -0.1078082377038367,
    0.004010244871708148, 0.010268176708474422};
constexpr std::array<double, 16> k_sym8_dec_lo{
    -0.003382415950990253, -0.0005421323317588899, 0.03169508781145013, 0.007607487324854863,
    -0.14329423835082059, -0.06127335906761694, 0.48135965125839975, 0.7771857517005392,
    0.3644418948353803, -0.05194583810766183, -0.027219029917080466, 0.04913717967353645,
    0.0038087520138475185, -0.01495225833702892, -0.00030292051469858197, 0.001889950332743385};

// Coiflets in decomposition order, with the scaling function centered at 4*N - 1.
constexpr std::array<double, 6> k_coif1_dec_lo{-0.015655728135791993, -0.07273261951252645, 0.38486484686485772, 0.85257202021160039, 0.33789766245748176, -0.07273261951252645};
constexpr std::array<double, 12> k_coif2_dec_lo{
    -0.000720549445520347, -0.0018232088709110323, 0.005611434819368834, 0.02368017194684777,
    -0.05943441864643109, -0.07648859907828076, 0.4170051844232391, 0.8127236354494135,
    0.3861100668227629, -0.0673725547237256, -0.04146493678687178, 0.01638733646320364};
constexpr std::array<double, 18> k_coif3_dec_lo{
    -3.459977319727278e-05, -7.0983302506379e-05, 0.0004662169598204029, 0.0011175187708306303,
    -0.0025745176881367972, -0.009007976136730624, 0.015880544863669452, 0.03455502757329774,
    -0.08230192710629983, -0.07179982161915484, 0.42848347637737, 0.7937772226260872,
    0.40517690240911824, -0.06112339000297255, -0.06577191128146936, 0.023452696142077168,
    0.007782596425672746, -0.003793512864380802};
constexpr std::array<double, 24> k_coif4_dec_lo{
    -1.7849909144933469e-06, -3.259647940030751e-06, 3.1229861599195265e-05, 6.233885431278719e-05,
    -0.0002599743371222568, -0.0005890202246332165, 0.0012665610789256603, 0.0037514346971460866,
    -0.0056582838001308835, -0.015211728187697211, 0.02508225333794961, 0.03933442260558915,
    -0.09622042453595264, -0.06662747236681717, 0.43438603311435653, 0.7822389344242826,
    0.41530842700068227, -0.05607731960356926, -0.08126671024919373, 0.02668230466960483,
    0.01606894713157503, -0.007346167936268051, -0.001629492425226786, 0.000892313902537003};
constexpr std::array<double, 30> k_coif5_dec_lo{
    -9.604010112767894e-08, -1.6237995172048338e-07, 2.0612203985788783e-06, 3.7007277113394796e-06,
    -2.1270221672515614e-05, -4.12198619242655e-05, 0.00014035632812373243, 0.0003018579416682448,
    -0.0006375589261258812, -0.0016616273039298788, 0.0024315754425382886, 0.006761520220620417,
    -0.009159507338676163, -0.019758391600965465, 0.032674799467057355, 0.041287530472117834,
    -0.10556315130733723, -0.06203775157498196, 0.4379823066591634, 0.7742936228603274,
    0.42157126673075435, -0.052046670253554764, -0.09192158806008609, 0.028169744270532353,
    0.023408322118927783, -0.010131584846900276, -0.00415931262757864, 0.0021782943778456947,
    0.0003585777411617577, -0.000212081862067494};

// Precomputed QMF highpass tables: dec_hi[k] = (-1)^(k+1) * dec_lo[L - 1 - k]
template <std::size_t L>
consteval std::array<double, L> make_dec_hi(const std::array<double, L>& lo) {
    std::array<double, L> hi{};
    for (std::size_t k = 0; k < L; ++k) {
        const double sign = ((k & 1u) != 0u) ? 1.0 : -1.0;
        hi[k] = sign * lo[L - 1 - k];
    }
    return hi;
}

constexpr auto k_db1_dec_hi  = make_dec_hi(k_db1_dec_lo);
constexpr auto k_db2_dec_hi  = make_dec_hi(k_db2_dec_lo);
constexpr auto k_db3_dec_hi  = make_dec_hi(k_db3_dec_lo);
constexpr auto k_db4_dec_hi  = make_dec_hi(k_db4_dec_lo);
constexpr auto k_db5_dec_hi  = make_dec_hi(k_db5_dec_lo);
constexpr auto k_db6_dec_hi  = make_dec_hi(k_db6_dec_lo);
constexpr auto k_db7_dec_hi  = make_dec_hi(k_db7_dec_lo);
constexpr auto k_db8_dec_hi  = make_dec_hi(k_db8_dec_lo);
constexpr auto k_db9_dec_hi  = make_dec_hi(k_db9_dec_lo);
constexpr auto k_db10_dec_hi = make_dec_hi(k_db10_dec_lo);
constexpr auto k_sym4_dec_hi = make_dec_hi(k_sym4_dec_lo);
constexpr auto k_sym5_dec_hi = make_dec_hi(k_sym5_dec_lo);
constexpr auto k_sym6_dec_hi = make_dec_hi(k_sym6_dec_lo);
constexpr auto k_sym7_dec_hi = make_dec_hi(k_sym7_dec_lo);
constexpr auto k_sym8_dec_hi = make_dec_hi(k_sym8_dec_lo);
constexpr auto k_coif1_dec_hi = make_dec_hi(k_coif1_dec_lo);
constexpr auto k_coif2_dec_hi = make_dec_hi(k_coif2_dec_lo);
constexpr auto k_coif3_dec_hi = make_dec_hi(k_coif3_dec_lo);
constexpr auto k_coif4_dec_hi = make_dec_hi(k_coif4_dec_lo);
constexpr auto k_coif5_dec_hi = make_dec_hi(k_coif5_dec_lo);

// SWT uses the biorthogonal analysis filters with the leading lowpass zero
// and trailing highpass zero omitted. The two origins differ by one tap.
constexpr std::array<double, 5> k_bior53_dec_lo{
    -0.17677669529663688, 0.35355339059327376, 1.0606601717798212, 0.35355339059327376, -0.17677669529663688};
constexpr std::array<double, 5> k_bior53_dec_hi{
    0.0, 0.35355339059327376, -0.70710678118654752, 0.35355339059327376, 0.0};
constexpr std::array<double, 5> k_rbio53_dec_lo{
    0.0, 0.35355339059327376, 0.70710678118654752, 0.35355339059327376, 0.0};
constexpr std::array<double, 5> k_rbio53_dec_hi{
    0.17677669529663688, 0.35355339059327376, -1.0606601717798212, 0.35355339059327376, 0.17677669529663688};

constexpr std::array<double, 9> k_bior97_dec_lo{
    0.03782845550726404, -0.023849465019556843, -0.11062440441843718, 0.37740285561283066,
    0.8526986790088938, 0.37740285561283066, -0.11062440441843718, -0.023849465019556843, 0.03782845550726404};
constexpr std::array<double, 9> k_bior97_dec_hi{
    0.0, -0.06453888262869706, 0.04068941760916406, 0.41809227322161724,
    -0.7884856164055829, 0.41809227322161724, 0.04068941760916406, -0.06453888262869706, 0.0};
constexpr std::array<double, 9> k_rbio97_dec_lo{
    0.0, -0.06453888262869706, -0.04068941760916406, 0.41809227322161724, 0.7884856164055829,
    0.41809227322161724, -0.04068941760916406, -0.06453888262869706, 0.0};
constexpr std::array<double, 9> k_rbio97_dec_hi{
    -0.03782845550726404, -0.023849465019556843, 0.11062440441843718, 0.37740285561283066,
    -0.8526986790088938, 0.37740285561283066, 0.11062440441843718, -0.023849465019556843, -0.03782845550726404};

// FORMAL_PIN_START:LIFTING_53
void cdf53_forward_int16(const std::int16_t* in, std::int32_t* lo, std::int32_t* hi, std::size_t n) noexcept {
    if (n == 0) return;
    if (n == 1) {
        lo[0] = static_cast<std::int32_t>(in[0]);
        return;
    }
    const std::size_t n_even = (n + 1) / 2;
    const std::size_t n_odd = n / 2;
    for (std::size_t k = 0; k < n_even; ++k) {
        lo[k] = static_cast<std::int32_t>(in[2 * k]);
    }
    for (std::size_t k = 0; k < n_odd; ++k) {
        const std::size_t k_next = (k + 1 < n_even) ? (k + 1) : (n_even - 1);
        const std::int32_t pred = (lo[k] + lo[k_next]) >> 1;
        hi[k] = static_cast<std::int32_t>(in[2 * k + 1]) - pred;
    }
    for (std::size_t k = 0; k < n_even; ++k) {
        const std::int32_t d_left = (k == 0) ? hi[0] : hi[k - 1];
        const std::int32_t d_right = (k < n_odd) ? hi[k] : hi[n_odd - 1];
        lo[k] += (d_left + d_right + 2) >> 2;
    }
}

void cdf53_inverse_int16(const std::int32_t* lo, const std::int32_t* hi, std::int16_t* out, std::size_t n) noexcept {
    if (n == 0) return;
    if (n == 1) {
        out[0] = static_cast<std::int16_t>(lo[0]);
        return;
    }
    const std::size_t n_even = (n + 1) / 2;
    const std::size_t n_odd = n / 2;
    for (std::size_t k = 0; k < n_even; ++k) {
        const std::int32_t d_left = (k == 0) ? hi[0] : hi[k - 1];
        const std::int32_t d_right = (k < n_odd) ? hi[k] : hi[n_odd - 1];
        const std::int32_t s_k = lo[k] - ((d_left + d_right + 2) >> 2);
        out[2 * k] = static_cast<std::int16_t>(s_k);
    }
    for (std::size_t k = 0; k < n_odd; ++k) {
        const std::size_t k_next = (k + 1 < n_even) ? (k + 1) : (n_even - 1);
        const std::int32_t s_k = static_cast<std::int32_t>(out[2 * k]);
        const std::int32_t s_next = static_cast<std::int32_t>(out[2 * k_next]);
        const std::int32_t pred = (s_k + s_next) >> 1;
        out[2 * k + 1] = static_cast<std::int16_t>(hi[k] + pred);
    }
}
// FORMAL_PIN_END:LIFTING_53

template <class T>
inline T read_sample(const T* in, std::size_t n, std::ptrdiff_t pos, WaveletMode mode) noexcept {
    if (pos >= 0 && static_cast<std::size_t>(pos) < n) {
        return in[pos];
    }
    switch (mode) {
        case WaveletMode::zero:
            return T(0);
        case WaveletMode::constant:
            return in[detail::map_border_index(pos, n, GaussianBorder::nearest)];
        case WaveletMode::reflect:
            return in[detail::map_border_index(pos, n, GaussianBorder::mirror)];
        case WaveletMode::periodic:
        case WaveletMode::periodization:
            return in[detail::map_border_index(pos, n, GaussianBorder::wrap)];
        case WaveletMode::symmetric:
        default:
            return in[detail::map_border_index(pos, n, GaussianBorder::reflect)];
    }
}

template <class T>
inline T lift_neighbor_right(const T* s, std::size_t n_s, std::size_t k, WaveletMode mode) noexcept {
    if (k + 1 < n_s) return s[k + 1];
    switch (mode) {
        case WaveletMode::zero:
            return T(0);
        case WaveletMode::periodic:
        case WaveletMode::periodization:
            return s[0];
        default:
            return s[n_s - 1];
    }
}

template <class T>
inline T lift_neighbor_left(const T* d, std::size_t n_d, std::size_t k, WaveletMode mode) noexcept {
    if (k > 0) return d[k - 1];
    switch (mode) {
        case WaveletMode::zero:
            return T(0);
        case WaveletMode::periodic:
        case WaveletMode::periodization:
            return d[n_d - 1];
        default:
            return d[0];
    }
}

template <class T>
inline T lift_neighbor_right_d(const T* d, std::size_t n_d, std::size_t k, WaveletMode mode) noexcept {
    if (k < n_d) return d[k];
    switch (mode) {
        case WaveletMode::zero:
            return T(0);
        case WaveletMode::periodic:
        case WaveletMode::periodization:
            return d[0];
        default:
            return d[n_d - 1];
    }
}

struct LiftingStepSpec {
    double coeff;
    bool update_even;  // false = predict odd from even; true = update even from odd
};

struct LiftingRecipe {
    std::array<LiftingStepSpec, 4> steps{};
    std::size_t num_steps = 0;
    double k_lo = 1.0;
    double k_hi = 1.0;
};

LiftingRecipe get_lifting_recipe(WaveletKind kind) noexcept {
    switch (kind) {
        case WaveletKind::bior53:
            return {{{{-0.5, false}, {0.25, true}, {0.0, false}, {0.0, false}}}, 2, k_sqrt2, k_inv_sqrt2};
        case WaveletKind::rbio53:
            return {{{{0.5, true}, {-0.25, false}, {0.0, false}, {0.0, false}}}, 2, k_inv_sqrt2, k_sqrt2};
        case WaveletKind::bior97:
            return {{{{k_cdf97_alpha, false}, {k_cdf97_beta, true}, {k_cdf97_gamma, false}, {k_cdf97_delta, true}}},
                    4, k_cdf97_k, k_cdf97_inv_k};
        case WaveletKind::rbio97:
            return {{{{-k_cdf97_alpha, true}, {-k_cdf97_beta, false}, {-k_cdf97_gamma, true}, {-k_cdf97_delta, false}}},
                    4, k_cdf97_inv_k, k_cdf97_k};
        default:
            return {};
    }
}

template <class T>
void lifting_apply_step(T* lo, T* hi, std::size_t n_e, std::size_t n_o,
                        double coeff, bool update_even, WaveletMode mode, bool use_avx2) noexcept {
#if !defined(SLIMCV_AVX2)
    (void)use_avx2;
#endif
    const T c = static_cast<T>(coeff);
    if (!update_even) {
        // Predict odd hi[k] += coeff * (lo[k] + lo[k+1])
        std::size_t k = 0;
#if defined(SLIMCV_AVX2)
        const std::size_t simd_limit = (n_e > n_o) ? n_o : (n_o > 0 ? n_o - 1 : 0);
        if (use_avx2 && simd_limit >= 8) {
            k = detail::wavelets_avx2::lifting_step_pair(hi, lo, simd_limit, c);
        }
#endif
        for (; k < n_o; ++k) {
            hi[k] += c * (lo[k] + lift_neighbor_right(lo, n_e, k, mode));
        }
    } else {
        // Update even lo[k] += coeff * (hi_left + hi_right)
        if (n_e == 0) return;
        lo[0] += c * (lift_neighbor_left(hi, n_o, 0, mode) + lift_neighbor_right_d(hi, n_o, 0, mode));
        std::size_t k = 1;
#if defined(SLIMCV_AVX2)
        const std::size_t upd_limit = std::min(n_e, n_o);
        if (use_avx2 && upd_limit > 8) {
            k += detail::wavelets_avx2::lifting_step_pair(lo + 1, hi, upd_limit - 1, c);
        }
#endif
        for (; k < n_e; ++k) {
            lo[k] += c * (lift_neighbor_left(hi, n_o, k, mode) + lift_neighbor_right_d(hi, n_o, k, mode));
        }
    }
}

template <class T>
void lifting_forward_1d(const T* in, T* lo, T* hi, std::size_t n,
                        WaveletKind kind, WaveletMode mode) {
    if (n == 0) return;
    if (n == 1 && mode != WaveletMode::periodization) {
        lo[0] = in[0] * static_cast<T>(k_sqrt2);
        return;
    }

    const bool periodize_odd = (mode == WaveletMode::periodization) && ((n & 1u) != 0u);
    const std::size_t n_eff = periodize_odd ? (n + 1) : n;
    const std::size_t n_e = (n_eff + 1) / 2;
    const std::size_t n_o = n_eff / 2;
    const bool use_avx2 = has_avx2();

    const std::size_t pairs = n / 2;
    std::size_t k = 0;
#if defined(SLIMCV_AVX2)
    if (use_avx2 && pairs >= 8) {
        k = detail::wavelets_avx2::lifting_split(in, lo, hi, pairs);
    }
#endif
    for (; k < pairs; ++k) {
        lo[k] = in[2 * k];
        hi[k] = in[2 * k + 1];
    }
    if ((n & 1u) != 0u) {
        lo[pairs] = in[n - 1];
        if (periodize_odd) {
            hi[pairs] = in[n - 1];
        }
    }

    const auto recipe = get_lifting_recipe(kind);
    for (std::size_t s = 0; s < recipe.num_steps; ++s) {
        lifting_apply_step(lo, hi, n_e, n_o, recipe.steps[s].coeff,
                           recipe.steps[s].update_even, mode, use_avx2);
    }

    const T klo = static_cast<T>(recipe.k_lo);
    // The periodized analysis highpass is the negative of the odd prediction residual.
    const T khi = static_cast<T>(mode == WaveletMode::periodization ? -recipe.k_hi : recipe.k_hi);
    std::size_t ke = 0;
    std::size_t ko = 0;
#if defined(SLIMCV_AVX2)
    if (use_avx2 && std::min(n_e, n_o) >= 8) {
        ke = detail::wavelets_avx2::lifting_scale(lo, hi, n_e, n_o, klo, khi);
        ko = ke;
    }
#endif
    for (; ke < n_e; ++ke) lo[ke] *= klo;
    for (; ko < n_o; ++ko) hi[ko] *= khi;
}

template <class T>
void lifting_inverse_1d(const T* lo_in, const T* hi_in, T* out,
                        std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
                        WaveletKind kind, WaveletMode mode) {
    if (out_len == 0 || lo_len == 0) return;
    if (lo_len == 1 && hi_len == 0) {
        out[0] = lo_in[0] * static_cast<T>(k_inv_sqrt2);
        return;
    }
    if (out_len == 1 && mode == WaveletMode::periodization) {
        out[0] = lo_in[0] * static_cast<T>(k_inv_sqrt2);
        return;
    }

    const auto recipe = get_lifting_recipe(kind);
    const bool use_avx2 = has_avx2();
    std::vector<T> lo(lo_len);
    std::vector<T> hi(hi_len);
    const T inv_klo = static_cast<T>(1.0 / recipe.k_lo);
    const T inv_khi = static_cast<T>((mode == WaveletMode::periodization ? -1.0 : 1.0) / recipe.k_hi);
    for (std::size_t k = 0; k < lo_len; ++k) lo[k] = lo_in[k] * inv_klo;
    for (std::size_t k = 0; k < hi_len; ++k) hi[k] = hi_in[k] * inv_khi;

    for (std::size_t s = recipe.num_steps; s-- > 0;) {
        lifting_apply_step(lo.data(), hi.data(), lo_len, hi_len, -recipe.steps[s].coeff,
                           recipe.steps[s].update_even, mode, use_avx2);
    }

    const std::size_t pairs = std::min(std::min(lo_len, hi_len), out_len / 2);
    std::size_t k = 0;
#if defined(SLIMCV_AVX2)
    if (use_avx2 && pairs >= 8) {
        k = detail::wavelets_avx2::lifting_merge(lo.data(), hi.data(), out, pairs);
    }
#endif
    for (; k < pairs; ++k) {
        out[2 * k] = lo[k];
        out[2 * k + 1] = hi[k];
    }
    if (2 * pairs < out_len && pairs < lo_len) {
        out[2 * pairs] = lo[pairs];
    }
}

template <class T>
void fir_forward_1d(const T* in, T* lo, T* hi, std::size_t n,
                    WaveletKind kind, WaveletMode mode) {
    if (n == 0) return;
    const auto dlo = wavelet_dec_lo(kind);
    const auto dhi = wavelet_dec_hi(kind);
    const std::size_t flen = dlo.size();

    if (mode == WaveletMode::periodization) {
        // Repeat the last sample of an odd line before wrapping. The compact
        // transform takes every other sample of the centered circular convolution.
        const std::size_t n_pad = n + (n & 1u);
        const std::size_t out_len = n_pad / 2;
        const std::size_t phase = flen / 2;
        auto sample_per = [&](std::ptrdiff_t pos) noexcept -> T {
            const auto np = static_cast<std::ptrdiff_t>(n_pad);
            std::ptrdiff_t m = pos % np;
            if (m < 0) m += np;
            const std::size_t idx = static_cast<std::size_t>(m);
            return idx < n ? in[idx] : in[n - 1];
        };
        for (std::size_t i = 0; i < out_len; ++i) {
            T acc_lo = 0;
            T acc_hi = 0;
            for (std::size_t k = 0; k < flen; ++k) {
                const T v = sample_per(static_cast<std::ptrdiff_t>(2 * i + phase) - static_cast<std::ptrdiff_t>(k));
                acc_lo += static_cast<T>(dlo[k]) * v;
                acc_hi += static_cast<T>(dhi[k]) * v;
            }
            lo[i] = acc_lo;
            hi[i] = acc_hi;
        }
        return;
    }

    const std::size_t out_len = (n + flen - 1) / 2;
    const std::size_t i_begin = std::min(out_len, flen / 2 - 1);
    const std::size_t i_end = std::min(out_len, n / 2);

    for (std::size_t i = 0; i < i_begin; ++i) {
        T acc_lo = 0;
        T acc_hi = 0;
        for (std::size_t k = 0; k < flen; ++k) {
            const T v = read_sample(in, n, static_cast<std::ptrdiff_t>(2 * i + 1) - static_cast<std::ptrdiff_t>(k), mode);
            acc_lo += static_cast<T>(dlo[k]) * v;
            acc_hi += static_cast<T>(dhi[k]) * v;
        }
        lo[i] = acc_lo;
        hi[i] = acc_hi;
    }

    std::size_t i_cur = i_begin;
#if defined(SLIMCV_AVX2)
    if (has_avx2() && i_end > i_begin && (i_end - i_begin) >= 8) {
        i_cur = detail::wavelets_avx2::dwt_fir_interior(
            in, lo, hi, i_begin, i_end, dlo.data(), dhi.data(), flen);
    }
#endif

    for (std::size_t i = i_cur; i < i_end; ++i) {
        T acc_lo = 0;
        T acc_hi = 0;
        const std::size_t base = 2 * i + 1;
        for (std::size_t k = 0; k < flen; ++k) {
            const T v = in[base - k];
            acc_lo += static_cast<T>(dlo[k]) * v;
            acc_hi += static_cast<T>(dhi[k]) * v;
        }
        lo[i] = acc_lo;
        hi[i] = acc_hi;
    }

    for (std::size_t i = std::max(i_begin, i_end); i < out_len; ++i) {
        T acc_lo = 0;
        T acc_hi = 0;
        for (std::size_t k = 0; k < flen; ++k) {
            const T v = read_sample(in, n, static_cast<std::ptrdiff_t>(2 * i + 1) - static_cast<std::ptrdiff_t>(k), mode);
            acc_lo += static_cast<T>(dlo[k]) * v;
            acc_hi += static_cast<T>(dhi[k]) * v;
        }
        lo[i] = acc_lo;
        hi[i] = acc_hi;
    }
}

template <class T>
void fir_inverse_1d(const T* lo, const T* hi, T* out,
                    std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
                    WaveletKind kind, WaveletMode mode) {
    if (out_len == 0 || lo_len == 0) return;
    const auto rlo = wavelet_dec_lo(kind);
    const auto rhi = wavelet_dec_hi(kind);
    const std::size_t flen = rlo.size();
    const std::size_t count = std::min(lo_len, hi_len);

    if (mode == WaveletMode::periodization) {
        const auto c = static_cast<std::ptrdiff_t>(count);
        const std::size_t phase = flen / 2;
        for (std::size_t i = 0; i < out_len; ++i) {
            T acc = 0;
            // Adjoint of i = 2*j + phase - k on the even-length circle.
            for (std::size_t k = (phase - i) & 1u; k < flen; k += 2) {
                std::ptrdiff_t j = (static_cast<std::ptrdiff_t>(i + k) - static_cast<std::ptrdiff_t>(phase)) / 2;
                j %= c;
                if (j < 0) j += c;
                acc += static_cast<T>(rlo[k]) * lo[j] + static_cast<T>(rhi[k]) * hi[j];
            }
            out[i] = acc;
        }
        return;
    }

    const std::size_t pairs = flen / 2;
    std::size_t j_cur = 0;
#if defined(SLIMCV_AVX2)
    if (count >= pairs && out_len >= 2) {
        const std::size_t j_end = std::min(out_len / 2, count - pairs + 1);
        if (has_avx2() && j_end >= 8) {
            j_cur = detail::wavelets_avx2::idwt_fir_interior(
                lo, hi, out, j_end, rlo.data(), rhi.data(), flen);
        }
    }
#else
    (void)pairs;
#endif

    for (std::size_t i = 2 * j_cur; i < out_len; ++i) {
        T acc = 0;
        for (std::size_t k = (1 - i) & 1u; k < flen; k += 2) {
            const std::ptrdiff_t num = static_cast<std::ptrdiff_t>(i) + static_cast<std::ptrdiff_t>(k) - 1;
            if (num >= 0) {
                const std::size_t j = static_cast<std::size_t>(num) / 2;
                if (j < count) {
                    acc += static_cast<T>(rlo[k]) * lo[j] + static_cast<T>(rhi[k]) * hi[j];
                }
            }
        }
        out[i] = acc;
    }
}

void cdf53_forward_i32_impl(const std::int32_t* in, std::int32_t* lo, std::int32_t* hi,
                            std::size_t n, WaveletKind kind, WaveletMode mode) noexcept {
    if (n == 0) return;
    if (n == 1 && mode != WaveletMode::periodization) {
        lo[0] = in[0];
        return;
    }
    const bool periodize_odd = (mode == WaveletMode::periodization) && ((n & 1u) != 0u);
    const std::size_t n_eff = periodize_odd ? (n + 1) : n;
    const std::size_t n_e = (n_eff + 1) / 2;
    const std::size_t n_o = n_eff / 2;
    const std::size_t pairs = n / 2;
    for (std::size_t k = 0; k < pairs; ++k) {
        lo[k] = in[2 * k];
        hi[k] = in[2 * k + 1];
    }
    if ((n & 1u) != 0u) {
        lo[pairs] = in[n - 1];
        if (periodize_odd) hi[pairs] = in[n - 1];
    }

    auto pred_next = [&](std::size_t k) -> std::int64_t {
        if (k + 1 < n_e) return lo[k + 1];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return lo[0];
        return lo[n_e - 1];
    };
    auto upd_left = [&](std::size_t k) -> std::int64_t {
        if (k > 0) return hi[k - 1];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return hi[n_o - 1];
        return hi[0];
    };
    auto upd_right = [&](std::size_t k) -> std::int64_t {
        if (k < n_o) return hi[k];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return hi[0];
        return hi[n_o - 1];
    };

    if (kind == WaveletKind::bior53) {
        for (std::size_t k = 0; k < n_o; ++k) {
            hi[k] -= static_cast<std::int32_t>((static_cast<std::int64_t>(lo[k]) + pred_next(k)) >> 1);
        }
        for (std::size_t k = 0; k < n_e; ++k) {
            lo[k] += static_cast<std::int32_t>((upd_left(k) + upd_right(k) + 2) >> 2);
        }
    } else {
        for (std::size_t k = 0; k < n_e; ++k) {
            lo[k] += static_cast<std::int32_t>((upd_left(k) + upd_right(k) + 1) >> 1);
        }
        for (std::size_t k = 0; k < n_o; ++k) {
            hi[k] -= static_cast<std::int32_t>((static_cast<std::int64_t>(lo[k]) + pred_next(k) + 2) >> 2);
        }
    }
}

void cdf53_inverse_i32_impl(const std::int32_t* lo_in, const std::int32_t* hi_in, std::int32_t* out,
                            std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
                            WaveletKind kind, WaveletMode mode) {
    if (out_len == 0 || lo_len == 0) return;
    if (lo_len == 1 && hi_len == 0) {
        out[0] = lo_in[0];
        return;
    }
    if (out_len == 1 && mode == WaveletMode::periodization) {
        out[0] = lo_in[0];
        return;
    }
    std::vector<std::int32_t> lo(lo_in, lo_in + lo_len);
    std::vector<std::int32_t> hi(hi_in, hi_in + hi_len);

    auto pred_next = [&](std::size_t k) -> std::int64_t {
        if (k + 1 < lo_len) return lo[k + 1];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return lo[0];
        return lo[lo_len - 1];
    };
    auto upd_left = [&](std::size_t k) -> std::int64_t {
        if (k > 0) return hi[k - 1];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return hi[hi_len - 1];
        return hi[0];
    };
    auto upd_right = [&](std::size_t k) -> std::int64_t {
        if (k < hi_len) return hi[k];
        if (mode == WaveletMode::zero) return 0;
        if (mode == WaveletMode::periodic || mode == WaveletMode::periodization) return hi[0];
        return hi[hi_len - 1];
    };

    if (kind == WaveletKind::bior53) {
        for (std::size_t k = 0; k < lo_len; ++k) {
            lo[k] -= static_cast<std::int32_t>((upd_left(k) + upd_right(k) + 2) >> 2);
        }
        for (std::size_t k = 0; k < hi_len; ++k) {
            hi[k] += static_cast<std::int32_t>((static_cast<std::int64_t>(lo[k]) + pred_next(k)) >> 1);
        }
    } else {
        for (std::size_t k = 0; k < hi_len; ++k) {
            hi[k] += static_cast<std::int32_t>((static_cast<std::int64_t>(lo[k]) + pred_next(k) + 2) >> 2);
        }
        for (std::size_t k = 0; k < lo_len; ++k) {
            lo[k] -= static_cast<std::int32_t>((upd_left(k) + upd_right(k) + 1) >> 1);
        }
    }

    const std::size_t pairs = std::min(std::min(lo_len, hi_len), out_len / 2);
    for (std::size_t k = 0; k < pairs; ++k) {
        out[2 * k] = lo[k];
        out[2 * k + 1] = hi[k];
    }
    if (2 * pairs < out_len && pairs < lo_len) {
        out[2 * pairs] = lo[pairs];
    }
}

void validate_shape_axes(std::span<const std::size_t> shape, std::span<const std::size_t> axes) {
    if (shape.empty()) throw std::invalid_argument("wavelet input must be at least 1D");
    if (axes.empty()) throw std::invalid_argument("wavelet axes must be non-empty");
    std::vector<bool> seen(shape.size(), false);
    for (std::size_t ax : axes) {
        if (ax >= shape.size()) throw std::invalid_argument("wavelet axis out of bounds");
        if (seen[ax]) throw std::invalid_argument("wavelet axes must be unique");
        seen[ax] = true;
    }
    for (std::size_t d : shape) {
        if (d == 0) throw std::invalid_argument("wavelet tensor dimensions must be positive");
    }
}

std::size_t tensor_numel(std::span<const std::size_t> shape) noexcept {
    std::size_t total = 1;
    for (std::size_t d : shape) total *= d;
    return total;
}

template <class T, class LineDwtFn>
void transform_axis_forward(
    const T* src,
    std::span<const std::size_t> src_shape,
    std::size_t axis,
    std::size_t lo_len,
    std::size_t hi_len,
    std::vector<T>& lo_out,
    std::vector<T>& hi_out,
    LineDwtFn line_fn) {
    std::size_t outer = 1;
    for (std::size_t d = 0; d < axis; ++d) outer *= src_shape[d];
    const std::size_t n = src_shape[axis];
    std::size_t inner = 1;
    for (std::size_t d = axis + 1; d < src_shape.size(); ++d) inner *= src_shape[d];

    lo_out.resize(outer * lo_len * inner);
    hi_out.resize(outer * hi_len * inner);

    if (inner == 1) {
        const int workers = detail::active_workers(outer * n);
        detail::partition(outer, workers, [&](std::size_t b, std::size_t e, std::size_t) {
            for (std::size_t o = b; o < e; ++o) {
                line_fn(src + o * n, lo_out.data() + o * lo_len, hi_out.data() + o * hi_len, n);
            }
        });
        return;
    }

    const std::size_t total_lines = outer * inner;
    const int workers = detail::active_workers(total_lines * n);
    detail::partition(total_lines, workers, [&](std::size_t b, std::size_t e, std::size_t) {
        std::vector<T> line_in(n);
        std::vector<T> line_lo(lo_len);
        std::vector<T> line_hi(hi_len);
        for (std::size_t idx = b; idx < e; ++idx) {
            const std::size_t o = idx / inner;
            const std::size_t in_off = idx % inner;
            const T* s_base = src + o * n * inner + in_off;
            for (std::size_t k = 0; k < n; ++k) {
                line_in[k] = s_base[k * inner];
            }
            line_fn(line_in.data(), line_lo.data(), line_hi.data(), n);
            T* l_base = lo_out.data() + o * lo_len * inner + in_off;
            T* h_base = hi_out.data() + o * hi_len * inner + in_off;
            for (std::size_t k = 0; k < lo_len; ++k) l_base[k * inner] = line_lo[k];
            for (std::size_t k = 0; k < hi_len; ++k) h_base[k * inner] = line_hi[k];
        }
    });
}

template <class LoHiT, class OutT, class LineIdwtFn>
void transform_axis_inverse(
    const LoHiT* lo_src,
    const LoHiT* hi_src,
    std::span<const std::size_t> lo_shape,
    std::size_t axis,
    std::size_t lo_len,
    std::size_t hi_len,
    std::size_t out_len,
    std::vector<OutT>& dst,
    LineIdwtFn line_fn) {
    std::size_t outer = 1;
    for (std::size_t d = 0; d < axis; ++d) outer *= lo_shape[d];
    std::size_t inner = 1;
    for (std::size_t d = axis + 1; d < lo_shape.size(); ++d) inner *= lo_shape[d];

    dst.resize(outer * out_len * inner);

    if (inner == 1) {
        const int workers = detail::active_workers(outer * out_len);
        detail::partition(outer, workers, [&](std::size_t b, std::size_t e, std::size_t) {
            for (std::size_t o = b; o < e; ++o) {
                line_fn(lo_src + o * lo_len, hi_src + o * hi_len, dst.data() + o * out_len,
                        lo_len, hi_len, out_len);
            }
        });
        return;
    }

    const std::size_t total_lines = outer * inner;
    const int workers = detail::active_workers(total_lines * out_len);
    detail::partition(total_lines, workers, [&](std::size_t b, std::size_t e, std::size_t) {
        std::vector<LoHiT> line_lo(lo_len);
        std::vector<LoHiT> line_hi(hi_len);
        std::vector<OutT> line_out(out_len);
        for (std::size_t idx = b; idx < e; ++idx) {
            const std::size_t o = idx / inner;
            const std::size_t in_off = idx % inner;
            const LoHiT* l_base = lo_src + o * lo_len * inner + in_off;
            const LoHiT* h_base = hi_src + o * hi_len * inner + in_off;
            for (std::size_t k = 0; k < lo_len; ++k) line_lo[k] = l_base[k * inner];
            for (std::size_t k = 0; k < hi_len; ++k) line_hi[k] = h_base[k * inner];
            line_fn(line_lo.data(), line_hi.data(), line_out.data(), lo_len, hi_len, out_len);
            OutT* d_base = dst.data() + o * out_len * inner + in_off;
            for (std::size_t k = 0; k < out_len; ++k) d_base[k * inner] = line_out[k];
        }
    });
}

template <class T>
std::vector<T> crop_tensor_front(
    const T* src,
    std::span<const std::size_t> src_shape,
    std::span<const std::size_t> target_shape) {
    if (std::equal(src_shape.begin(), src_shape.end(), target_shape.begin(), target_shape.end())) {
        return std::vector<T>(src, src + tensor_numel(src_shape));
    }
    const std::size_t ndim = src_shape.size();
    const std::size_t out_n = tensor_numel(target_shape);
    std::vector<T> out(out_n);
    std::vector<std::size_t> src_strides(ndim, 1);
    std::vector<std::size_t> dst_strides(ndim, 1);
    for (std::size_t d = ndim - 1; d-- > 0;) {
        src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        dst_strides[d] = dst_strides[d + 1] * target_shape[d + 1];
    }
    const std::size_t last_extent = target_shape.back();
    const std::size_t outer = out_n / last_extent;
    for (std::size_t o = 0; o < outer; ++o) {
        std::size_t rem = o * last_extent;
        std::size_t src_off = 0;
        for (std::size_t d = 0; d + 1 < ndim; ++d) {
            const std::size_t coord = rem / dst_strides[d];
            rem %= dst_strides[d];
            src_off += coord * src_strides[d];
        }
        std::copy_n(src + src_off, last_extent, out.data() + o * last_extent);
    }
    return out;
}

template <class T>
void swt_line_1d(const T* in, T* lo, T* hi, std::size_t n, std::size_t step,
                 std::span<const double> dec_lo, std::span<const double> dec_hi) {
    const std::size_t flen = dec_lo.size();
    // Dilate both the tap spacing and the analysis origin: x[i + (F/2 - k)*step].
    // Odd-length CDF tables omit opposite end zeros, advancing the detail by one tap.
    const std::size_t phase = static_cast<std::size_t>((flen / 2 * std::uint64_t{step}) % n);
    const std::size_t hi_shift = (flen & 1u) ? step : 0;
    auto circular = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            std::size_t j = i + phase;
            if (j >= n) j -= n;
            T acc_lo = 0;
            T acc_hi = 0;
            for (std::size_t k = 0; k < flen; ++k) {
                const T x = in[j];
                acc_lo += static_cast<T>(dec_lo[k]) * x;
                acc_hi += static_cast<T>(dec_hi[k]) * x;
                if (j < step) j += n;
                j -= step;
            }
            lo[i] = acc_lo;
            hi[(i < hi_shift ? i + n : i) - hi_shift] = acc_hi;
        }
    };

#if defined(SLIMCV_AVX2)
    if (n >= 8 && step <= (n - 8) / (flen - 1) && has_avx2()) {
        const std::size_t left = ((flen - 1) / 2) * step;
        const std::size_t interior = n - (flen - 1) * step;
        circular(0, left);
        const std::size_t done = detail::wavelets_avx2::swt_1d_interior(
            in, lo + left, hi + (left - hi_shift), interior, step, dec_lo.data(), dec_hi.data(), flen);
        circular(left + done, n);
        return;
    }
#endif
    circular(0, n);
}

template <class T>
double compute_noise_median(std::vector<T> details) {
    const auto last = std::remove(details.begin(), details.end(), T(0));
    if (last == details.begin()) return std::numeric_limits<double>::quiet_NaN();
    std::transform(details.begin(), last, details.begin(), [](T x) { return std::abs(x); });
    const auto n = last - details.begin();
    const auto mid = details.begin() + n / 2;
    std::nth_element(details.begin(), mid, last);
    const T median = (n % 2) ? *mid : (*mid + *std::max_element(details.begin(), mid)) / T(2);
    return static_cast<double>(median) / 0.6744897501960817;
}

template <class T>
void apply_wavelet_threshold(std::vector<T>& values, double sigma, double universal,
                             bool soft, bool bayes) {
    if (values.empty()) return;
    double cutoff = universal;
    if (bayes) {
        double squares = 0.0;
        for (T v : values) squares += static_cast<double>(v) * static_cast<double>(v);
        const double variance = sigma * sigma;
        cutoff = variance / std::sqrt(std::max(squares / static_cast<double>(values.size()) - variance,
                                                static_cast<double>(std::numeric_limits<T>::epsilon())));
    }
    const T t = static_cast<T>(cutoff);
    for (T& v : values) {
        const T mag = std::abs(v);
        if (soft) v = (mag <= t) ? T(0) : std::copysign(mag - t, v);
        else if (mag < t) v = T(0);
    }
}

}  // namespace

WaveletKind parse_wavelet(std::string_view name) {
    if (name == "haar" || name == "db1" || name == "bior1.1" || name == "rbio1.1") return WaveletKind::haar;
    if (name == "db2" || name == "sym2") return WaveletKind::db2;
    if (name == "db3" || name == "sym3") return WaveletKind::db3;
    if (name == "db4") return WaveletKind::db4;
    if (name == "db5") return WaveletKind::db5;
    if (name == "db6") return WaveletKind::db6;
    if (name == "db7") return WaveletKind::db7;
    if (name == "db8") return WaveletKind::db8;
    if (name == "db9") return WaveletKind::db9;
    if (name == "db10") return WaveletKind::db10;
    if (name == "sym4") return WaveletKind::sym4;
    if (name == "sym5") return WaveletKind::sym5;
    if (name == "sym6") return WaveletKind::sym6;
    if (name == "sym7") return WaveletKind::sym7;
    if (name == "sym8") return WaveletKind::sym8;
    if (name == "coif1") return WaveletKind::coif1;
    if (name == "coif2") return WaveletKind::coif2;
    if (name == "coif3") return WaveletKind::coif3;
    if (name == "coif4") return WaveletKind::coif4;
    if (name == "coif5") return WaveletKind::coif5;
    if (name == "bior2.2" || name == "bior5.3" || name == "cdf53") return WaveletKind::bior53;
    if (name == "rbio2.2" || name == "rbio5.3") return WaveletKind::rbio53;
    if (name == "bior4.4" || name == "bior9.7" || name == "cdf97") return WaveletKind::bior97;
    if (name == "rbio4.4" || name == "rbio9.7") return WaveletKind::rbio97;
    throw std::invalid_argument("Unsupported wavelet: " + std::string(name));
}

WaveletMode parse_wavelet_mode(std::string_view mode) {
    if (mode == "symmetric" || mode == "sym") return WaveletMode::symmetric;
    if (mode == "reflect") return WaveletMode::reflect;
    if (mode == "zero" || mode == "zpd") return WaveletMode::zero;
    if (mode == "constant" || mode == "edge" || mode == "cpd") return WaveletMode::constant;
    if (mode == "periodic" || mode == "ppd") return WaveletMode::periodic;
    if (mode == "periodization" || mode == "per") return WaveletMode::periodization;
    throw std::invalid_argument("Unsupported wavelet mode: " + std::string(mode));
}

bool wavelet_is_lifting(WaveletKind kind) noexcept {
    return kind == WaveletKind::bior53 || kind == WaveletKind::rbio53 ||
           kind == WaveletKind::bior97 || kind == WaveletKind::rbio97;
}

bool wavelet_supports_integer(WaveletKind kind) noexcept {
    return kind == WaveletKind::bior53 || kind == WaveletKind::rbio53;
}

bool wavelet_is_orthogonal(WaveletKind kind) noexcept {
    return !wavelet_is_lifting(kind);
}

std::size_t wavelet_filter_length(WaveletKind kind) noexcept {
    switch (kind) {
        case WaveletKind::haar: return 2;
        case WaveletKind::db2:
        case WaveletKind::sym2: return 4;
        case WaveletKind::db3:
        case WaveletKind::sym3:
        case WaveletKind::coif1: return 6;
        case WaveletKind::db4:
        case WaveletKind::sym4: return 8;
        case WaveletKind::db5:
        case WaveletKind::sym5: return 10;
        case WaveletKind::db6:
        case WaveletKind::sym6:
        case WaveletKind::coif2: return 12;
        case WaveletKind::db7:
        case WaveletKind::sym7: return 14;
        case WaveletKind::db8:
        case WaveletKind::sym8: return 16;
        case WaveletKind::db9:
        case WaveletKind::coif3: return 18;
        case WaveletKind::db10: return 20;
        case WaveletKind::coif4: return 24;
        case WaveletKind::coif5: return 30;
        case WaveletKind::bior53:
        case WaveletKind::rbio53: return 5;
        case WaveletKind::bior97:
        case WaveletKind::rbio97: return 9;
    }
    return 2;
}

std::span<const double> wavelet_dec_lo(WaveletKind kind) noexcept {
    switch (kind) {
        case WaveletKind::haar:  return k_db1_dec_lo;
        case WaveletKind::db2:
        case WaveletKind::sym2:  return k_db2_dec_lo;
        case WaveletKind::db3:
        case WaveletKind::sym3:  return k_db3_dec_lo;
        case WaveletKind::db4:   return k_db4_dec_lo;
        case WaveletKind::db5:   return k_db5_dec_lo;
        case WaveletKind::db6:   return k_db6_dec_lo;
        case WaveletKind::db7:   return k_db7_dec_lo;
        case WaveletKind::db8:   return k_db8_dec_lo;
        case WaveletKind::db9:   return k_db9_dec_lo;
        case WaveletKind::db10:  return k_db10_dec_lo;
        case WaveletKind::sym4:  return k_sym4_dec_lo;
        case WaveletKind::sym5:  return k_sym5_dec_lo;
        case WaveletKind::sym6:  return k_sym6_dec_lo;
        case WaveletKind::sym7:  return k_sym7_dec_lo;
        case WaveletKind::sym8:  return k_sym8_dec_lo;
        case WaveletKind::coif1: return k_coif1_dec_lo;
        case WaveletKind::coif2: return k_coif2_dec_lo;
        case WaveletKind::coif3: return k_coif3_dec_lo;
        case WaveletKind::coif4: return k_coif4_dec_lo;
        case WaveletKind::coif5: return k_coif5_dec_lo;
        case WaveletKind::bior53: return k_bior53_dec_lo;
        case WaveletKind::rbio53: return k_rbio53_dec_lo;
        case WaveletKind::bior97: return k_bior97_dec_lo;
        case WaveletKind::rbio97: return k_rbio97_dec_lo;
    }
    return {};
}

std::span<const double> wavelet_dec_hi(WaveletKind kind) noexcept {
    switch (kind) {
        case WaveletKind::haar:  return k_db1_dec_hi;
        case WaveletKind::db2:
        case WaveletKind::sym2:  return k_db2_dec_hi;
        case WaveletKind::db3:
        case WaveletKind::sym3:  return k_db3_dec_hi;
        case WaveletKind::db4:   return k_db4_dec_hi;
        case WaveletKind::db5:   return k_db5_dec_hi;
        case WaveletKind::db6:   return k_db6_dec_hi;
        case WaveletKind::db7:   return k_db7_dec_hi;
        case WaveletKind::db8:   return k_db8_dec_hi;
        case WaveletKind::db9:   return k_db9_dec_hi;
        case WaveletKind::db10:  return k_db10_dec_hi;
        case WaveletKind::sym4:  return k_sym4_dec_hi;
        case WaveletKind::sym5:  return k_sym5_dec_hi;
        case WaveletKind::sym6:  return k_sym6_dec_hi;
        case WaveletKind::sym7:  return k_sym7_dec_hi;
        case WaveletKind::sym8:  return k_sym8_dec_hi;
        case WaveletKind::coif1: return k_coif1_dec_hi;
        case WaveletKind::coif2: return k_coif2_dec_hi;
        case WaveletKind::coif3: return k_coif3_dec_hi;
        case WaveletKind::coif4: return k_coif4_dec_hi;
        case WaveletKind::coif5: return k_coif5_dec_hi;
        case WaveletKind::bior53: return k_bior53_dec_hi;
        case WaveletKind::rbio53: return k_rbio53_dec_hi;
        case WaveletKind::bior97: return k_bior97_dec_hi;
        case WaveletKind::rbio97: return k_rbio97_dec_hi;
    }
    return {};
}

std::pair<std::size_t, std::size_t> dwt_axis_lengths(
    std::size_t n, WaveletKind kind, WaveletMode mode) noexcept {
    if (n == 0) return {0, 0};
    if (mode == WaveletMode::periodization) {
        const std::size_t c = (n + 1) / 2;
        return {c, c};
    }
    if (wavelet_is_lifting(kind)) {
        return {(n + 1) / 2, n / 2};
    }
    const std::size_t flen = wavelet_filter_length(kind);
    const std::size_t c = (n + flen - 1) / 2;
    return {c, c};
}

std::size_t idwt_axis_length(
    std::size_t lo_len, std::size_t hi_len, WaveletKind kind, WaveletMode mode) noexcept {
    if (mode == WaveletMode::periodization) {
        return 2 * std::min(lo_len, hi_len);
    }
    if (wavelet_is_lifting(kind)) {
        return lo_len + hi_len;
    }
    const std::size_t flen = wavelet_filter_length(kind);
    const std::size_t count = std::min(lo_len, hi_len);
    if (count == 0) return 0;
    const std::size_t raw = 2 * count;
    const std::size_t overlap = flen - 2;
    return (raw > overlap) ? (raw - overlap) : 0;
}

std::size_t dwt_max_level(std::size_t n, WaveletKind kind) noexcept {
    const std::size_t flen = wavelet_filter_length(kind);
    if (flen <= 1 || n < flen - 1) return 0;
    std::size_t ratio = n / (flen - 1);
    std::size_t level = 0;
    while (ratio > 1) {
        ratio >>= 1;
        ++level;
    }
    return level;
}

std::size_t dwt_max_level(
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind) noexcept {
    if (shape.empty() || axes.empty()) return 0;
    std::size_t min_dim = std::numeric_limits<std::size_t>::max();
    for (std::size_t ax : axes) {
        if (ax < shape.size()) min_dim = std::min(min_dim, shape[ax]);
    }
    return (min_dim == std::numeric_limits<std::size_t>::max()) ? 0 : dwt_max_level(min_dim, kind);
}

void dwt_1d(const float* in, float* lo, float* hi, std::size_t n,
            WaveletKind kind, WaveletMode mode) {
    if (wavelet_is_lifting(kind)) lifting_forward_1d(in, lo, hi, n, kind, mode);
    else fir_forward_1d(in, lo, hi, n, kind, mode);
}

void dwt_1d(const double* in, double* lo, double* hi, std::size_t n,
            WaveletKind kind, WaveletMode mode) {
    if (wavelet_is_lifting(kind)) lifting_forward_1d(in, lo, hi, n, kind, mode);
    else fir_forward_1d(in, lo, hi, n, kind, mode);
}

void idwt_1d(const float* lo, const float* hi, float* out,
             std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
             WaveletKind kind, WaveletMode mode) {
    if (wavelet_is_lifting(kind)) lifting_inverse_1d(lo, hi, out, lo_len, hi_len, out_len, kind, mode);
    else fir_inverse_1d(lo, hi, out, lo_len, hi_len, out_len, kind, mode);
}

void idwt_1d(const double* lo, const double* hi, double* out,
             std::size_t lo_len, std::size_t hi_len, std::size_t out_len,
             WaveletKind kind, WaveletMode mode) {
    if (wavelet_is_lifting(kind)) lifting_inverse_1d(lo, hi, out, lo_len, hi_len, out_len, kind, mode);
    else fir_inverse_1d(lo, hi, out, lo_len, hi_len, out_len, kind, mode);
}

void dwt_1d_cdf53_i16(const std::int16_t* in, std::int32_t* lo, std::int32_t* hi,
                      std::size_t n, WaveletKind kind, WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer lifting requires CDF 5/3 wavelet");
    }
    if (kind == WaveletKind::bior53 &&
        (mode == WaveletMode::symmetric || mode == WaveletMode::reflect)) {
#if defined(SLIMCV_AVX2)
        if (has_avx2() && n >= 32) {
            detail::wavelets_avx2::cdf53_forward_i16_avx2(in, lo, hi, n);
        } else {
            cdf53_forward_int16(in, lo, hi, n);
        }
#else
        cdf53_forward_int16(in, lo, hi, n);
#endif
        return;
    }
    std::vector<std::int32_t> wide(n);
    for (std::size_t i = 0; i < n; ++i) wide[i] = static_cast<std::int32_t>(in[i]);
    cdf53_forward_i32_impl(wide.data(), lo, hi, n, kind, mode);
}

void idwt_1d_cdf53_i16(const std::int32_t* lo, const std::int32_t* hi, std::int16_t* out,
                       std::size_t lo_len, std::size_t hi_len,
                       WaveletKind kind, WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer lifting requires CDF 5/3 wavelet");
    }
    if (kind == WaveletKind::bior53 &&
        (mode == WaveletMode::symmetric || mode == WaveletMode::reflect)) {
        const std::size_t n = lo_len + hi_len;
#if defined(SLIMCV_AVX2)
        if (has_avx2() && n >= 32) {
            detail::wavelets_avx2::cdf53_inverse_i16_avx2(lo, hi, out, n);
        } else {
            cdf53_inverse_int16(lo, hi, out, n);
        }
#else
        cdf53_inverse_int16(lo, hi, out, n);
#endif
        return;
    }
    const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
    std::vector<std::int32_t> wide(out_len);
    cdf53_inverse_i32_impl(lo, hi, wide.data(), lo_len, hi_len, out_len, kind, mode);
    for (std::size_t i = 0; i < out_len; ++i) out[i] = static_cast<std::int16_t>(wide[i]);
}

void dwt_1d_cdf53_i32(const std::int32_t* in, std::int32_t* lo, std::int32_t* hi,
                      std::size_t n, WaveletKind kind, WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer lifting requires CDF 5/3 wavelet");
    }
    cdf53_forward_i32_impl(in, lo, hi, n, kind, mode);
}

void idwt_1d_cdf53_i32(const std::int32_t* lo, const std::int32_t* hi, std::int32_t* out,
                       std::size_t lo_len, std::size_t hi_len,
                       WaveletKind kind, WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer lifting requires CDF 5/3 wavelet");
    }
    const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
    cdf53_inverse_i32_impl(lo, hi, out, lo_len, hi_len, out_len, kind, mode);
}

template <class T>
std::vector<WaveletSubband<T>> dwt_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode) {
    validate_shape_axes(shape, axes);
    std::vector<WaveletSubband<T>> current(1);
    current[0].key = "";
    current[0].shape.assign(shape.begin(), shape.end());
    current[0].data.assign(input, input + tensor_numel(shape));

    for (std::size_t ax : axes) {
        std::vector<WaveletSubband<T>> next;
        next.reserve(current.size() * 2);
        for (const auto& sb : current) {
            const auto [lo_len, hi_len] = dwt_axis_lengths(sb.shape[ax], kind, mode);
            WaveletSubband<T> sb_a;
            sb_a.key = sb.key + 'a';
            sb_a.shape = sb.shape;
            sb_a.shape[ax] = lo_len;

            WaveletSubband<T> sb_d;
            sb_d.key = sb.key + 'd';
            sb_d.shape = sb.shape;
            sb_d.shape[ax] = hi_len;

            transform_axis_forward(
                sb.data.data(), sb.shape, ax, lo_len, hi_len, sb_a.data, sb_d.data,
                [kind, mode](const T* in, T* lo, T* hi, std::size_t n) {
                    dwt_1d(in, lo, hi, n, kind, mode);
                });
            next.push_back(std::move(sb_a));
            next.push_back(std::move(sb_d));
        }
        current = std::move(next);
    }
    return current;
}

std::vector<WaveletSubband<std::int32_t>> dwt_nd_cdf53_i16(
    const std::int16_t* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer ND lifting requires CDF 5/3 wavelet");
    }
    validate_shape_axes(shape, axes);
    std::vector<WaveletSubband<std::int32_t>> current;

    // First axis reads int16_t input directly into int32_t subbands.
    {
        const std::size_t ax = axes[0];
        const auto [lo_len, hi_len] = dwt_axis_lengths(shape[ax], kind, mode);
        WaveletSubband<std::int32_t> sb_a{"a", std::vector<std::size_t>(shape.begin(), shape.end()), {}};
        WaveletSubband<std::int32_t> sb_d{"d", std::vector<std::size_t>(shape.begin(), shape.end()), {}};
        sb_a.shape[ax] = lo_len;
        sb_d.shape[ax] = hi_len;

        std::size_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < ax; ++d) outer *= shape[d];
        const std::size_t n = shape[ax];
        for (std::size_t d = ax + 1; d < shape.size(); ++d) inner *= shape[d];
        sb_a.data.resize(outer * lo_len * inner);
        sb_d.data.resize(outer * hi_len * inner);

        if (inner == 1) {
            detail::partition(outer, detail::active_workers(outer * n), [&](std::size_t b, std::size_t e, std::size_t) {
                for (std::size_t o = b; o < e; ++o) {
                    dwt_1d_cdf53_i16(input + o * n, sb_a.data.data() + o * lo_len,
                                     sb_d.data.data() + o * hi_len, n, kind, mode);
                }
            });
        } else {
            const std::size_t total_lines = outer * inner;
            detail::partition(total_lines, detail::active_workers(total_lines * n), [&](std::size_t b, std::size_t e, std::size_t) {
                std::vector<std::int16_t> line_in(n);
                std::vector<std::int32_t> line_lo(lo_len);
                std::vector<std::int32_t> line_hi(hi_len);
                for (std::size_t idx = b; idx < e; ++idx) {
                    const std::size_t o = idx / inner;
                    const std::size_t in_off = idx % inner;
                    const std::int16_t* s_base = input + o * n * inner + in_off;
                    for (std::size_t k = 0; k < n; ++k) line_in[k] = s_base[k * inner];
                    dwt_1d_cdf53_i16(line_in.data(), line_lo.data(), line_hi.data(), n, kind, mode);
                    std::int32_t* l_base = sb_a.data.data() + o * lo_len * inner + in_off;
                    std::int32_t* h_base = sb_d.data.data() + o * hi_len * inner + in_off;
                    for (std::size_t k = 0; k < lo_len; ++k) l_base[k * inner] = line_lo[k];
                    for (std::size_t k = 0; k < hi_len; ++k) h_base[k * inner] = line_hi[k];
                }
            });
        }
        current.push_back(std::move(sb_a));
        current.push_back(std::move(sb_d));
    }

    // Remaining axes operate in int32_t precision.
    for (std::size_t a_i = 1; a_i < axes.size(); ++a_i) {
        const std::size_t ax = axes[a_i];
        std::vector<WaveletSubband<std::int32_t>> next;
        next.reserve(current.size() * 2);
        for (const auto& sb : current) {
            const auto [lo_len, hi_len] = dwt_axis_lengths(sb.shape[ax], kind, mode);
            WaveletSubband<std::int32_t> sb_a{sb.key + 'a', sb.shape, {}};
            WaveletSubband<std::int32_t> sb_d{sb.key + 'd', sb.shape, {}};
            sb_a.shape[ax] = lo_len;
            sb_d.shape[ax] = hi_len;
            transform_axis_forward(
                sb.data.data(), sb.shape, ax, lo_len, hi_len, sb_a.data, sb_d.data,
                [kind, mode](const std::int32_t* in, std::int32_t* lo, std::int32_t* hi, std::size_t n) {
                    dwt_1d_cdf53_i32(in, lo, hi, n, kind, mode);
                });
            next.push_back(std::move(sb_a));
            next.push_back(std::move(sb_d));
        }
        current = std::move(next);
    }
    return current;
}

std::vector<WaveletSubband<std::int32_t>> dwt_nd_cdf53_i32(
    const std::int32_t* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer ND lifting requires CDF 5/3 wavelet");
    }
    validate_shape_axes(shape, axes);
    std::vector<WaveletSubband<std::int32_t>> current(1);
    current[0].key = "";
    current[0].shape.assign(shape.begin(), shape.end());
    current[0].data.assign(input, input + tensor_numel(shape));

    for (std::size_t ax : axes) {
        std::vector<WaveletSubband<std::int32_t>> next;
        next.reserve(current.size() * 2);
        for (const auto& sb : current) {
            const auto [lo_len, hi_len] = dwt_axis_lengths(sb.shape[ax], kind, mode);
            WaveletSubband<std::int32_t> sb_a{sb.key + 'a', sb.shape, {}};
            WaveletSubband<std::int32_t> sb_d{sb.key + 'd', sb.shape, {}};
            sb_a.shape[ax] = lo_len;
            sb_d.shape[ax] = hi_len;
            transform_axis_forward(
                sb.data.data(), sb.shape, ax, lo_len, hi_len, sb_a.data, sb_d.data,
                [kind, mode](const std::int32_t* in, std::int32_t* lo, std::int32_t* hi, std::size_t n) {
                    dwt_1d_cdf53_i32(in, lo, hi, n, kind, mode);
                });
            next.push_back(std::move(sb_a));
            next.push_back(std::move(sb_d));
        }
        current = std::move(next);
    }
    return current;
}

template <class T>
std::vector<T> idwt_nd(
    std::span<const WaveletSubband<T>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape) {
    if (axes.empty()) throw std::invalid_argument("idwt_nd requires non-empty axes");
    const std::size_t expected = std::size_t{1} << axes.size();
    if (subbands.size() != expected) {
        throw std::invalid_argument("idwt_nd subband count mismatch");
    }

    std::vector<WaveletSubband<T>> current(subbands.begin(), subbands.end());
    std::sort(current.begin(), current.end(), [](const auto& a, const auto& b) {
        return a.key < b.key;
    });
    for (const auto& sb : current) {
        if (sb.key.size() != axes.size()) {
            throw std::invalid_argument("idwt_nd subband key length mismatch");
        }
    }

    for (std::size_t a_i = axes.size(); a_i-- > 0;) {
        const std::size_t ax = axes[a_i];
        std::vector<WaveletSubband<T>> next;
        next.reserve(current.size() / 2);
        for (std::size_t i = 0; i < current.size(); i += 2) {
            const auto& sb_a = current[i];
            const auto& sb_d = current[i + 1];
            if (sb_a.key.back() != 'a' || sb_d.key.back() != 'd' ||
                sb_a.key.substr(0, a_i) != sb_d.key.substr(0, a_i)) {
                throw std::invalid_argument("idwt_nd missing or mismatched subband pair");
            }
            const std::size_t lo_len = sb_a.shape[ax];
            const std::size_t hi_len = sb_d.shape[ax];
            const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
            WaveletSubband<T> merged;
            merged.key = sb_a.key.substr(0, a_i);
            merged.shape = sb_a.shape;
            merged.shape[ax] = out_len;
            transform_axis_inverse<T, T>(
                sb_a.data.data(), sb_d.data.data(), sb_a.shape, ax, lo_len, hi_len, out_len,
                merged.data,
                [kind, mode](const T* lo, const T* hi, T* out, std::size_t ll, std::size_t hl, std::size_t ol) {
                    idwt_1d(lo, hi, out, ll, hl, ol, kind, mode);
                });
            next.push_back(std::move(merged));
        }
        current = std::move(next);
    }

    out_shape = std::move(current[0].shape);
    return std::move(current[0].data);
}

std::vector<std::int16_t> idwt_nd_cdf53_i16(
    std::span<const WaveletSubband<std::int32_t>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer ND lifting requires CDF 5/3 wavelet");
    }
    if (axes.empty()) throw std::invalid_argument("idwt_nd_cdf53_i16 requires non-empty axes");
    const std::size_t expected = std::size_t{1} << axes.size();
    if (subbands.size() != expected) {
        throw std::invalid_argument("idwt_nd_cdf53_i16 subband count mismatch");
    }

    std::vector<WaveletSubband<std::int32_t>> current(subbands.begin(), subbands.end());
    std::sort(current.begin(), current.end(), [](const auto& a, const auto& b) {
        return a.key < b.key;
    });

    for (std::size_t a_i = axes.size(); a_i-- > 1;) {
        const std::size_t ax = axes[a_i];
        std::vector<WaveletSubband<std::int32_t>> next;
        next.reserve(current.size() / 2);
        for (std::size_t i = 0; i < current.size(); i += 2) {
            const auto& sb_a = current[i];
            const auto& sb_d = current[i + 1];
            const std::size_t lo_len = sb_a.shape[ax];
            const std::size_t hi_len = sb_d.shape[ax];
            const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
            WaveletSubband<std::int32_t> merged{sb_a.key.substr(0, a_i), sb_a.shape, {}};
            merged.shape[ax] = out_len;
            transform_axis_inverse<std::int32_t, std::int32_t>(
                sb_a.data.data(), sb_d.data.data(), sb_a.shape, ax, lo_len, hi_len, out_len,
                merged.data,
                [kind, mode](const std::int32_t* lo, const std::int32_t* hi, std::int32_t* out,
                             std::size_t ll, std::size_t hl, std::size_t) {
                    idwt_1d_cdf53_i32(lo, hi, out, ll, hl, kind, mode);
                });
            next.push_back(std::move(merged));
        }
        current = std::move(next);
    }

    const std::size_t ax = axes[0];
    const auto& sb_a = current[0];
    const auto& sb_d = current[1];
    const std::size_t lo_len = sb_a.shape[ax];
    const std::size_t hi_len = sb_d.shape[ax];
    const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
    out_shape = sb_a.shape;
    out_shape[ax] = out_len;
    std::vector<std::int16_t> out;
    transform_axis_inverse<std::int32_t, std::int16_t>(
        sb_a.data.data(), sb_d.data.data(), sb_a.shape, ax, lo_len, hi_len, out_len, out,
        [kind, mode](const std::int32_t* lo, const std::int32_t* hi, std::int16_t* dst,
                     std::size_t ll, std::size_t hl, std::size_t) {
            idwt_1d_cdf53_i16(lo, hi, dst, ll, hl, kind, mode);
        });
    return out;
}

std::vector<std::int32_t> idwt_nd_cdf53_i32(
    std::span<const WaveletSubband<std::int32_t>> subbands,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape) {
    if (!wavelet_supports_integer(kind)) {
        throw std::invalid_argument("Integer ND lifting requires CDF 5/3 wavelet");
    }
    if (axes.empty()) throw std::invalid_argument("idwt_nd_cdf53_i32 requires non-empty axes");
    const std::size_t expected = std::size_t{1} << axes.size();
    if (subbands.size() != expected) {
        throw std::invalid_argument("idwt_nd_cdf53_i32 subband count mismatch");
    }

    std::vector<WaveletSubband<std::int32_t>> current(subbands.begin(), subbands.end());
    std::sort(current.begin(), current.end(), [](const auto& a, const auto& b) {
        return a.key < b.key;
    });

    for (std::size_t a_i = axes.size(); a_i-- > 0;) {
        const std::size_t ax = axes[a_i];
        std::vector<WaveletSubband<std::int32_t>> next;
        next.reserve(current.size() / 2);
        for (std::size_t i = 0; i < current.size(); i += 2) {
            const auto& sb_a = current[i];
            const auto& sb_d = current[i + 1];
            const std::size_t lo_len = sb_a.shape[ax];
            const std::size_t hi_len = sb_d.shape[ax];
            const std::size_t out_len = idwt_axis_length(lo_len, hi_len, kind, mode);
            WaveletSubband<std::int32_t> merged{sb_a.key.substr(0, a_i), sb_a.shape, {}};
            merged.shape[ax] = out_len;
            transform_axis_inverse<std::int32_t, std::int32_t>(
                sb_a.data.data(), sb_d.data.data(), sb_a.shape, ax, lo_len, hi_len, out_len,
                merged.data,
                [kind, mode](const std::int32_t* lo, const std::int32_t* hi, std::int32_t* out,
                             std::size_t ll, std::size_t hl, std::size_t) {
                    idwt_1d_cdf53_i32(lo, hi, out, ll, hl, kind, mode);
                });
            next.push_back(std::move(merged));
        }
        current = std::move(next);
    }

    out_shape = std::move(current[0].shape);
    return std::move(current[0].data);
}

template <class T>
WaveletDecomposition<T> wavedec_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    int level,
    WaveletMode mode) {
    validate_shape_axes(shape, axes);
    const std::size_t n_levels = (level < 0)
        ? dwt_max_level(shape, axes, kind)
        : static_cast<std::size_t>(level);

    WaveletDecomposition<T> out;
    out.approx_shape.assign(shape.begin(), shape.end());
    out.approx.assign(input, input + tensor_numel(shape));
    if (n_levels == 0) return out;

    std::vector<std::vector<WaveletSubband<T>>> fine_to_coarse;
    fine_to_coarse.reserve(n_levels);
    for (std::size_t lv = 0; lv < n_levels; ++lv) {
        auto bands = dwt_nd(out.approx.data(), out.approx_shape, axes, kind, mode);
        out.approx_shape = std::move(bands[0].shape);
        out.approx = std::move(bands[0].data);
        std::vector<WaveletSubband<T>> dets;
        dets.reserve(bands.size() - 1);
        for (std::size_t b = 1; b < bands.size(); ++b) {
            dets.push_back(std::move(bands[b]));
        }
        fine_to_coarse.push_back(std::move(dets));
    }

    out.details.reserve(n_levels);
    for (auto it = fine_to_coarse.rbegin(); it != fine_to_coarse.rend(); ++it) {
        out.details.push_back(std::move(*it));
    }
    return out;
}

template <class T>
std::vector<T> waverec_nd(
    const WaveletDecomposition<T>& decomp,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    WaveletMode mode,
    std::vector<std::size_t>& out_shape) {
    if (axes.empty()) throw std::invalid_argument("waverec_nd requires non-empty axes");
    std::vector<T> cur = decomp.approx;
    std::vector<std::size_t> cur_shape = decomp.approx_shape;
    const std::string approx_key(axes.size(), 'a');
    const std::string diag_key(axes.size(), 'd');

    for (const auto& dets : decomp.details) {
        if (!wavelet_is_lifting(kind) || mode == WaveletMode::periodization) {
            // Find the diagonal band (all 'd's along transformed axes) to match approx extent
            // in case the parent axis was odd-sized and idwt yielded 1 extra sample.
            const WaveletSubband<T>* diag_sb = nullptr;
            for (const auto& sb : dets) {
                if (sb.key == diag_key) {
                    diag_sb = &sb;
                    break;
                }
            }
            if (diag_sb) {
                std::vector<std::size_t> target_shape = cur_shape;
                bool needs_crop = false;
                for (std::size_t ax : axes) {
                    if (cur_shape[ax] > diag_sb->shape[ax]) {
                        target_shape[ax] = diag_sb->shape[ax];
                        needs_crop = true;
                    }
                }
                if (needs_crop) {
                    cur = crop_tensor_front(cur.data(), cur_shape, target_shape);
                    cur_shape = std::move(target_shape);
                }
            }
        }

        std::vector<WaveletSubband<T>> level_bands;
        level_bands.reserve(dets.size() + 1);
        level_bands.push_back(WaveletSubband<T>{approx_key, cur_shape, std::move(cur)});
        for (const auto& sb : dets) {
            level_bands.push_back(sb);
        }
        cur = idwt_nd<T>(level_bands, axes, kind, mode, cur_shape);
    }

    out_shape = std::move(cur_shape);
    return cur;
}

template <class T>
std::vector<std::vector<WaveletSubband<T>>> swt_nd(
    const T* input,
    std::span<const std::size_t> shape,
    std::span<const std::size_t> axes,
    WaveletKind kind,
    int level,
    int start_level) {
    validate_shape_axes(shape, axes);
    if (level < 1) throw std::invalid_argument("swt level must be >= 1");
    if (start_level < 0) throw std::invalid_argument("swt start_level must be >= 0");
    if (level > std::numeric_limits<std::size_t>::digits - start_level) {
        throw std::invalid_argument("swt dilation exceeds the supported index range");
    }
    if (axes.size() > 2) throw std::invalid_argument("swt supports 1D and 2D transforms");

    const auto dlo = wavelet_dec_lo(kind);
    const auto dhi = wavelet_dec_hi(kind);

    std::vector<std::vector<WaveletSubband<T>>> result(static_cast<std::size_t>(level));
    const T* approx = input;
    for (int lv = 0; lv < level; ++lv) {
        const std::size_t dilation = std::size_t{1} << static_cast<unsigned>(start_level + lv);
        auto& stage = result[static_cast<std::size_t>(level - 1 - lv)];
        stage.resize(1);
        stage[0].shape.assign(shape.begin(), shape.end());

        for (std::size_t ax : axes) {
            const std::size_t n = shape[ax];
            const std::size_t step = dilation % n;
            std::vector<WaveletSubband<T>> next;
            next.reserve(stage.size() * 2);
            for (const auto& sb : stage) {
                WaveletSubband<T> sb_a{sb.key + 'a', sb.shape, {}};
                WaveletSubband<T> sb_d{sb.key + 'd', sb.shape, {}};
                transform_axis_forward(
                    sb.key.empty() ? approx : sb.data.data(), sb.shape, ax, n, n, sb_a.data, sb_d.data,
                    [step, dlo, dhi](const T* in, T* lo, T* hi, std::size_t len) {
                        swt_line_1d(in, lo, hi, len, step, dlo, dhi);
                    });
                next.push_back(std::move(sb_a));
                next.push_back(std::move(sb_d));
            }
            stage = std::move(next);
        }

        approx = stage[0].data.data();
    }
    return result;
}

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
    bool convert2ycbcr,
    bool rescale_sigma,
    const double* channel_sigmas) {
    if (spatial_shape.empty() || channels == 0 || channels > 16 || levels < 0 || levels > 20) {
        return false;
    }
    std::size_t spatial_count = 1;
    for (std::size_t d : spatial_shape) {
        if (d == 0 || d > 1000000 || spatial_count > 16000000 / d) return false;
        spatial_count *= d;
    }
    if (convert2ycbcr && channels != 3) return false;
    const std::size_t total = spatial_count * channels;
    if (!std::all_of(image, image + total, [](T v) { return std::isfinite(v); })) return false;

    if (levels == 0) {
        if (automatic_sigma) return false;
        std::copy_n(image, total, out);
        return true;
    }

    const std::size_t flen = wavelet_filter_length(kind);
    std::vector<std::size_t> axes(spatial_shape.size());
    std::iota(axes.begin(), axes.end(), std::size_t{0});
    {
        std::vector<std::size_t> cur_dims(spatial_shape.begin(), spatial_shape.end());
        for (int lv = 0; lv < levels; ++lv) {
            for (std::size_t& d : cur_dims) {
                if (d < flen - 1) return false;
                d = (wavelet_is_lifting(kind)) ? ((d + 1) / 2) : ((d + flen - 1) / 2);
            }
        }
    }

    std::vector<T> ycbcr_buf;
    const T* src_ptr = image;
    std::vector<double> ch_sigmas(channels, sigma);
    if (channel_sigmas != nullptr) {
        for (std::size_t c = 0; c < channels; ++c) ch_sigmas[c] = channel_sigmas[c];
    }
    if (!automatic_sigma) {
        for (std::size_t c = 0; c < channels; ++c) {
            if (!std::isfinite(ch_sigmas[c]) || ch_sigmas[c] < 0.0) return false;
        }
    }

    if (convert2ycbcr) {
        ycbcr_buf.resize(total);
        const PixelType pt = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
        color_transform_into(image, ycbcr_buf.data(), spatial_count, pt, ColorTransform::rgb2ycbcr);
        src_ptr = ycbcr_buf.data();
        if (!automatic_sigma && rescale_sigma) {
            // Matrix rows for rgb2ycbcr matching scikit-image ycbcr_from_rgb.
            constexpr double m[3][3] = {
                {65.481, 128.553, 24.966},
                {-37.797, -74.203, 112.0},
                {112.0, -93.786, -18.214}
            };
            const double v0 = ch_sigmas[0] * ch_sigmas[0];
            const double v1 = ch_sigmas[1] * ch_sigmas[1];
            const double v2 = ch_sigmas[2] * ch_sigmas[2];
            for (std::size_t c = 0; c < 3; ++c) {
                ch_sigmas[c] = std::sqrt(m[c][0] * m[c][0] * v0 +
                                         m[c][1] * m[c][1] * v1 +
                                         m[c][2] * m[c][2] * v2);
            }
        }
    }

    std::vector<T> denoised_buf(convert2ycbcr ? total : 0);
    T* dst_ptr = convert2ycbcr ? denoised_buf.data() : out;

    const int total_workers = get_num_threads();
    const int ch_workers = (channels > 1 && total_workers > 1)
        ? std::min(total_workers, static_cast<int>(channels))
        : 1;

    std::atomic<bool> ok{true};
    const std::string diag_key(axes.size(), 'd');
    detail::partition(channels, ch_workers, [&](std::size_t ch_begin, std::size_t ch_end, std::size_t) {
        std::vector<T> plane(spatial_count);
        for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
            if (!ok.load(std::memory_order_relaxed)) return;
            for (std::size_t p = 0; p < spatial_count; ++p) {
                plane[p] = src_ptr[p * channels + ch];
            }

            double ch_min = 0.0;
            double ch_scale = 1.0;
            double cur_sigma = ch_sigmas[ch];
            if (convert2ycbcr) {
                const auto [mn_it, mx_it] = std::minmax_element(plane.begin(), plane.end());
                ch_min = static_cast<double>(*mn_it);
                ch_scale = static_cast<double>(*mx_it) - ch_min;
                if (ch_scale == 0.0) {
                    for (std::size_t p = 0; p < spatial_count; ++p) {
                        dst_ptr[p * channels + ch] = plane[p];
                    }
                    continue;
                }
                for (T& v : plane) v = static_cast<T>((static_cast<double>(v) - ch_min) / ch_scale);
                if (!automatic_sigma) cur_sigma /= ch_scale;
            }

            auto decomp = wavedec_nd(plane.data(), spatial_shape, axes, kind, levels, WaveletMode::symmetric);
            double noise = cur_sigma;
            if (automatic_sigma) {
                const auto& finest = decomp.details.back();
                const WaveletSubband<T>* diag = nullptr;
                for (const auto& sb : finest) {
                    if (sb.key == diag_key) {
                        diag = &sb;
                        break;
                    }
                }
                if (!diag) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                noise = compute_noise_median(diag->data);
            }
            if (!std::isfinite(noise) || (soft && noise == 0.0)) {
                // A constant plane has no nonzero detail from which to estimate noise.
                if (std::all_of(plane.begin(), plane.end(), [&](T x) { return x == plane.front(); })) {
                    for (std::size_t p = 0; p < spatial_count; ++p)
                        dst_ptr[p * channels + ch] = plane[p];
                    continue;
                }
                ok.store(false, std::memory_order_relaxed);
                return;
            }

            const double universal = noise * std::sqrt(2.0 * std::log(static_cast<double>(spatial_count)));
            for (auto& lvl_dets : decomp.details) {
                for (auto& sb : lvl_dets) {
                    apply_wavelet_threshold(sb.data, noise, universal, soft, bayes);
                }
            }

            std::vector<std::size_t> rec_shape;
            auto rec = waverec_nd(decomp, axes, kind, WaveletMode::symmetric, rec_shape);
            if (!std::equal(rec_shape.begin(), rec_shape.end(), spatial_shape.begin(), spatial_shape.end())) {
                rec = crop_tensor_front(rec.data(), rec_shape, spatial_shape);
            }

            if (convert2ycbcr) {
                for (std::size_t p = 0; p < spatial_count; ++p) {
                    dst_ptr[p * channels + ch] = static_cast<T>(static_cast<double>(rec[p]) * ch_scale + ch_min);
                }
            } else {
                for (std::size_t p = 0; p < spatial_count; ++p) {
                    dst_ptr[p * channels + ch] = rec[p];
                }
            }
        }
    });

    if (!ok.load(std::memory_order_relaxed)) return false;
    if (convert2ycbcr) {
        const PixelType pt = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
        color_transform_into(denoised_buf.data(), out, spatial_count, pt, ColorTransform::ycbcr2rgb);
    }
    return true;
}

#define SLIMCV_WAVELETS_INSTANTIATE(T) \
    template std::vector<WaveletSubband<T>> dwt_nd(const T*, std::span<const std::size_t>, std::span<const std::size_t>, WaveletKind, WaveletMode); \
    template std::vector<T> idwt_nd(std::span<const WaveletSubband<T>>, std::span<const std::size_t>, WaveletKind, WaveletMode, std::vector<std::size_t>&); \
    template WaveletDecomposition<T> wavedec_nd(const T*, std::span<const std::size_t>, std::span<const std::size_t>, WaveletKind, int, WaveletMode); \
    template std::vector<T> waverec_nd(const WaveletDecomposition<T>&, std::span<const std::size_t>, WaveletKind, WaveletMode, std::vector<std::size_t>&); \
    template std::vector<std::vector<WaveletSubband<T>>> swt_nd(const T*, std::span<const std::size_t>, std::span<const std::size_t>, WaveletKind, int, int); \
    template bool denoise_wavelet_nd(const T*, T*, std::span<const std::size_t>, std::size_t, WaveletKind, int, double, bool, bool, bool, bool, bool, const double*)

SLIMCV_WAVELETS_INSTANTIATE(float);
SLIMCV_WAVELETS_INSTANTIATE(double);
#undef SLIMCV_WAVELETS_INSTANTIATE

}  // namespace slimcv
