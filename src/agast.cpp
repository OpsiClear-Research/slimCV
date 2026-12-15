#include <slimcv/agast.hpp>
#include <slimcv/runtime.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

constexpr int kRing16Dy[16] = {
    0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
constexpr int kRing16Dx[16] = {
    3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

constexpr int kRing12dDy[12] = {
    0, 1, 2, 3, 2, 1, 0, -1, -2, -3, -2, -1};
constexpr int kRing12dDx[12] = {
    3, 2, 1, 0, -1, -2, -3, -2, -1, 0, 1, 2};

constexpr int kRing12sDy[12] = {
    0, 1, 2, 2, 2, 1, 0, -1, -2, -2, -2, -1};
constexpr int kRing12sDx[12] = {
    2, 2, 1, 0, -1, -2, -2, -2, -1, 0, 1, 2};

constexpr int kRing8Dy[8] = {
    0, 1, 1, 1, 0, -1, -1, -1};
constexpr int kRing8Dx[8] = {
    1, 1, 0, -1, -1, -1, 0, 1};

constexpr detail::Id3Node kId3Agast7_12[234] = {
    {0,1,106,134}, {5,2,42,58}, {1,3,30,30}, {2,4,19,19}, {3,5,11,11}, {4,6,8,8}, {6,-2,7,7}, {11,-2,-1,-1},
    {9,9,-1,-1}, {10,10,-1,-1}, {11,-2,-1,-1}, {8,12,-1,-1}, {9,13,-1,-1}, {10,14,-1,-1}, {7,15,18,18}, {11,-2,16,16},
    {4,17,-1,-1}, {6,-2,-1,-1}, {11,-2,-1,-1}, {7,20,-1,-1}, {8,21,-1,-1}, {9,22,-1,-1}, {6,23,28,28}, {10,24,26,26},
    {11,-2,25,25}, {4,-2,-1,-1}, {3,27,-1,-1}, {4,-2,-1,-1}, {10,29,-1,-1}, {11,-2,-1,-1}, {6,31,-1,-1}, {7,32,-1,-1},
    {8,33,-1,-1}, {9,34,39,39}, {4,35,37,37}, {10,-2,36,36}, {3,-2,-1,-1}, {10,38,-1,-1}, {11,-2,-1,-1}, {2,40,-1,-1},
    {3,41,-1,-1}, {4,-2,-1,-1}, {10,43,-1,-1}, {11,44,-1,-1}, {1,45,54,54}, {9,46,51,51}, {2,47,49,49}, {8,-2,48,48},
    {3,-2,-1,-1}, {7,50,-1,-1}, {8,-2,-1,-1}, {2,52,-1,-1}, {3,53,-1,-1}, {4,-2,-1,-1}, {6,55,-1,-1}, {7,56,-1,-1},
    {8,57,-1,-1}, {9,-2,-1,-1}, {8,59,75,86}, {1,60,65,70}, {10,61,-1,-1}, {11,62,-1,-1}, {9,63,51,51}, {2,-2,64,64},
    {7,-2,-1,-1}, {6,66,-1,-1}, {7,67,-1,-1}, {9,68,-1,-1}, {10,69,-1,-1}, {11,-2,-1,-1}, {6,66,-1,71}, {2,-1,-1,72},
    {3,-1,-1,73}, {4,-1,-1,74}, {7,-1,-1,-2}, {1,76,-1,82}, {2,77,-1,-1}, {3,78,-1,-1}, {10,79,-1,-1}, {11,80,-1,-1},
    {4,-2,81,81}, {9,-2,-1,-1}, {2,-1,-1,83}, {3,-1,-1,84}, {4,-1,-1,85}, {6,-1,-1,74}, {3,87,95,99}, {10,88,-1,90},
    {1,89,-1,-1}, {2,79,-1,-1}, {6,-1,-1,91}, {7,-1,-1,92}, {9,-1,-1,93}, {4,94,94,-2}, {11,-1,-1,-2}, {6,-1,-1,96},
    {7,-1,-1,97}, {9,-1,-1,98}, {10,-1,-1,93}, {6,-1,-1,100}, {7,-1,-1,101}, {4,102,102,104}, {9,-1,-1,103}, {10,-1,-1,94},
    {9,105,105,-2}, {2,-1,-1,-2}, {5,107,-1,123}, {6,108,-1,-1}, {7,109,-1,-1}, {4,110,119,119}, {8,111,116,116}, {3,112,114,114},
    {9,-2,113,113}, {2,-2,-1,-1}, {9,115,-1,-1}, {10,-2,-1,-1}, {1,117,-1,-1}, {2,118,-1,-1}, {3,-2,-1,-1}, {8,120,-1,-1},
    {9,121,-1,-1}, {10,122,-1,-1}, {11,-2,-1,-1}, {6,-1,-1,124}, {7,-1,-1,125}, {4,126,126,127}, {8,-1,-1,102}, {8,128,128,131},
    {1,-1,-1,129}, {2,-1,-1,130}, {3,-1,-1,-2}, {3,132,132,104}, {9,-1,-1,133}, {10,-1,-1,-2}, {5,135,181,194}, {8,136,154,163},
    {3,137,140,145}, {6,138,-1,-1}, {7,139,-1,-1}, {4,112,120,120}, {6,141,-1,-1}, {7,142,-1,-1}, {9,143,-1,-1}, {10,144,-1,-1},
    {4,-2,122,122}, {10,146,-1,149}, {6,147,-1,-1}, {7,148,-1,-1}, {9,144,-1,-1}, {1,-1,-1,150}, {2,-1,-1,151}, {11,-1,-1,152},
    {4,153,153,-2}, {9,-1,-1,-2}, {1,155,-1,160}, {2,156,-1,-1}, {3,157,-1,-1}, {4,158,-1,-1}, {6,159,-1,-1}, {7,-2,-1,-1},
    {2,-1,-1,161}, {3,-1,-1,162}, {10,-1,-1,151}, {1,164,172,173}, {6,165,-1,168}, {2,166,-1,-1}, {3,167,-1,-1}, {4,159,-1,-1},
    {7,-1,-1,169}, {9,-1,-1,170}, {10,-1,-1,171}, {11,-1,-1,-2}, {6,-1,-1,168}, {10,-1,-1,174}, {11,-1,-1,175}, {9,176,176,179},
    {2,-1,-1,177}, {3,-1,-1,178}, {4,-1,-1,-2}, {2,180,180,-2}, {7,-1,-1,-2}, {10,-1,-1,182}, {11,-1,-1,183}, {1,184,184,188},
    {6,-1,-1,185}, {7,-1,-1,186}, {8,-1,-1,187}, {9,-1,-1,-2}, {9,176,176,189}, {2,190,190,192}, {7,-1,-1,191}, {8,-1,-1,-2},
    {8,193,193,-2}, {3,-1,-1,-2}, {1,195,195,207}, {6,-1,-1,196}, {7,-1,-1,197}, {8,-1,-1,198}, {9,199,199,202}, {2,-1,-1,200},
    {3,-1,-1,201}, {4,-1,-1,-2}, {4,203,203,205}, {10,-1,-1,204}, {11,-1,-1,-2}, {10,206,206,-2}, {3,-1,-1,-2}, {2,208,208,219},
    {7,-1,-1,209}, {8,-1,-1,210}, {9,-1,-1,211}, {6,212,212,214}, {10,-1,-1,213}, {11,-1,-1,-2}, {10,215,215,217}, {3,-1,-1,216},
    {4,-1,-1,-2}, {11,218,218,-2}, {4,-1,-1,-2}, {3,220,220,228}, {8,-1,-1,221}, {9,-1,-1,222}, {10,-1,-1,223}, {7,224,224,225},
    {11,-1,-1,-2}, {11,226,226,-2}, {4,-1,-1,227}, {6,-1,-1,-2}, {4,229,229,232}, {9,-1,-1,230}, {10,-1,-1,231}, {11,-1,-1,-2},
    {6,233,233,-2}, {11,-1,-1,-2},
};

constexpr detail::Id3Node kId3Agast5_8[86] = {
    {0,1,40,51}, {3,2,14,21}, {1,3,9,9}, {2,4,6,6}, {4,-2,5,5}, {7,-2,-1,-1}, {5,7,-1,-1}, {6,8,-1,-1},
    {7,-2,-1,-1}, {4,10,-1,-1}, {5,11,-1,-1}, {6,12,-1,-1}, {7,-2,13,13}, {2,-2,-1,-1}, {6,15,-1,-1}, {7,16,-1,-1},
    {1,17,19,19}, {5,-2,18,18}, {2,-2,-1,-1}, {4,20,-1,-1}, {5,-2,-1,-1}, {5,22,26,30}, {6,23,-1,-1}, {7,24,-1,-1},
    {1,-2,25,25}, {4,-2,-1,-1}, {1,27,-1,-1}, {2,28,-1,-1}, {6,29,-1,-1}, {7,-2,-1,-1}, {2,31,35,37}, {6,32,-1,33},
    {1,29,-1,-1}, {4,-1,-1,34}, {7,-1,-1,-2}, {4,-1,-1,36}, {6,-1,-1,34}, {4,-1,-1,38}, {6,39,39,-2}, {1,-1,-1,-2},
    {3,41,-1,48}, {4,42,-1,-1}, {5,43,-1,-1}, {2,44,46,46}, {6,-2,45,45}, {1,-2,-1,-1}, {6,47,-1,-1}, {7,-2,-1,-1},
    {4,-1,-1,49}, {5,-1,-1,50}, {2,36,36,38}, {3,52,67,74}, {5,53,60,63}, {2,54,55,56}, {4,44,-1,-1}, {4,46,-1,-1},
    {6,57,-1,58}, {4,47,-1,-1}, {1,-1,-1,59}, {7,-1,-1,-2}, {1,-1,-1,61}, {2,-1,-1,62}, {6,-1,-1,59}, {6,-1,-1,64},
    {7,-1,-1,65}, {1,66,66,-2}, {4,-1,-1,-2}, {6,-1,-1,68}, {7,-1,-1,69}, {1,70,70,72}, {4,-1,-1,71}, {5,-1,-1,-2},
    {5,73,73,-2}, {2,-1,-1,-2}, {1,75,75,80}, {4,-1,-1,76}, {5,-1,-1,77}, {6,-1,-1,78}, {7,79,79,-2}, {2,-1,-1,-2},
    {2,81,81,84}, {5,-1,-1,82}, {6,-1,-1,83}, {7,-1,-1,-2}, {4,85,85,-2}, {7,-1,-1,-2},
};

template <typename T>
double compute_ast_score(const T* center, const int* offsets, int ring_len, int arc_len) noexcept {
    double diff[16];
    const double cp = static_cast<double>(*center);
    for (int k = 0; k < ring_len; ++k) {
        diff[k] = static_cast<double>(center[offsets[k]]) - cp;
    }

    double best_bright = -std::numeric_limits<double>::infinity();
    double best_dark = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < ring_len; ++s) {
        double min_b = diff[s];
        double min_d = -diff[s];
        for (int j = 1; j < arc_len; ++j) {
            const double d = diff[(s + j < ring_len) ? (s + j) : (s + j - ring_len)];
            min_b = std::min(min_b, d);
            min_d = std::min(min_d, -d);
        }
        best_bright = std::max(best_bright, min_b);
        best_dark = std::max(best_dark, min_d);
    }

    const double raw = std::max(best_bright, best_dark);
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return std::max(0.0, raw - 1.0);
    } else {
        return std::max(0.0, raw);
    }
}

template <typename T>
bool ast_accept(const T* center, const int* offsets, int ring_len, int arc_len,
                const detail::Id3Node* tree, double threshold) noexcept {
    const double cp = static_cast<double>(*center);
    const double hi = cp + threshold;
    const double lo = cp - threshold;

    if (tree != nullptr) {
        return detail::eval_id3_dag(tree, [&](int k) noexcept -> int {
            const double v = static_cast<double>(center[offsets[k]]);
            return (v > hi) ? 1 : ((v < lo) ? -1 : 0);
        });
    }

    int bright_run = 0;
    int dark_run = 0;
    const int limit = 2 * ring_len;
    for (int k = 0; k < limit; ++k) {
        const double v = static_cast<double>(center[offsets[k % ring_len]]);
        bright_run = (v > hi) ? (bright_run + 1) : 0;
        dark_run = (v < lo) ? (dark_run + 1) : 0;
        if (bright_run >= arc_len || dark_run >= arc_len) {
            return true;
        }
    }
    return false;
}

struct DetectorSpec {
    const int* dy;
    const int* dx;
    int ring_len;
    int arc_len;
    int border;
    const detail::Id3Node* tree;
};

template <typename T>
CornerKeypointsResult detect_ast_impl(
    const T* image, std::size_t rows, std::size_t cols,
    const DetectorSpec& spec, double threshold, bool nonmax_suppression) {
    CornerKeypointsResult result;
    const std::size_t min_dim = static_cast<std::size_t>(spec.border) * 2 + 1;
    if (rows < min_dim || cols < min_dim) {
        return result;
    }

    if constexpr (std::is_same_v<T, std::uint8_t>) {
        if (threshold >= 255.0) {
            return result;
        }
    }

    const int height = static_cast<int>(rows);
    const int width = static_cast<int>(cols);
    int offsets[16]{};
    for (int k = 0; k < spec.ring_len; ++k) {
        offsets[k] = spec.dy[k] * width + spec.dx[k];
    }

    std::vector<double> scores;
    if (nonmax_suppression) {
        scores.assign(rows * cols, -1.0);
    }
    struct Candidate {
        int r;
        int c;
        double score;
    };
    std::vector<Candidate> candidates;

    const double eff_thresh = std::is_same_v<T, std::uint8_t>
        ? std::floor(threshold)
        : threshold;

#ifdef SLIMCV_AVX2
    const bool use_avx2 = std::is_same_v<T, std::uint8_t>
        && spec.ring_len == 16 && has_avx2();
#endif

    for (int r = spec.border; r < height - spec.border; ++r) {
        const T* row_ptr = image + static_cast<std::size_t>(r) * width;
        int c = spec.border;

#ifdef SLIMCV_AVX2
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            if (use_avx2) {
                const std::uint8_t t_u8 = static_cast<std::uint8_t>(eff_thresh);
                for (; c + 16 <= width - spec.border; c += 16) {
                    std::uint16_t mask = simd::fast_u8_bitmask_16_avx2(
                        row_ptr + c, width, t_u8, spec.arc_len);
                    while (mask != 0) {
                        const int bit = std::countr_zero(mask);
                        const int col = c + bit;
                        const double sc = compute_ast_score(
                            row_ptr + col, offsets, spec.ring_len, spec.arc_len);
                        if (nonmax_suppression) {
                            scores[static_cast<std::size_t>(r) * width + col] = sc;
                        }
                        candidates.push_back({r, col, sc});
                        mask &= static_cast<std::uint16_t>(mask - 1);
                    }
                }
            }
        }
#endif

        for (; c < width - spec.border; ++c) {
            const T* center = row_ptr + c;
            if (ast_accept(center, offsets, spec.ring_len, spec.arc_len, spec.tree, eff_thresh)) {
                const double sc = compute_ast_score(
                    center, offsets, spec.ring_len, spec.arc_len);
                if (nonmax_suppression) {
                    scores[static_cast<std::size_t>(r) * width + c] = sc;
                }
                candidates.push_back({r, c, sc});
            }
        }
    }

    if (!nonmax_suppression) {
        result.count = candidates.size();
        result.keypoints.reserve(result.count * 2);
        result.responses.reserve(result.count);
        for (const auto& cand : candidates) {
            result.keypoints.push_back(static_cast<double>(cand.r));
            result.keypoints.push_back(static_cast<double>(cand.c));
            result.responses.push_back(cand.score);
        }
        return result;
    }

    for (const auto& cand : candidates) {
        const std::size_t idx = static_cast<std::size_t>(cand.r) * width + cand.c;
        const double s = cand.score;
        const double* prev = scores.data() + idx - width;
        const double* curr = scores.data() + idx;
        const double* next = scores.data() + idx + width;
        if (s > prev[-1] && s > prev[0] && s > prev[1] &&
            s > curr[-1] && s >= curr[1] &&
            s >= next[-1] && s >= next[0] && s >= next[1]) {
            result.keypoints.push_back(static_cast<double>(cand.r));
            result.keypoints.push_back(static_cast<double>(cand.c));
            result.responses.push_back(s);
        }
    }
    result.count = result.responses.size();
    return result;
}

CornerKeypointsResult dispatch_ast(
    const void* image, std::size_t rows, std::size_t cols, PixelType type,
    const DetectorSpec& spec, double threshold, bool nonmax_suppression) {
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw std::invalid_argument("threshold must be finite and non-negative");
    }
    if (rows == 0 || cols == 0) {
        return {};
    }
    if (!image) {
        throw std::invalid_argument("image pointer must not be null");
    }

    switch (type) {
        case PixelType::uint8:
            return detect_ast_impl(
                static_cast<const std::uint8_t*>(image), rows, cols, spec, threshold, nonmax_suppression);
        case PixelType::float32:
            return detect_ast_impl(
                static_cast<const float*>(image), rows, cols, spec, threshold, nonmax_suppression);
        case PixelType::float64:
            return detect_ast_impl(
                static_cast<const double*>(image), rows, cols, spec, threshold, nonmax_suppression);
        default:
            throw std::invalid_argument("FAST/AGAST supports uint8, float32, and float64 images");
    }
}

}  // namespace

CornerKeypointsResult fast_detect(
    const void* image, std::size_t rows, std::size_t cols, PixelType type,
    double threshold, bool nonmax_suppression, int n) {
    if (n < 1 || n > 16) {
        throw std::invalid_argument("n must be between 1 and 16");
    }
    const detail::Id3Node* tree = nullptr;
    if (n == 9) tree = detail::kId3Fast9;
    else if (n == 12) tree = detail::kId3Fast12;
    const DetectorSpec spec{kRing16Dy, kRing16Dx, 16, n, 3, tree};
    return dispatch_ast(image, rows, cols, type, spec, threshold, nonmax_suppression);
}

CornerKeypointsResult agast_detect(
    const void* image, std::size_t rows, std::size_t cols, PixelType type,
    double threshold, bool nonmax_suppression, AgastType agast_type) {
    DetectorSpec spec{};
    switch (agast_type) {
        case AgastType::agast_5_8:
            spec = {kRing8Dy, kRing8Dx, 8, 5, 1, kId3Agast5_8};
            break;
        case AgastType::agast_7_12d:
            spec = {kRing12dDy, kRing12dDx, 12, 7, 3, kId3Agast7_12};
            break;
        case AgastType::agast_7_12s:
            spec = {kRing12sDy, kRing12sDx, 12, 7, 2, kId3Agast7_12};
            break;
        case AgastType::oast_9_16:
            spec = {kRing16Dy, kRing16Dx, 16, 9, 3, detail::kId3Fast9};
            break;
    }
    return dispatch_ast(image, rows, cols, type, spec, threshold, nonmax_suppression);
}

}  // namespace slimcv
