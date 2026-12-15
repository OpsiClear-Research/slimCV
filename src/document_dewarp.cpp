#include "slimcv/document_dewarp.hpp"

#include "slimcv/canny.hpp"
#include "slimcv/contours_snic.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace slimcv {
namespace {

constexpr double kPi = 3.14159265358979323846;

double read_pixel_double(const void* data, PixelType type, std::size_t idx) {
    switch (type) {
        case PixelType::boolean:
            return static_cast<double>(static_cast<const std::uint8_t*>(data)[idx] != 0);
        case PixelType::uint8:
            return static_cast<double>(static_cast<const std::uint8_t*>(data)[idx]);
        case PixelType::int8:
            return static_cast<double>(static_cast<const std::int8_t*>(data)[idx]);
        case PixelType::uint16:
            return static_cast<double>(static_cast<const std::uint16_t*>(data)[idx]);
        case PixelType::int16:
            return static_cast<double>(static_cast<const std::int16_t*>(data)[idx]);
        case PixelType::uint32:
            return static_cast<double>(static_cast<const std::uint32_t*>(data)[idx]);
        case PixelType::int32:
            return static_cast<double>(static_cast<const std::int32_t*>(data)[idx]);
        case PixelType::uint64:
            return static_cast<double>(static_cast<const std::uint64_t*>(data)[idx]);
        case PixelType::int64:
            return static_cast<double>(static_cast<const std::int64_t*>(data)[idx]);
        case PixelType::float32:
            return static_cast<double>(static_cast<const float*>(data)[idx]);
        case PixelType::float64:
            return static_cast<const double*>(data)[idx];
    }
    throw std::invalid_argument("unsupported PixelType");
}

void validate_image_args(
    const void* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels) {
    if (!image) {
        throw std::invalid_argument("image pointer must not be null");
    }
    if (height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("image dimensions and channels must be non-empty");
    }
}

std::vector<double> extract_normalized_luminance(
    const void* image,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double& out_min,
    double& out_max) {
    const std::size_t n = height * width;
    std::vector<double> lum(n, 0.0);
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < n; ++i) {
        double v = 0.0;
        const std::size_t base = i * channels;
        if (channels == 1) {
            v = read_pixel_double(image, type, base);
        } else if (channels == 2) {
            const double c0 = read_pixel_double(image, type, base);
            const double c1 = read_pixel_double(image, type, base + 1);
            v = 0.5 * (c0 + c1);
        } else {
            const double r = read_pixel_double(image, type, base);
            const double g = read_pixel_double(image, type, base + 1);
            const double b = read_pixel_double(image, type, base + 2);
            v = 0.299 * r + 0.587 * g + 0.114 * b;
        }
        if (!std::isfinite(v)) {
            throw std::invalid_argument("image must contain only finite values");
        }
        lum[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }

    out_min = min_v;
    out_max = max_v;
    const double span = max_v - min_v;
    if (span > 1e-12) {
        const double inv = 1.0 / span;
        for (double& v : lum) {
            v = (v - min_v) * inv;
        }
    } else {
        std::fill(lum.begin(), lum.end(), 0.0);
    }
    return lum;
}

double compute_otsu_threshold(const std::vector<double>& lum01) {
    constexpr int kBins = 256;
    std::array<std::size_t, kBins> hist{};
    for (double v : lum01) {
        const double clamped = std::clamp(v, 0.0, 1.0);
        const int b = std::min(kBins - 1, static_cast<int>(clamped * (kBins - 1) + 0.5));
        ++hist[static_cast<std::size_t>(b)];
    }
    const double total = static_cast<double>(lum01.size());
    if (total <= 0.0) return 0.5;

    double sum_all = 0.0;
    for (int i = 0; i < kBins; ++i) {
        sum_all += static_cast<double>(i) * static_cast<double>(hist[static_cast<std::size_t>(i)]);
    }

    double sum_bg = 0.0;
    double w_bg = 0.0;
    double best_var = -1.0;
    int best_t = 127;
    for (int t = 0; t < kBins - 1; ++t) {
        w_bg += static_cast<double>(hist[static_cast<std::size_t>(t)]);
        if (w_bg <= 0.0) continue;
        const double w_fg = total - w_bg;
        if (w_fg <= 0.0) break;
        sum_bg += static_cast<double>(t) * static_cast<double>(hist[static_cast<std::size_t>(t)]);
        const double m_bg = sum_bg / w_bg;
        const double m_fg = (sum_all - sum_bg) / w_fg;
        const double diff = m_bg - m_fg;
        const double var_between = w_bg * w_fg * diff * diff;
        if (var_between > best_var) {
            best_var = var_between;
            best_t = t;
        }
    }
    return (static_cast<double>(best_t) + 0.5) / static_cast<double>(kBins - 1);
}

std::vector<double> compute_integral(const std::vector<double>& img, std::size_t h, std::size_t w) {
    const std::size_t iw = w + 1;
    std::vector<double> integ((h + 1) * iw, 0.0);
    for (std::size_t r = 0; r < h; ++r) {
        double row_sum = 0.0;
        const double* src = img.data() + r * w;
        const double* prev = integ.data() + r * iw;
        double* dst = integ.data() + (r + 1) * iw;
        for (std::size_t c = 0; c < w; ++c) {
            row_sum += src[c];
            dst[c + 1] = prev[c + 1] + row_sum;
        }
    }
    return integ;
}

std::vector<double> box_mean_from_integral(
    const std::vector<double>& integ,
    std::size_t h,
    std::size_t w,
    std::size_t radius) {
    const std::size_t iw = w + 1;
    std::vector<double> out(h * w, 0.0);
    for (std::size_t r = 0; r < h; ++r) {
        const std::size_t r0 = (r > radius) ? (r - radius) : 0;
        const std::size_t r1 = std::min(h, r + radius + 1);
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t c0 = (c > radius) ? (c - radius) : 0;
            const std::size_t c1 = std::min(w, c + radius + 1);
            const double sum = integ[r1 * iw + c1] - integ[r0 * iw + c1]
                             - integ[r1 * iw + c0] + integ[r0 * iw + c0];
            const double area = static_cast<double>((r1 - r0) * (c1 - c0));
            out[r * w + c] = sum / area;
        }
    }
    return out;
}

std::vector<double> gaussian_weights_1d(double sigma, std::size_t radius) {
    std::vector<double> w(2 * radius + 1, 0.0);
    double sum = 0.0;
    const double inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for (std::size_t i = 0; i <= 2 * radius; ++i) {
        const double d = static_cast<double>(i) - static_cast<double>(radius);
        w[i] = std::exp(-d * d * inv2s2);
        sum += w[i];
    }
    for (double& v : w) v /= sum;
    return w;
}

std::vector<double> smooth_separable(
    const std::vector<double>& img,
    std::size_t h,
    std::size_t w,
    const std::vector<double>& kernel) {
    const std::size_t radius = kernel.size() / 2;
    std::vector<double> tmp(h * w, 0.0);
    std::vector<double> out(h * w, 0.0);

    for (std::size_t r = 0; r < h; ++r) {
        const double* src = img.data() + r * w;
        double* dst = tmp.data() + r * w;
        for (std::size_t c = 0; c < w; ++c) {
            double acc = 0.0;
            for (std::size_t k = 0; k < kernel.size(); ++k) {
                const std::ptrdiff_t cc = static_cast<std::ptrdiff_t>(c)
                                        + static_cast<std::ptrdiff_t>(k)
                                        - static_cast<std::ptrdiff_t>(radius);
                const std::size_t sc = static_cast<std::size_t>(
                    std::clamp<std::ptrdiff_t>(cc, 0, static_cast<std::ptrdiff_t>(w) - 1));
                acc += kernel[k] * src[sc];
            }
            dst[c] = acc;
        }
    }

    for (std::size_t r = 0; r < h; ++r) {
        double* dst = out.data() + r * w;
        for (std::size_t c = 0; c < w; ++c) {
            double acc = 0.0;
            for (std::size_t k = 0; k < kernel.size(); ++k) {
                const std::ptrdiff_t rr = static_cast<std::ptrdiff_t>(r)
                                        + static_cast<std::ptrdiff_t>(k)
                                        - static_cast<std::ptrdiff_t>(radius);
                const std::size_t sr = static_cast<std::size_t>(
                    std::clamp<std::ptrdiff_t>(rr, 0, static_cast<std::ptrdiff_t>(h) - 1));
                acc += kernel[k] * tmp[sr * w + c];
            }
            dst[c] = acc;
        }
    }
    return out;
}

std::vector<std::uint8_t> morph_dilate_rect(
    const std::vector<std::uint8_t>& bin,
    std::size_t h,
    std::size_t w,
    std::size_t ky,
    std::size_t kx) {
    const std::size_t ry = ky / 2;
    const std::size_t rx = kx / 2;
    std::vector<std::uint8_t> tmp(h * w, 0);
    std::vector<std::uint8_t> out(h * w, 0);

    for (std::size_t r = 0; r < h; ++r) {
        const std::uint8_t* src = bin.data() + r * w;
        std::uint8_t* dst = tmp.data() + r * w;
        std::size_t count = 0;
        for (std::size_t c = 0; c <= std::min(rx, w - 1); ++c) {
            count += (src[c] != 0) ? 1 : 0;
        }
        for (std::size_t c = 0; c < w; ++c) {
            dst[c] = (count > 0) ? 1 : 0;
            if (c >= rx && src[c - rx] != 0) --count;
            if (c + rx + 1 < w && src[c + rx + 1] != 0) ++count;
        }
    }

    for (std::size_t c = 0; c < w; ++c) {
        std::size_t count = 0;
        for (std::size_t r = 0; r <= std::min(ry, h - 1); ++r) {
            count += (tmp[r * w + c] != 0) ? 1 : 0;
        }
        for (std::size_t r = 0; r < h; ++r) {
            out[r * w + c] = (count > 0) ? 1 : 0;
            if (r >= ry && tmp[(r - ry) * w + c] != 0) --count;
            if (r + ry + 1 < h && tmp[(r + ry + 1) * w + c] != 0) ++count;
        }
    }
    return out;
}

std::vector<std::uint8_t> morph_erode_rect(
    const std::vector<std::uint8_t>& bin,
    std::size_t h,
    std::size_t w,
    std::size_t ky,
    std::size_t kx) {
    const std::size_t ry = ky / 2;
    const std::size_t rx = kx / 2;
    std::vector<std::uint8_t> tmp(h * w, 0);
    std::vector<std::uint8_t> out(h * w, 0);

    for (std::size_t r = 0; r < h; ++r) {
        const std::uint8_t* src = bin.data() + r * w;
        std::uint8_t* dst = tmp.data() + r * w;
        std::size_t zero_count = 0;
        for (std::size_t c = 0; c <= std::min(rx, w - 1); ++c) {
            zero_count += (src[c] == 0) ? 1 : 0;
        }
        for (std::size_t c = 0; c < w; ++c) {
            dst[c] = (zero_count == 0) ? 1 : 0;
            if (c >= rx && src[c - rx] == 0) --zero_count;
            if (c + rx + 1 < w && src[c + rx + 1] == 0) ++zero_count;
        }
    }

    for (std::size_t c = 0; c < w; ++c) {
        std::size_t zero_count = 0;
        for (std::size_t r = 0; r <= std::min(ry, h - 1); ++r) {
            zero_count += (tmp[r * w + c] == 0) ? 1 : 0;
        }
        for (std::size_t r = 0; r < h; ++r) {
            out[r * w + c] = (zero_count == 0) ? 1 : 0;
            if (r >= ry && tmp[(r - ry) * w + c] == 0) --zero_count;
            if (r + ry + 1 < h && tmp[(r + ry + 1) * w + c] == 0) ++zero_count;
        }
    }
    return out;
}

std::vector<std::uint8_t> morph_close_rect(
    const std::vector<std::uint8_t>& bin,
    std::size_t h,
    std::size_t w,
    std::size_t ky,
    std::size_t kx) {
    return morph_erode_rect(morph_dilate_rect(bin, h, w, ky, kx), h, w, ky, kx);
}

using Pt2 = std::array<double, 2>;

double cross_2d(const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

double polygon_area_abs(const std::vector<Pt2>& poly) {
    if (poly.size() < 3) return 0.0;
    double sum = 0.0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Pt2& p = poly[i];
        const Pt2& q = poly[(i + 1) % n];
        sum += p[0] * q[1] - q[0] * p[1];
    }
    return 0.5 * std::abs(sum);
}

double polygon_perimeter_closed(const std::vector<Pt2>& poly) {
    if (poly.size() < 2) return 0.0;
    double perim = 0.0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Pt2& p = poly[i];
        const Pt2& q = poly[(i + 1) % n];
        perim += std::hypot(q[0] - p[0], q[1] - p[1]);
    }
    return perim;
}

std::vector<Pt2> convex_hull_2d(std::vector<Pt2> pts) {
    if (pts.size() <= 3) return pts;
    std::sort(pts.begin(), pts.end(), [](const Pt2& a, const Pt2& b) {
        return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Pt2& a, const Pt2& b) {
        return a[0] == b[0] && a[1] == b[1];
    }), pts.end());
    if (pts.size() <= 3) return pts;

    std::vector<Pt2> hull(2 * pts.size());
    std::size_t k = 0;
    for (const Pt2& p : pts) {
        while (k >= 2 && cross_2d(hull[k - 2], hull[k - 1], p) <= 0.0) --k;
        hull[k++] = p;
    }
    const std::size_t lower = k + 1;
    for (std::size_t i = pts.size(); i-- > 0;) {
        const Pt2& p = pts[i];
        while (k >= lower && cross_2d(hull[k - 2], hull[k - 1], p) <= 0.0) --k;
        hull[k++] = p;
    }
    hull.resize(k > 0 ? k - 1 : 0);
    return hull;
}

double point_segment_dist(const Pt2& p, const Pt2& a, const Pt2& b) {
    const double dx = b[0] - a[0];
    const double dy = b[1] - a[1];
    const double len2 = dx * dx + dy * dy;
    if (len2 <= 1e-18) {
        return std::hypot(p[0] - a[0], p[1] - a[1]);
    }
    return std::abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / std::sqrt(len2);
}

void rdp_open(
    const std::vector<Pt2>& pts,
    std::size_t first,
    std::size_t last,
    double eps,
    std::vector<std::uint8_t>& keep) {
    if (last <= first + 1) return;
    double max_d = -1.0;
    std::size_t idx = first;
    for (std::size_t i = first + 1; i < last; ++i) {
        const double d = point_segment_dist(pts[i], pts[first], pts[last]);
        if (d > max_d) {
            max_d = d;
            idx = i;
        }
    }
    if (max_d > eps) {
        keep[idx] = 1;
        rdp_open(pts, first, idx, eps, keep);
        rdp_open(pts, idx, last, eps, keep);
    }
}

std::vector<Pt2> approx_poly_dp_closed(const std::vector<Pt2>& poly, double eps) {
    const std::size_t n = poly.size();
    if (n <= 3) return poly;

    // Split closed polygon at the two farthest opposite points from index 0 and its antipode.
    std::size_t i0 = 0;
    double best_d0 = -1.0;
    std::size_t i1 = 0;
    for (std::size_t i = 1; i < n; ++i) {
        const double d = std::hypot(poly[i][0] - poly[0][0], poly[i][1] - poly[0][1]);
        if (d > best_d0) {
            best_d0 = d;
            i1 = i;
        }
    }
    double best_d1 = -1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::hypot(poly[i][0] - poly[i1][0], poly[i][1] - poly[i1][1]);
        if (d > best_d1) {
            best_d1 = d;
            i0 = i;
        }
    }
    if (i0 == i1) return poly;

    std::vector<Pt2> ring;
    ring.reserve(n + 1);
    for (std::size_t k = 0; k < n; ++k) {
        ring.push_back(poly[(i0 + k) % n]);
    }
    ring.push_back(poly[i0]);

    const std::size_t split = (i1 + n - i0) % n;
    std::vector<std::uint8_t> keep(ring.size(), 0);
    keep[0] = 1;
    keep[split] = 1;
    keep[n] = 1;
    rdp_open(ring, 0, split, eps, keep);
    rdp_open(ring, split, n, eps, keep);

    std::vector<Pt2> out;
    for (std::size_t k = 0; k < n; ++k) {
        if (keep[k]) out.push_back(ring[k]);
    }
    return out;
}

bool is_valid_convex_quad(const std::array<Pt2, 4>& q) {
    double sign = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        const Pt2& a = q[i];
        const Pt2& b = q[(i + 1) % 4];
        const Pt2& c = q[(i + 2) % 4];
        const double u1x = b[0] - a[0];
        const double u1y = b[1] - a[1];
        const double u2x = c[0] - b[0];
        const double u2y = c[1] - b[1];
        const double len1 = std::hypot(u1x, u1y);
        const double len2 = std::hypot(u2x, u2y);
        if (len1 < 2.0 || len2 < 2.0) return false;
        const double cr = u1x * u2y - u1y * u2x;
        const double sin_ang = cr / (len1 * len2);
        if (std::abs(sin_ang) < 0.15) return false;
        if (sign == 0.0) {
            sign = cr;
        } else if (sign * cr <= 0.0) {
            return false;
        }
    }
    return true;
}

std::array<Pt2, 4> order_quad_tl_tr_br_bl(std::array<Pt2, 4> q) {
    double cx = 0.0;
    double cy = 0.0;
    for (const Pt2& p : q) {
        cx += p[0];
        cy += p[1];
    }
    cx *= 0.25;
    cy *= 0.25;

    // Sort by atan2(y - cy, x - cx) ascending: in (x right, y down),
    // increasing angle walks TL -> TR -> BR -> BL.
    std::sort(q.begin(), q.end(), [cx, cy](const Pt2& a, const Pt2& b) {
        return std::atan2(a[1] - cy, a[0] - cx) < std::atan2(b[1] - cy, b[0] - cx);
    });

    std::size_t tl_idx = 0;
    double best_sum = q[0][0] + q[0][1];
    for (std::size_t i = 1; i < 4; ++i) {
        const double s = q[i][0] + q[i][1];
        if (s < best_sum - 1e-9 ||
            (std::abs(s - best_sum) <= 1e-9 && q[i][1] < q[tl_idx][1])) {
            best_sum = s;
            tl_idx = i;
        }
    }
    std::array<Pt2, 4> ordered{};
    for (std::size_t i = 0; i < 4; ++i) {
        ordered[i] = q[(tl_idx + i) % 4];
    }
    return ordered;
}

std::array<double, 9> compute_norm_transform(const std::array<Pt2, 4>& pts) {
    double mx = 0.0;
    double my = 0.0;
    for (const Pt2& p : pts) {
        mx += p[0];
        my += p[1];
    }
    mx *= 0.25;
    my *= 0.25;

    double rms = 0.0;
    for (const Pt2& p : pts) {
        const double dx = p[0] - mx;
        const double dy = p[1] - my;
        rms += dx * dx + dy * dy;
    }
    rms = std::sqrt(0.25 * rms);
    const double s = (rms > 1e-12) ? (std::sqrt(2.0) / rms) : 1.0;
    return {
        s, 0.0, -s * mx,
        0.0, s, -s * my,
        0.0, 0.0, 1.0
    };
}

std::array<double, 9> matmul_3x3(const std::array<double, 9>& a, const std::array<double, 9>& b) {
    std::array<double, 9> c{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            c[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j]
                         + a[i * 3 + 1] * b[1 * 3 + j]
                         + a[i * 3 + 2] * b[2 * 3 + j];
        }
    }
    return c;
}

bool solve_homography_dlt(
    const std::array<Pt2, 4>& src_pts,
    const std::array<Pt2, 4>& dst_pts,
    std::array<double, 9>& h_out) {
    const auto t_src = compute_norm_transform(src_pts);
    const auto t_dst = compute_norm_transform(dst_pts);

    std::array<double, 8 * 9> a_mat{};
    for (std::size_t i = 0; i < 4; ++i) {
        const double xs = t_src[0] * src_pts[i][0] + t_src[2];
        const double ys = t_src[4] * src_pts[i][1] + t_src[5];
        const double xd = t_dst[0] * dst_pts[i][0] + t_dst[2];
        const double yd = t_dst[4] * dst_pts[i][1] + t_dst[5];

        double* r0 = a_mat.data() + (2 * i) * 9;
        r0[0] = -xs; r0[1] = -ys; r0[2] = -1.0;
        r0[3] = 0.0; r0[4] = 0.0; r0[5] = 0.0;
        r0[6] = xd * xs; r0[7] = xd * ys; r0[8] = xd;

        double* r1 = a_mat.data() + (2 * i + 1) * 9;
        r1[0] = 0.0; r1[1] = 0.0; r1[2] = 0.0;
        r1[3] = -xs; r1[4] = -ys; r1[5] = -1.0;
        r1[6] = yd * xs; r1[7] = yd * ys; r1[8] = yd;
    }

    std::array<double, 8 * 8> u_mat{};
    std::array<double, 8> s_vec{};
    std::array<double, 9 * 9> vt_mat{};
    if (!slimcv::linalg::svd(a_mat.data(), 8, 9, u_mat.data(), s_vec.data(), vt_mat.data(), true)) {
        return false;
    }

    std::array<double, 9> h_norm{};
    for (std::size_t j = 0; j < 9; ++j) {
        h_norm[j] = vt_mat[8 * 9 + j];
    }

    std::array<double, 9> t_dst_inv{};
    if (!slimcv::linalg::inv(t_dst.data(), 3, t_dst_inv.data())) {
        return false;
    }
    h_out = matmul_3x3(t_dst_inv, matmul_3x3(h_norm, t_src));

    double det = 0.0;
    if (!slimcv::linalg::det(h_out.data(), 3, det) || !std::isfinite(det) || std::abs(det) < 1e-15) {
        return false;
    }
    if (std::abs(h_out[8]) > 1e-12) {
        const double inv_h8 = 1.0 / h_out[8];
        for (double& v : h_out) v *= inv_h8;
    }
    return true;
}

// Monotone Piecewise Cubic Hermite Interpolating Polynomial (Fritsch-Carlson PCHIP).
struct Pchip1D {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> d;

    void build(std::vector<double> xs, std::vector<double> ys) {
        x = std::move(xs);
        y = std::move(ys);
        const std::size_t n = x.size();
        d.assign(n, 0.0);
        if (n < 2) return;
        if (n == 2) {
            const double slope = (y[1] - y[0]) / (x[1] - x[0]);
            d[0] = slope;
            d[1] = slope;
            return;
        }
        std::vector<double> h(n - 1);
        std::vector<double> delta(n - 1);
        for (std::size_t k = 0; k + 1 < n; ++k) {
            h[k] = x[k + 1] - x[k];
            delta[k] = (y[k + 1] - y[k]) / h[k];
        }
        for (std::size_t k = 1; k + 1 < n; ++k) {
            if (delta[k - 1] * delta[k] > 0.0) {
                const double w1 = 2.0 * h[k] + h[k - 1];
                const double w2 = h[k] + 2.0 * h[k - 1];
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            } else {
                d[k] = 0.0;
            }
        }
        auto endpoint_slope = [](double h0, double h1, double d0, double d1) {
            double slope = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            if (slope * d0 <= 0.0) return 0.0;
            if (d0 * d1 <= 0.0 && std::abs(slope) > 3.0 * std::abs(d0)) {
                return 3.0 * d0;
            }
            return slope;
        };
        d[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
    }

    double eval(double q) const {
        if (x.empty()) return 0.0;
        if (x.size() == 1) return y[0];
        if (q <= x.front()) return y.front();
        if (q >= x.back()) return y.back();
        const auto it = std::upper_bound(x.begin(), x.end(), q);
        const std::size_t idx = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, (it - x.begin()) - 1));
        const std::size_t k = std::min(idx, x.size() - 2);
        const double h = x[k + 1] - x[k];
        const double t = (q - x[k]) / h;
        const double t2 = t * t;
        const double t3 = t2 * t;
        const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const double h10 = t3 - 2.0 * t2 + t;
        const double h01 = -2.0 * t3 + 3.0 * t2;
        const double h11 = t3 - t2;
        return h00 * y[k] + h10 * h * d[k] + h01 * y[k + 1] + h11 * h * d[k + 1];
    }
};

// Catmull-Rom 1D cubic interpolation on uniform grid with clamped boundary extrapolation.
double catmull_rom_sample(double p0, double p1, double p2, double p3, double t) {
    const double t2 = t * t;
    const double t3 = t2 * t;
    return 0.5 * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

std::vector<double> upsample_grid_bicubic(
    const std::vector<double>& grid,
    std::size_t gh,
    std::size_t gw,
    std::size_t dst_h,
    std::size_t dst_w) {
    std::vector<double> out(dst_h * dst_w, 0.0);
    auto at = [&](std::ptrdiff_t r, std::ptrdiff_t c) -> double {
        const std::size_t rr = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(r, 0, static_cast<std::ptrdiff_t>(gh) - 1));
        const std::size_t cc = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(c, 0, static_cast<std::ptrdiff_t>(gw) - 1));
        return grid[rr * gw + cc];
    };

    const double sy = (dst_h > 1) ? static_cast<double>(gh - 1) / static_cast<double>(dst_h - 1) : 0.0;
    const double sx = (dst_w > 1) ? static_cast<double>(gw - 1) / static_cast<double>(dst_w - 1) : 0.0;

    for (std::size_t r = 0; r < dst_h; ++r) {
        const double gy = static_cast<double>(r) * sy;
        const std::ptrdiff_t iy = static_cast<std::ptrdiff_t>(std::floor(gy));
        const double ty = gy - static_cast<double>(iy);
        for (std::size_t c = 0; c < dst_w; ++c) {
            const double gx = static_cast<double>(c) * sx;
            const std::ptrdiff_t ix = static_cast<std::ptrdiff_t>(std::floor(gx));
            const double tx = gx - static_cast<double>(ix);

            double rows_interp[4];
            for (std::ptrdiff_t dy = -1; dy <= 2; ++dy) {
                rows_interp[dy + 1] = catmull_rom_sample(
                    at(iy + dy, ix - 1),
                    at(iy + dy, ix),
                    at(iy + dy, ix + 1),
                    at(iy + dy, ix + 2),
                    tx);
            }
            out[r * dst_w + c] = catmull_rom_sample(
                rows_interp[0], rows_interp[1], rows_interp[2], rows_interp[3], ty);
        }
    }
    return out;
}

std::vector<DocumentBaseline> detect_text_baselines(
    const std::vector<double>& lum01,
    std::size_t h,
    std::size_t w) {
    std::vector<DocumentBaseline> baselines;
    if (h < 8 || w < 8) return baselines;

    const double otsu = compute_otsu_threshold(lum01);
    std::size_t below = 0;
    for (double v : lum01) {
        if (v < otsu) ++below;
    }
    const bool dark_fg = (below <= lum01.size() / 2);

    const std::size_t r_bg = std::clamp<std::size_t>(std::min(h, w) / 24, 5, 25);
    const auto integ = compute_integral(lum01, h, w);
    const auto local_mean = box_mean_from_integral(integ, h, w, r_bg);

    std::vector<double> fg_score(h * w, 0.0);
    double max_fg = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        const double d = dark_fg ? (local_mean[i] - lum01[i]) : (lum01[i] - local_mean[i]);
        if (d > 0.0) {
            fg_score[i] = d;
            if (d > max_fg) max_fg = d;
        }
    }
    if (max_fg <= 0.03) return baselines;

    const double thresh = std::max(0.05, 0.28 * max_fg);
    std::vector<std::uint8_t> text_bin(h * w, 0);
    for (std::size_t i = 0; i < h * w; ++i) {
        text_bin[i] = (fg_score[i] >= thresh) ? 1 : 0;
    }

    const std::size_t kw = std::clamp<std::size_t>(w / 24, 5, 31) | 1ULL;
    const std::size_t ky = (h >= 24) ? 5 : 3;
    const auto dilated = morph_dilate_rect(text_bin, h, w, ky, kw);
    const auto connected = morph_erode_rect(dilated, h, w, ky, 1);

    // 8-connected components via BFS.
    std::vector<std::int32_t> labels(h * w, -1);
    std::vector<std::size_t> queue;
    const double min_span = std::max(16.0, 0.15 * static_cast<double>(w));

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t start = r * w + c;
            if (!connected[start] || labels[start] >= 0) continue;

            const std::int32_t comp_id = static_cast<std::int32_t>(baselines.size());
            labels[start] = comp_id;
            queue.clear();
            queue.push_back(start);

            std::size_t min_x = c;
            std::size_t max_x = c;
            std::size_t min_y = r;
            std::size_t max_y = r;
            std::size_t head = 0;
            while (head < queue.size()) {
                const std::size_t cur = queue[head++];
                const std::size_t cr = cur / w;
                const std::size_t cc = cur % w;
                if (cc < min_x) min_x = cc;
                if (cc > max_x) max_x = cc;
                if (cr < min_y) min_y = cr;
                if (cr > max_y) max_y = cr;

                for (int dr = -1; dr <= 1; ++dr) {
                    const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(cr) + dr;
                    if (nr < 0 || nr >= static_cast<std::ptrdiff_t>(h)) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(cc) + dc;
                        if (nc < 0 || nc >= static_cast<std::ptrdiff_t>(w)) continue;
                        const std::size_t ni = static_cast<std::size_t>(nr) * w + static_cast<std::size_t>(nc);
                        if (connected[ni] && labels[ni] < 0) {
                            labels[ni] = comp_id;
                            queue.push_back(ni);
                        }
                    }
                }
            }

            const double span_x = static_cast<double>(max_x - min_x);
            const double span_y = static_cast<double>(max_y - min_y);
            if (span_x < min_span || span_y > 0.40 * static_cast<double>(h)) {
                continue;
            }

            // Compute per-column y centroids using original text_bin pixels inside component.
            std::vector<double> col_x;
            std::vector<double> col_y;
            col_x.reserve(max_x - min_x + 1);
            col_y.reserve(max_x - min_x + 1);
            for (std::size_t x = min_x; x <= max_x; ++x) {
                double sum_y = 0.0;
                std::size_t cnt = 0;
                for (std::size_t y = min_y; y <= max_y; ++y) {
                    const std::size_t idx = y * w + x;
                    if (labels[idx] == comp_id && text_bin[idx]) {
                        sum_y += static_cast<double>(y);
                        ++cnt;
                    }
                }
                if (cnt > 0) {
                    col_x.push_back(static_cast<double>(x));
                    col_y.push_back(sum_y / static_cast<double>(cnt));
                }
            }
            if (col_x.size() < 4) continue;

            // Fit regularized degree-4 polynomial in normalized coordinates u in [-1, 1].
            const std::size_t deg = std::min<std::size_t>(4, col_x.size() - 1);
            const std::size_t p = deg + 1;
            const double x_mid = 0.5 * (static_cast<double>(min_x) + static_cast<double>(max_x));
            const double x_half = std::max(1.0, 0.5 * span_x);

            std::vector<double> xtx(p * p, 0.0);
            std::vector<double> xty(p, 0.0);
            for (std::size_t k = 0; k < col_x.size(); ++k) {
                const double u = (col_x[k] - x_mid) / x_half;
                double basis[5]{1.0, 0.0, 0.0, 0.0, 0.0};
                for (std::size_t d = 1; d < p; ++d) basis[d] = basis[d - 1] * u;
                for (std::size_t a = 0; a < p; ++a) {
                    xty[a] += basis[a] * col_y[k];
                    for (std::size_t b = 0; b < p; ++b) {
                        xtx[a * p + b] += basis[a] * basis[b];
                    }
                }
            }
            for (std::size_t a = 0; a < p; ++a) {
                xtx[a * p + a] += 1e-6;
            }
            std::vector<double> coeffs(p, 0.0);
            if (!slimcv::linalg::solve(xtx.data(), p, xty.data(), 1, coeffs.data())) {
                continue;
            }

            const std::size_t n_samples = 32;
            DocumentBaseline line;
            line.reserve(n_samples);
            for (std::size_t s = 0; s < n_samples; ++s) {
                const double t = static_cast<double>(s) / static_cast<double>(n_samples - 1);
                const double x = static_cast<double>(min_x) + t * span_x;
                const double u = (x - x_mid) / x_half;
                double y = 0.0;
                double upow = 1.0;
                for (std::size_t d = 0; d < p; ++d) {
                    y += coeffs[d] * upow;
                    upow *= u;
                }
                line.push_back({x, std::clamp(y, 0.0, static_cast<double>(h - 1))});
            }
            baselines.push_back(std::move(line));
        }
    }

    return baselines;
}

} // namespace

double estimate_skew_angle(
    const void* image,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const DocumentSkewOptions& opts) {
    validate_image_args(image, height, width, channels);
    if (!std::isfinite(opts.max_angle) || opts.max_angle < 0.0 || opts.max_angle > 90.0) {
        throw std::invalid_argument("max_angle must be finite and in [0, 90]");
    }
    if (!std::isfinite(opts.coarse_step) || opts.coarse_step <= 0.0 ||
        !std::isfinite(opts.fine_step) || opts.fine_step <= 0.0) {
        throw std::invalid_argument("coarse_step and fine_step must be positive and finite");
    }

    double min_v = 0.0;
    double max_v = 0.0;
    const auto lum = extract_normalized_luminance(image, type, height, width, channels, min_v, max_v);
    if (opts.max_angle == 0.0 || height < 3 || width < 3 || (max_v - min_v) <= 1e-12) {
        return 0.0;
    }

    const std::size_t r_bg = std::clamp<std::size_t>(std::min(height, width) / 16, 3, 15);
    const auto integ = compute_integral(lum, height, width);
    const auto local_mean = box_mean_from_integral(integ, height, width, r_bg);

    std::vector<double> sig(height * width, 0.0);
    for (std::size_t r = 1; r + 1 < height; ++r) {
        for (std::size_t c = 1; c + 1 < width; ++c) {
            const std::size_t idx = r * width + c;
            const double tl = lum[(r - 1) * width + (c - 1)];
            const double tc = lum[(r - 1) * width + c];
            const double tr = lum[(r - 1) * width + (c + 1)];
            const double ml = lum[r * width + (c - 1)];
            const double mr = lum[r * width + (c + 1)];
            const double bl = lum[(r + 1) * width + (c - 1)];
            const double bc = lum[(r + 1) * width + c];
            const double br = lum[(r + 1) * width + (c + 1)];
            const double gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            const double gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            const double g = 0.25 * std::hypot(gx, gy);
            const double lc = std::abs(lum[idx] - local_mean[idx]);
            sig[idx] = 2.0 * g + 0.5 * lc;
        }
    }

    double max_s = 0.0;
    for (double v : sig) {
        if (v > max_s) max_s = v;
    }
    if (max_s <= 1e-12) {
        return 0.0;
    }

    struct ActivePt {
        double dx;
        double dy;
        double w;
    };
    const std::size_t stride = (height * width > 1200ULL * 1200ULL) ? 2 : 1;
    const double cx = 0.5 * static_cast<double>(width - 1);
    const double cy = 0.5 * static_cast<double>(height - 1);
    const double w_thresh = 0.08 * max_s;
    std::vector<ActivePt> pts;
    pts.reserve((height * width) / (stride * stride * 4));
    for (std::size_t r = 0; r < height; r += stride) {
        for (std::size_t c = 0; c < width; c += stride) {
            const double w = sig[r * width + c];
            if (w > w_thresh) {
                pts.push_back({static_cast<double>(c) - cx, static_cast<double>(r) - cy, w});
            }
        }
    }
    if (pts.empty()) return 0.0;

    constexpr double kBinScale = 2.0; // 0.5 px bin spacing for sub-pixel sharpness
    const double radius = 0.5 * std::hypot(static_cast<double>(width), static_cast<double>(height)) + 4.0;
    const std::size_t nbins = static_cast<std::size_t>(std::ceil(2.0 * radius * kBinScale)) + 8;
    std::vector<double> hist(nbins, 0.0);
    std::vector<double> hist_s(nbins, 0.0);

    auto eval_angle = [&](double deg) -> double {
        std::fill(hist.begin(), hist.end(), 0.0);
        const double rad = deg * (kPi / 180.0);
        const double s = std::sin(rad);
        const double c = std::cos(rad);
        const std::size_t max_b0 = nbins - 2;

        for (const ActivePt& p : pts) {
            const double y_proj = (-p.dx * s + p.dy * c + radius) * kBinScale;
            if (y_proj < 0.0) {
                hist[0] += p.w;
            } else {
                const std::size_t b0 = std::min(max_b0, static_cast<std::size_t>(y_proj));
                const double f = std::clamp(y_proj - static_cast<double>(b0), 0.0, 1.0);
                hist[b0] += (1.0 - f) * p.w;
                hist[b0 + 1] += f * p.w;
            }
        }

        hist_s[0] = 0.75 * hist[0] + 0.25 * hist[1];
        for (std::size_t k = 1; k + 1 < nbins; ++k) {
            hist_s[k] = 0.25 * hist[k - 1] + 0.5 * hist[k] + 0.25 * hist[k + 1];
        }
        hist_s[nbins - 1] = 0.25 * hist[nbins - 2] + 0.75 * hist[nbins - 1];

        double energy = 0.0;
        for (std::size_t k = 0; k < nbins; ++k) {
            energy += hist_s[k] * hist_s[k];
        }
        return energy;
    };

    double best_coarse_deg = 0.0;
    double best_coarse_score = -1.0;
    const int n_coarse = static_cast<int>(std::ceil((2.0 * opts.max_angle) / opts.coarse_step));
    for (int i = 0; i <= n_coarse; ++i) {
        const double deg = std::min(opts.max_angle, -opts.max_angle + static_cast<double>(i) * opts.coarse_step);
        const double sc = eval_angle(deg);
        if (sc > best_coarse_score * (1.0 + 1e-12) ||
            (std::abs(sc - best_coarse_score) <= 1e-12 * std::max(1.0, best_coarse_score) &&
             std::abs(deg) < std::abs(best_coarse_deg))) {
            best_coarse_score = sc;
            best_coarse_deg = deg;
        }
    }

    const double lo = std::max(-opts.max_angle, best_coarse_deg - opts.coarse_step);
    const double hi = std::min(opts.max_angle, best_coarse_deg + opts.coarse_step);
    const int n_fine = std::max(2, static_cast<int>(std::ceil((hi - lo) / opts.fine_step)));
    std::vector<double> fine_angles;
    fine_angles.reserve(static_cast<std::size_t>(n_fine) + 1);

    std::size_t best_idx = 0;
    double best_fine_score = -1.0;
    for (int i = 0; i <= n_fine; ++i) {
        const double deg = (i == n_fine) ? hi : std::min(hi, lo + static_cast<double>(i) * opts.fine_step);
        const double sc = eval_angle(deg);
        fine_angles.push_back(deg);
        if (sc > best_fine_score * (1.0 + 1e-12) ||
            (std::abs(sc - best_fine_score) <= 1e-12 * std::max(1.0, best_fine_score) &&
             std::abs(deg) < std::abs(fine_angles[best_idx]))) {
            best_fine_score = sc;
            best_idx = static_cast<std::size_t>(i);
        }
    }

    // Golden-section sub-step refinement inside [fine_angles[best_idx - 1], fine_angles[best_idx + 1]].
    const double gs_lo = (best_idx > 0) ? fine_angles[best_idx - 1] : fine_angles[best_idx];
    const double gs_hi = (best_idx + 1 < fine_angles.size()) ? fine_angles[best_idx + 1] : fine_angles[best_idx];
    double best_angle = fine_angles[best_idx];
    if (gs_hi > gs_lo + 1e-12) {
        constexpr double kInvPhi = 0.6180339887498948482; // (sqrt(5) - 1) / 2
        double a = gs_lo;
        double b = gs_hi;
        double c = b - kInvPhi * (b - a);
        double d = a + kInvPhi * (b - a);
        double fc = eval_angle(c);
        double fd = eval_angle(d);
        for (int iter = 0; iter < 14; ++iter) {
            if (fc >= fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - kInvPhi * (b - a);
                fc = eval_angle(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + kInvPhi * (b - a);
                fd = eval_angle(d);
            }
        }
        best_angle = 0.5 * (a + b);
        if (best_fine_score > eval_angle(best_angle) * (1.0 + 1e-12)) {
            best_angle = fine_angles[best_idx];
        }
    }
    return std::clamp(best_angle, -opts.max_angle, opts.max_angle);
}

bool deskew_document_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const DocumentDeskewOptions& opts) {
    validate_image_args(image, height, width, channels);
    if (!output) {
        throw std::invalid_argument("output pointer must not be null");
    }
    if (!std::isfinite(opts.cval)) {
        throw std::invalid_argument("cval must be finite");
    }

    double angle_deg = 0.0;
    if (opts.angle.has_value()) {
        if (!std::isfinite(*opts.angle)) {
            throw std::invalid_argument("angle must be finite");
        }
        angle_deg = *opts.angle;
    } else {
        DocumentSkewOptions skew_opts;
        skew_opts.max_angle = opts.max_angle;
        angle_deg = estimate_skew_angle(image, type, height, width, channels, skew_opts);
    }

    const double rad = angle_deg * (kPi / 180.0);
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    const double cx = 0.5 * static_cast<double>(width - 1);
    const double cy = 0.5 * static_cast<double>(height - 1);

    const std::size_t n = height * width;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    for (std::size_t r = 0; r < height; ++r) {
        const double dy = static_cast<double>(r) - cy;
        for (std::size_t col = 0; col < width; ++col) {
            const double dx = static_cast<double>(col) - cx;
            const std::size_t idx = r * width + col;
            map_x[idx] = cx + dx * c - dy * s;
            map_y[idx] = cy + dx * s + dy * c;
        }
    }

    RemapOptions ropts;
    ropts.order = RemapOrder::linear;
    ropts.border = opts.border;
    ropts.cval = opts.cval;
    return remap_2d_into(
        image, map_y.data(), map_x.data(), output,
        type, PixelType::float64, type,
        height, width, channels, height, width, ropts);
}

std::array<Pt2, 4> detect_document_quad(
    const void* image,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double min_area_ratio) {
    validate_image_args(image, height, width, channels);
    if (!std::isfinite(min_area_ratio) || min_area_ratio <= 0.0 || min_area_ratio > 1.0) {
        throw std::invalid_argument("min_area_ratio must be finite and in (0, 1]");
    }
    if (height < 4 || width < 4) {
        throw std::runtime_error("no document quadrilateral detected");
    }

    double min_v = 0.0;
    double max_v = 0.0;
    const auto lum = extract_normalized_luminance(image, type, height, width, channels, min_v, max_v);
    if ((max_v - min_v) <= 1e-6) {
        throw std::runtime_error("no document quadrilateral detected");
    }

    const auto kernel = gaussian_weights_1d(1.2, 3);
    const auto smooth = smooth_separable(lum, height, width, kernel);
    const double img_area = static_cast<double>(height * width);
    const double min_area = min_area_ratio * img_area;

    bool found = false;
    double best_area = -1.0;
    std::array<Pt2, 4> best_quad{};

    auto consider_mask = [&](const std::vector<std::uint8_t>& mask, bool allow_full_border) {
        const auto ch = find_contours_hierarchy(
            mask.data(), height, width, ContourMode::external, ContourMethod::simple);
        for (const auto& raw : ch.contours) {
            if (raw.size() < 8) continue;
            std::vector<Pt2> pts;
            pts.reserve(raw.size() / 2);
            for (std::size_t k = 0; k + 1 < raw.size(); k += 2) {
                pts.push_back({static_cast<double>(raw[k + 1]), static_cast<double>(raw[k])});
            }
            const auto hull = convex_hull_2d(std::move(pts));
            if (hull.size() < 4) continue;
            const double hull_area = polygon_area_abs(hull);
            if (hull_area < min_area) continue;

            const double perim = polygon_perimeter_closed(hull);
            if (perim <= 0.0) continue;

            constexpr std::array<double, 8> kEpsFracs{0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.14};
            for (double frac : kEpsFracs) {
                const auto approx = approx_poly_dp_closed(hull, frac * perim);
                if (approx.size() != 4) continue;
                std::array<Pt2, 4> quad{approx[0], approx[1], approx[2], approx[3]};
                if (!is_valid_convex_quad(quad)) continue;
                const double qarea = polygon_area_abs({quad[0], quad[1], quad[2], quad[3]});
                if (qarea < min_area) continue;
                if (!allow_full_border) {
                    bool all_on_border = true;
                    for (const Pt2& p : quad) {
                        const bool near_x = (p[0] <= 1.5 || p[0] >= static_cast<double>(width) - 2.5);
                        const bool near_y = (p[1] <= 1.5 || p[1] >= static_cast<double>(height) - 2.5);
                        if (!near_x || !near_y) {
                            all_on_border = false;
                            break;
                        }
                    }
                    if (all_on_border) continue;
                }
                if (qarea > best_area) {
                    best_area = qarea;
                    best_quad = quad;
                    found = true;
                }
                break;
            }
        }
    };

    // Candidate A: Canny edges + 3x3 morphological closing (no outer boundary expansion).
    {
        CannyOptions copts;
        copts.border = GaussianBorder::nearest;
        copts.constant_bleed = false;
        copts.quantiles = true;
        copts.low = 0.65;
        copts.high = 0.90;
        std::vector<std::uint8_t> edges(height * width, 0);
        if (canny_into(smooth.data(), PixelType::float64, nullptr, height, width, copts, edges.data())) {
            const auto closed_edges = morph_close_rect(edges, height, width, 3, 3);
            consider_mask(closed_edges, true);
        }
    }

    // Candidate B: Otsu foreground/background closed masks (rejecting frame-hugging backgrounds).
    {
        const double otsu = compute_otsu_threshold(smooth);
        std::vector<std::uint8_t> b_hi(height * width, 0);
        std::vector<std::uint8_t> b_lo(height * width, 0);
        for (std::size_t i = 0; i < height * width; ++i) {
            if (smooth[i] > otsu) b_hi[i] = 1;
            else b_lo[i] = 1;
        }
        auto border_fraction = [&](const std::vector<std::uint8_t>& m) -> double {
            std::size_t fg = 0;
            std::size_t tot = 0;
            for (std::size_t c = 0; c < width; ++c) {
                fg += m[c] ? 1 : 0;
                fg += m[(height - 1) * width + c] ? 1 : 0;
                tot += 2;
            }
            for (std::size_t r = 1; r + 1 < height; ++r) {
                fg += m[r * width] ? 1 : 0;
                fg += m[r * width + (width - 1)] ? 1 : 0;
                tot += 2;
            }
            return static_cast<double>(fg) / static_cast<double>(std::max<std::size_t>(1, tot));
        };
        if (border_fraction(b_hi) <= 0.85) {
            consider_mask(morph_close_rect(b_hi, height, width, 5, 5), false);
        }
        if (border_fraction(b_lo) <= 0.85) {
            consider_mask(morph_close_rect(b_lo, height, width, 5, 5), false);
        }
    }

    if (!found) {
        throw std::runtime_error("no document quadrilateral detected");
    }
    return order_quad_tl_tr_br_bl(best_quad);
}

std::array<std::size_t, 2> compute_quad_output_shape(const std::array<Pt2, 4>& quad) {
    for (const Pt2& p : quad) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1])) {
            throw std::invalid_argument("quad coordinates must be finite");
        }
    }
    const double w_top = std::hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
    const double w_bot = std::hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1]);
    const double h_left = std::hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
    const double h_right = std::hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]);
    const std::size_t out_w = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(std::max(w_top, w_bot))));
    const std::size_t out_h = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(std::max(h_left, h_right))));
    return {out_h, out_w};
}

bool warp_document_quad_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t src_height,
    std::size_t src_width,
    std::size_t channels,
    const std::array<Pt2, 4>& quad,
    std::size_t dst_height,
    std::size_t dst_width,
    const DocumentQuadWarpOptions& opts) {
    validate_image_args(image, src_height, src_width, channels);
    if (!output) {
        throw std::invalid_argument("output pointer must not be null");
    }
    if (dst_height == 0 || dst_width == 0) {
        throw std::invalid_argument("output_shape dimensions must be positive");
    }
    if (!std::isfinite(opts.cval)) {
        throw std::invalid_argument("cval must be finite");
    }
    for (const Pt2& p : quad) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1])) {
            throw std::invalid_argument("quad coordinates must be finite");
        }
    }

    const double max_x = static_cast<double>(dst_width > 1 ? dst_width - 1 : 0);
    const double max_y = static_cast<double>(dst_height > 1 ? dst_height - 1 : 0);
    const std::array<Pt2, 4> dst_quad{
        Pt2{0.0, 0.0},
        Pt2{max_x, 0.0},
        Pt2{max_x, max_y},
        Pt2{0.0, max_y},
    };

    std::array<double, 9> h_inv{};
    if (!solve_homography_dlt(dst_quad, quad, h_inv)) {
        throw std::invalid_argument("degenerate quad for homography estimation");
    }

    const std::size_t n = dst_height * dst_width;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    for (std::size_t r = 0; r < dst_height; ++r) {
        const double v = static_cast<double>(r);
        for (std::size_t c = 0; c < dst_width; ++c) {
            const double u = static_cast<double>(c);
            const double w = h_inv[6] * u + h_inv[7] * v + h_inv[8];
            const std::size_t idx = r * dst_width + c;
            if (std::abs(w) < 1e-12) {
                map_x[idx] = -1.0;
                map_y[idx] = -1.0;
            } else {
                map_x[idx] = (h_inv[0] * u + h_inv[1] * v + h_inv[2]) / w;
                map_y[idx] = (h_inv[3] * u + h_inv[4] * v + h_inv[5]) / w;
            }
        }
    }

    RemapOptions ropts;
    ropts.order = opts.order;
    ropts.border = opts.border;
    ropts.cval = opts.cval;
    return remap_2d_into(
        image, map_y.data(), map_x.data(), output,
        type, PixelType::float64, type,
        src_height, src_width, channels, dst_height, dst_width, ropts);
}

bool dewarp_page_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::span<const DocumentBaseline> baselines_in,
    const DocumentDewarpOptions& opts) {
    validate_image_args(image, height, width, channels);
    if (!output) {
        throw std::invalid_argument("output pointer must not be null");
    }
    if (opts.num_cols < 2 || opts.num_rows < 2) {
        throw std::invalid_argument("num_cols and num_rows must be >= 2");
    }
    if (!std::isfinite(opts.cval)) {
        throw std::invalid_argument("cval must be finite");
    }

    std::vector<DocumentBaseline> lines;
    if (!baselines_in.empty()) {
        for (const auto& bl : baselines_in) {
            if (bl.size() < 2) {
                throw std::invalid_argument("each baseline must contain at least 2 (x, y) points");
            }
            DocumentBaseline clean = bl;
            for (const Pt2& p : clean) {
                if (!std::isfinite(p[0]) || !std::isfinite(p[1])) {
                    throw std::invalid_argument("baseline coordinates must be finite");
                }
            }
            std::sort(clean.begin(), clean.end(), [](const Pt2& a, const Pt2& b) {
                return a[0] < b[0];
            });
            DocumentBaseline dedup;
            dedup.reserve(clean.size());
            for (const Pt2& p : clean) {
                if (dedup.empty() || p[0] - dedup.back()[0] > 1e-6) {
                    dedup.push_back(p);
                } else {
                    dedup.back()[1] = 0.5 * (dedup.back()[1] + p[1]);
                }
            }
            if (dedup.size() >= 2) {
                lines.push_back(std::move(dedup));
            }
        }
        if (lines.empty()) {
            throw std::invalid_argument("baselines must contain distinct x coordinates");
        }
    } else {
        double min_v = 0.0;
        double max_v = 0.0;
        const auto lum = extract_normalized_luminance(image, type, height, width, channels, min_v, max_v);
        if ((max_v - min_v) > 1e-12) {
            lines = detect_text_baselines(lum, height, width);
        }
    }

    const std::size_t n = height * width;
    if (lines.empty()) {
        std::vector<double> map_y(n);
        std::vector<double> map_x(n);
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                map_y[r * width + c] = static_cast<double>(r);
                map_x[r * width + c] = static_cast<double>(c);
            }
        }
        RemapOptions ropts;
        ropts.order = RemapOrder::linear;
        ropts.border = GaussianBorder::constant;
        ropts.cval = opts.cval;
        return remap_2d_into(
            image, map_y.data(), map_x.data(), output,
            type, PixelType::float64, type,
            height, width, channels, height, width, ropts);
    }

    // Build smooth 1D curve y_i(x) and arc-length parameterized x_src_i(x_dst) for each baseline.
    struct FittedLine {
        double y_target = 0.0;
        std::vector<double> x_src_at_col; // length num_cols
        std::vector<double> y_src_at_col; // length num_cols
    };

    const std::size_t sample_n = std::max<std::size_t>(width, 64);
    const double max_x = static_cast<double>(width > 1 ? width - 1 : 0);
    const double max_y = static_cast<double>(height > 1 ? height - 1 : 0);

    std::vector<FittedLine> fitted;
    fitted.reserve(lines.size());
    for (const auto& bl : lines) {
        std::vector<double> xs(bl.size());
        std::vector<double> ys(bl.size());
        for (std::size_t k = 0; k < bl.size(); ++k) {
            xs[k] = bl[k][0];
            ys[k] = bl[k][1];
        }
        Pchip1D y_of_x;
        y_of_x.build(xs, ys);

        // Compute target flat y across the baseline span.
        const double x_lo = std::clamp(xs.front(), 0.0, max_x);
        const double x_hi = std::clamp(xs.back(), 0.0, max_x);
        double sum_y = 0.0;
        const std::size_t avg_steps = 64;
        for (std::size_t k = 0; k < avg_steps; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(avg_steps - 1);
            sum_y += y_of_x.eval(x_lo + t * (x_hi - x_lo));
        }
        const double y_target = std::clamp(sum_y / static_cast<double>(avg_steps), 0.0, max_y);

        // Cumulative arc length along (x, y_of_x(x)) for x in [0, max_x].
        std::vector<double> s_grid(sample_n, 0.0);
        std::vector<double> x_grid(sample_n, 0.0);
        double prev_y = y_of_x.eval(0.0);
        for (std::size_t k = 0; k < sample_n; ++k) {
            const double x = (sample_n > 1)
                ? (static_cast<double>(k) / static_cast<double>(sample_n - 1)) * max_x
                : 0.0;
            x_grid[k] = x;
            const double y = y_of_x.eval(x);
            if (k > 0) {
                const double dx = x - x_grid[k - 1];
                const double dy = y - prev_y;
                s_grid[k] = s_grid[k - 1] + std::hypot(dx, dy);
            }
            prev_y = y;
        }
        const double total_len = s_grid.back();

        FittedLine fl;
        fl.y_target = y_target;
        fl.x_src_at_col.resize(opts.num_cols);
        fl.y_src_at_col.resize(opts.num_cols);

        Pchip1D x_of_s;
        if (total_len > 1e-9) {
            x_of_s.build(s_grid, x_grid);
        }

        for (std::size_t c = 0; c < opts.num_cols; ++c) {
            const double gx = (static_cast<double>(c) / static_cast<double>(opts.num_cols - 1)) * max_x;
            const double x_src = (total_len > 1e-9 && max_x > 0.0)
                ? x_of_s.eval((gx / max_x) * total_len)
                : gx;
            fl.x_src_at_col[c] = x_src;
            fl.y_src_at_col[c] = y_of_x.eval(x_src);
        }
        fitted.push_back(std::move(fl));
    }

    std::sort(fitted.begin(), fitted.end(), [](const FittedLine& a, const FittedLine& b) {
        return a.y_target < b.y_target;
    });

    // Deduplicate baselines whose target y values are within 1 pixel.
    std::vector<FittedLine> unique_lines;
    for (auto& fl : fitted) {
        if (unique_lines.empty() || fl.y_target - unique_lines.back().y_target >= 1.0) {
            unique_lines.push_back(std::move(fl));
        }
    }

    const std::size_t gh = opts.num_rows;
    const std::size_t gw = opts.num_cols;
    std::vector<double> grid_y(gh * gw, 0.0);
    std::vector<double> grid_x(gh * gw, 0.0);

    for (std::size_t c = 0; c < gw; ++c) {
        const double gx = (static_cast<double>(c) / static_cast<double>(gw - 1)) * max_x;
        const std::size_t m = unique_lines.size();

        std::vector<double> kn_y;
        std::vector<double> val_sy;
        std::vector<double> val_sx;
        kn_y.reserve(m + 2);
        val_sy.reserve(m + 2);
        val_sx.reserve(m + 2);

        const double first_yt = unique_lines.front().y_target;
        const double first_ys = unique_lines.front().y_src_at_col[c];
        const double first_xs = unique_lines.front().x_src_at_col[c];
        if (first_yt > 1e-3) {
            kn_y.push_back(0.0);
            val_sy.push_back(first_ys - first_yt);
            val_sx.push_back(first_xs);
        }
        for (const auto& fl : unique_lines) {
            kn_y.push_back(fl.y_target);
            val_sy.push_back(fl.y_src_at_col[c]);
            val_sx.push_back(fl.x_src_at_col[c]);
        }
        const double last_yt = unique_lines.back().y_target;
        const double last_ys = unique_lines.back().y_src_at_col[c];
        const double last_xs = unique_lines.back().x_src_at_col[c];
        if (last_yt < max_y - 1e-3) {
            kn_y.push_back(max_y);
            val_sy.push_back(last_ys + (max_y - last_yt));
            val_sx.push_back(last_xs);
        }

        Pchip1D sy_interp;
        Pchip1D sx_interp;
        sy_interp.build(kn_y, val_sy);
        sx_interp.build(kn_y, val_sx);

        for (std::size_t r = 0; r < gh; ++r) {
            const double gy = (static_cast<double>(r) / static_cast<double>(gh - 1)) * max_y;
            if (kn_y.size() == 1) {
                grid_y[r * gw + c] = gy + (val_sy[0] - kn_y[0]);
                grid_x[r * gw + c] = gx + (val_sx[0] - gx);
            } else {
                grid_y[r * gw + c] = sy_interp.eval(gy);
                grid_x[r * gw + c] = sx_interp.eval(gy);
            }
        }
    }

    const auto map_y = upsample_grid_bicubic(grid_y, gh, gw, height, width);
    const auto map_x = upsample_grid_bicubic(grid_x, gh, gw, height, width);

    RemapOptions ropts;
    ropts.order = RemapOrder::linear;
    ropts.border = GaussianBorder::constant;
    ropts.cval = opts.cval;
    return remap_2d_into(
        image, map_y.data(), map_x.data(), output,
        type, PixelType::float64, type,
        height, width, channels, height, width, ropts);
}

} // namespace slimcv
