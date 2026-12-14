#include "slimcv/isotropic_morphology.hpp"
#include "slimcv/expand_labels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

void sentinel_mask(std::size_t count, std::size_t rank, const std::size_t* shape,
                   const double* spacing, double radius, bool erosion, std::uint8_t* output) {
    // An EDT with no zero-valued site uses the external feature (-1, 0, ...).
    const std::uint8_t inside = static_cast<std::uint8_t>(!erosion);
    const std::uint8_t outside = static_cast<std::uint8_t>(erosion);
    if (radius >= 0x1p511) {
        std::memset(output, inside, count);
        return;
    }
    // Compute the exact largest double max_sq such that sqrt(max_sq) <= radius.
    double max_sq = radius * radius;
    while (max_sq > 0.0 && std::sqrt(max_sq) > radius)
        max_sq = std::nextafter(max_sq, 0.0);
    while (std::isfinite(max_sq)) {
        const double up = std::nextafter(max_sq, std::numeric_limits<double>::infinity());
        if (std::sqrt(up) <= radius)
            max_sq = up;
        else
            break;
    }

    if (rank == 1) {
        const auto n0 = shape[0];
        const double sp0 = spacing[0];
        std::size_t lo = 0, hi = n0;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            const double s0 = static_cast<double>(mid + 1) * sp0;
            if (s0 * s0 <= max_sq) lo = mid + 1;
            else hi = mid;
        }
        if (lo) std::memset(output, inside, lo);
        if (lo < n0) std::memset(output + lo, outside, n0 - lo);
        return;
    }

    const auto fill_row = [&](std::uint8_t* row_out, double outer_sq, const double* x_sq, std::size_t w) {
        std::size_t lo = 0, hi = w;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (outer_sq + x_sq[mid] <= max_sq) lo = mid + 1;
            else hi = mid;
        }
        if (lo) std::memset(row_out, inside, lo);
        if (lo < w) std::memset(row_out + lo, outside, w - lo);
    };

    const auto w = shape[rank - 1];
    const double sp_last = spacing[rank - 1];
    std::vector<double> x_sq(w);
    for (std::size_t x = 0; x < w; ++x) {
        const double s = static_cast<double>(x) * sp_last;
        x_sq[x] = s * s;
    }

    // Accumulate squared offsets in axis order. Once a prefix is outside
    // the radius, every remaining contiguous block at this level is too.
    const auto fill = [&](auto&& self, std::size_t axis, std::size_t elements,
                          double prefix, std::uint8_t* dst) -> void {
        const auto length = shape[axis];
        const auto stride = elements / length;
        for (std::size_t i = 0; i < length; ++i) {
            const double offset = static_cast<double>(i + (axis == 0)) * spacing[axis];
            const double squared = prefix + offset * offset;
            if (squared > max_sq) {
                std::memset(dst, outside, (length - i) * stride);
                break;
            }
            if (axis + 2 == rank)
                fill_row(dst, squared, x_sq.data(), w);
            else
                self(self, axis + 1, stride, squared, dst);
            dst += stride;
        }
    };
    fill(fill, 0, count, 0.0, output);
}

void threshold(const std::uint8_t* sites, std::size_t count, std::size_t rank,
               const std::size_t* shape, const double* spacing, double radius,
               bool erosion, std::uint8_t* output) {
    if (std::none_of(sites, sites + count, [](auto value) { return value != 0; })) {
        sentinel_mask(count, rank, shape, spacing, radius, erosion, output);
        return;
    }
    expand_labels_into(sites, count, rank, shape, spacing, radius, output, count);
    std::transform(output, output + count, output, [erosion](auto value) {
        return static_cast<std::uint8_t>((value != 0) != erosion);
    });
}

void apply(const std::uint8_t* image, std::size_t count, std::size_t rank,
           const std::size_t* shape, const double* spacing, double radius,
           bool erosion, std::uint8_t* output) {
    if (erosion) {
        std::vector<std::uint8_t> sites(count);
        std::transform(image, image + count, sites.begin(), [](auto value) { return value == 0; });
        threshold(sites.data(), count, rank, shape, spacing, radius, true, output);
    } else {
        threshold(image, count, rank, shape, spacing, radius, false, output);
    }
}

}  // namespace

void isotropic_morphology_into(const std::uint8_t* image, std::size_t image_count,
                               std::size_t rank, const std::size_t* shape,
                               const double* spacing, double radius, IsotropicOperation operation,
                               std::uint8_t* output, std::size_t output_count) {
    using Op = IsotropicOperation;
    if (!image || !output || !shape || !spacing || rank < 1 || rank > 4 ||
        (operation != Op::erosion && operation != Op::dilation &&
         operation != Op::opening && operation != Op::closing))
        throw std::invalid_argument("isotropic morphology requires valid buffers, rank and operation");
    constexpr std::size_t max_count = 64 * 1024 * 1024;
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto length = shape[axis];
        if (length == 0 || length > 65536 || count > max_count / length ||
            !(spacing[axis] >= 1.0 / 65536.0 && spacing[axis] <= 65536.0))
            throw std::invalid_argument("isotropic morphology shape or spacing is outside the native domain");
        count *= length;
    }
    if (image_count < count || output_count < count)
        throw std::invalid_argument("isotropic morphology buffers have insufficient extent");

    const bool final_erosion = operation == Op::erosion || operation == Op::closing;
    if (std::isnan(radius)) {
        std::fill_n(output, count, std::uint8_t{0});
    } else if (radius < 0 || std::isinf(radius)) {
        std::fill_n(output, count, static_cast<std::uint8_t>((radius < 0) == final_erosion));
    } else if (radius == 0) {
        std::transform(image, image + count, output, [](auto value) { return value != 0; });
    } else if (operation == Op::opening || operation == Op::closing) {
        std::vector<std::uint8_t> intermediate(count);
        apply(image, count, rank, shape, spacing, radius, !final_erosion, intermediate.data());
        apply(intermediate.data(), count, rank, shape, spacing, radius, final_erosion, output);
    } else {
        apply(image, count, rank, shape, spacing, radius, final_erosion, output);
    }
}

}  // namespace slimcv
