#include "slimcv/isotropic_morphology.hpp"
#include "slimcv/distance_transform.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

void apply(const std::uint8_t* image, std::size_t count, std::size_t rank,
           const std::size_t* shape, const double* spacing, double radius,
           bool erosion, std::uint8_t* output) {
    std::vector<std::uint8_t> mask(count);
    if (erosion) {
        for (std::size_t i = 0; i < count; ++i) {
            mask[i] = image[i] != 0 ? std::uint8_t{1} : std::uint8_t{0};
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            mask[i] = image[i] == 0 ? std::uint8_t{1} : std::uint8_t{0};
        }
    }
    std::vector<double> distances(count);
    distance_transform_edt_into(
        mask.data(),
        std::span<const std::size_t>(shape, rank),
        std::span<const double>(spacing, rank),
        distances.data(),
        nullptr,
        /*workers=*/1);

    if (erosion) {
        for (std::size_t i = 0; i < count; ++i) {
            output[i] = distances[i] > radius ? std::uint8_t{1} : std::uint8_t{0};
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            output[i] = distances[i] <= radius ? std::uint8_t{1} : std::uint8_t{0};
        }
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
