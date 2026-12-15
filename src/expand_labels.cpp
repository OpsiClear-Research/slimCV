#include "slimcv/expand_labels.hpp"
#include "slimcv/distance_transform.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

template<class T>
void expand_unsigned(const T* labels, std::size_t label_count,
                     std::size_t rank, const std::size_t* shape,
                     const double* sampling, double distance,
                     T* result, std::size_t result_count) {
    if (!labels || !result || !shape || !sampling || rank < 1 || rank > 4)
        throw std::invalid_argument("expand_labels requires valid storage and rank 1 to 4");
    constexpr std::size_t max_elements = 64 * 1024 * 1024;
    std::size_t count = 1;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const auto length = shape[axis];
        if (length == 0 || length > 65536 || count > max_elements / length ||
            !(sampling[axis] >= 1.0 / 65536.0 && sampling[axis] <= 65536.0))
            throw std::invalid_argument("expand_labels shape or spacing is outside the native domain");
        count *= length;
    }
    if (label_count < count || result_count < count)
        throw std::invalid_argument("expand_labels buffers have insufficient extent");
    if (!(distance >= 0)) {
        std::fill_n(result, count, T(0));
        return;
    }
    if (distance == 0) {
        std::copy_n(labels, count, result);
        return;
    }

    std::vector<std::uint8_t> mask(count);
    for (std::size_t i = 0; i < count; ++i) {
        mask[i] = labels[i] == 0 ? std::uint8_t{1} : std::uint8_t{0};
    }

    std::vector<std::uint64_t> features(count);
    const std::span<const std::size_t> shape_span(shape, rank);
    const std::span<const double> sampling_span(sampling, rank);

    if (std::isinf(distance)) {
        if (!distance_transform_edt_flat_into(
                mask.data(), shape_span, sampling_span, nullptr, features.data())) {
            std::fill_n(result, count, T(0));
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            result[i] = labels[features[i]];
        }
        return;
    }

    std::vector<double> distances(count);
    if (!distance_transform_edt_flat_into(
            mask.data(), shape_span, sampling_span, distances.data(), features.data())) {
        std::fill_n(result, count, T(0));
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        result[i] = distances[i] > distance ? T(0) : labels[features[i]];
    }
}

}  // namespace

template<class T>
void expand_labels_into(const T* labels, std::size_t label_count,
                        std::size_t rank, const std::size_t* shape,
                        const double* sampling, double distance,
                        T* result, std::size_t result_count) {
    // Corresponding signed and unsigned types may alias. The transform only
    // tests for zero and copies labels, so their bit patterns are sufficient.
    using U = std::make_unsigned_t<T>;
    expand_unsigned(reinterpret_cast<const U*>(labels), label_count, rank, shape,
                    sampling, distance, reinterpret_cast<U*>(result), result_count);
}

#define SLIMCV_INSTANTIATE_EXPANSION(T) \
    template void expand_labels_into<T>(const T*, std::size_t, std::size_t, const std::size_t*, \
                                        const double*, double, T*, std::size_t)
SLIMCV_INSTANTIATE_EXPANSION(std::int8_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint8_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int16_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint16_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int32_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint32_t);
SLIMCV_INSTANTIATE_EXPANSION(std::int64_t);
SLIMCV_INSTANTIATE_EXPANSION(std::uint64_t);
#undef SLIMCV_INSTANTIATE_EXPANSION

}  // namespace slimcv
