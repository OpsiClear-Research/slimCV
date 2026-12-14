#include "slimcv/random_walker.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <cfenv>
#include <cstdint>

namespace nb = nanobind;

namespace {
using slimcv::PixelType;

bool exact_array(nb::handle value) {
    return slimcv::bindings::is_exact_ndarray(value);
}

bool eligible(const slimcv::bindings::array& array) {
    return slimcv::bindings::is_aligned_c(array) && array.writeable()
           && !slimcv::bindings::has_metadata(array.dtype())
           && slimcv::bindings::is_native_byteorder(array.dtype());
}

std::optional<PixelType> data_type(const slimcv::bindings::dtype& dtype) {
    if (dtype.char_() == 'g') return std::nullopt;
    try {
        const auto type = slimcv::bindings::pixel_type(dtype);
        if (type == PixelType::uint8 || type == PixelType::float32 || type == PixelType::float64)
            return type;
    } catch (const nanobind::builtin_exception& ) {}
    return std::nullopt;
}

std::optional<PixelType> marker_type(const slimcv::bindings::dtype& dtype) {
    try {
        const auto type = slimcv::bindings::pixel_type(dtype);
        switch (type) {
            case PixelType::int8: case PixelType::uint8:
            case PixelType::int16: case PixelType::uint16:
            case PixelType::int32: case PixelType::uint32:
            case PixelType::int64: case PixelType::uint64:
                return type;
            default: break;
        }
    } catch (const nanobind::builtin_exception& ) {}
    return std::nullopt;
}

template<class T>
void write_labels(const std::vector<std::int64_t>& labels, void* output) {
    std::transform(labels.begin(), labels.end(), static_cast<T*>(output),
                   [](std::int64_t value) { return static_cast<T>(value); });
}

void write_labels(PixelType type, const std::vector<std::int64_t>& labels, void* output) {
    switch (type) {
        case PixelType::int8: write_labels<std::int8_t>(labels, output); break;
        case PixelType::uint8: write_labels<std::uint8_t>(labels, output); break;
        case PixelType::int16: write_labels<std::int16_t>(labels, output); break;
        case PixelType::uint16: write_labels<std::uint16_t>(labels, output); break;
        case PixelType::int32: write_labels<std::int32_t>(labels, output); break;
        case PixelType::uint32: write_labels<std::uint32_t>(labels, output); break;
        case PixelType::int64: write_labels<std::int64_t>(labels, output); break;
        case PixelType::uint64: write_labels<std::uint64_t>(labels, output); break;
        default: throw nb::type_error("random walker requires integer output labels");
    }
}

struct ProbabilityOutput {
    std::vector<Py_ssize_t>& shape;
    std::optional<slimcv::bindings::array>& array;

    static double* allocate(void* context, std::size_t classes) {
        auto& output = *static_cast<ProbabilityOutput*>(context);
        nb::gil_scoped_acquire acquire;
        output.shape.insert(output.shape.begin(), static_cast<Py_ssize_t>(classes));
        output.array.emplace(slimcv::bindings::dtype::of<double>(), output.shape);
        return static_cast<double*>(output.array->mutable_data());
    }
};
}  // namespace

void bind_random_walker(nb::module_& module) {
    module.def("random_walker", [](nb::handle data, nb::handle labels, double beta,
                                  double tolerance, double probability_tolerance,
                                  const std::vector<double>& spacing,
                                  bool return_probabilities) -> nb::object {
        if (!exact_array(data) || !exact_array(labels) || std::fegetround() != FE_TONEAREST)
            return nb::none();
        const auto image = nb::borrow<slimcv::bindings::array>(data);
        const auto markers = nb::borrow<slimcv::bindings::array>(labels);
        const auto rank = image.ndim();
        slimcv::RandomWalkerOptions options;
        if (rank < 1 || static_cast<std::size_t>(rank) > options.spacing.size() ||
            markers.ndim() != rank || spacing.size() > options.spacing.size() ||
            (!spacing.empty() && spacing.size() < static_cast<std::size_t>(rank)) ||
            !eligible(image) || !eligible(markers) || image.size() == 0 ||
            !std::equal(image.shape(), image.shape() + rank, markers.shape()))
            return nb::none();
        const auto input_type = data_type(image.dtype());
        const auto label_dtype = markers.dtype();
        const auto labels_type = marker_type(label_dtype);
        if (!input_type || !labels_type) return nb::none();

        slimcv::bindings::check_array_storage(image);
        slimcv::bindings::check_array_storage(markers);
        const std::vector<std::size_t> shape(image.shape(), image.shape() + rank);
        std::vector<Py_ssize_t> output_shape(image.shape(), image.shape() + rank);
        const auto* pixels = image.data();
        const auto* seeds = markers.data();
        options.beta = beta;
        options.tolerance = tolerance;
        options.probability_tolerance = probability_tolerance;
        std::copy(spacing.begin(), spacing.end(), options.spacing.begin());
        options.return_probabilities = return_probabilities;
        std::optional<slimcv::bindings::array> output;
        ProbabilityOutput probability_output{output_shape, output};
        std::optional<slimcv::RandomWalkerResult> result;
        {
            nb::gil_scoped_release release;
            result = slimcv::detail::random_walker_with_output(
                pixels, *input_type, seeds, *labels_type, shape, options,
                ProbabilityOutput::allocate, &probability_output);
        }
        if (!result) return nb::none();

        if (!return_probabilities) {
            output.emplace(label_dtype, output_shape);
            write_labels(*labels_type, result->labels, output->mutable_data());
        }
        return nb::make_tuple(*output, result->convergence_warning, result->probability_warning);
    }, nb::arg("data"), nb::arg("labels"), nb::arg("beta"), nb::arg("tol"),
       nb::arg("prob_tol"), nb::arg("spacing"), nb::arg("return_full_prob"));
}
