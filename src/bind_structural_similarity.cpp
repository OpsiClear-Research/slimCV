#include "slimcv/structural_similarity.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <array>

namespace nb = nanobind;

void bind_structural_similarity(nb::module_& module) {
    module.def("structural_similarity_score", [](const slimcv::bindings::array& left, const slimcv::bindings::array& right,
               std::size_t window, double data_range, bool use_sample_covariance) -> nb::object {
        if (left.ndim() < 1 || left.ndim() > 4 || !slimcv::bindings::shapes_equal(left, right))
            throw nb::value_error("SSIM inputs must have matching 1D to 4D shapes");
        using Float = slimcv::bindings::array_t<float, slimcv::bindings::array::c_style>;
        using Double = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;
        slimcv::PixelType type;
        if (Float::check_(left) && Float::check_(right)) type = slimcv::PixelType::float32;
        else if (Double::check_(left) && Double::check_(right)) type = slimcv::PixelType::float64;
        else throw nb::type_error("SSIM expects matching native C-order float32 or float64 inputs");

        slimcv::bindings::check_array_storage(left);
        slimcv::bindings::check_array_storage(right);
        if (!slimcv::bindings::is_aligned(left) || !slimcv::bindings::is_aligned(right))
            return nb::none();
        std::array<std::size_t, 4> dimensions;
        const auto rank = static_cast<std::size_t>(left.ndim());
        for (std::size_t i = 0; i < rank; ++i) dimensions[i] = static_cast<std::size_t>(left.shape(i));
        const std::span<const std::size_t> shape(dimensions.data(), rank);
        const auto* left_data = left.data();
        const auto* right_data = right.data();
        double score;
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted = slimcv::structural_similarity_score(left_data, right_data, type, shape,
                                                             window, data_range, use_sample_covariance, score);
        }
        if (!accepted) return nb::none();
        return nb::float_(score);
    }, nb::arg("left").noconvert(), nb::arg("right").noconvert(), nb::arg("window"),
       nb::arg("data_range"), nb::arg("use_sample_covariance"));
}
