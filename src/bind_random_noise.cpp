#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include "slimcv/random_noise.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cfenv>

namespace nb = nanobind;

namespace {

void check_buffer(const slimcv::bindings::array& array) {
    if (!array.dtype().equal(slimcv::bindings::dtype::of<double>()) || !slimcv::bindings::is_native_byteorder(array) ||
        !slimcv::bindings::is_aligned_c(array) || slimcv::bindings::has_metadata(array.dtype()) ||
        array.ndim() < 1 || array.ndim() > 3 || array.size() < 1 || array.size() > 524288)
        throw nb::value_error("random_noise requires bounded C-order float64 storage");
    slimcv::bindings::check_array_storage(array);
}

slimcv::bindings::array_t<double> make_output(const slimcv::bindings::array& image) {
    return slimcv::bindings::empty_c_array<double>(image.shape(), static_cast<int>(image.ndim()));
}

slimcv::RandomNoiseDraw prepare_draw(const nb::object& input, double probability, const slimcv::bindings::array& image) {
    if (input.is_none())
        return {nullptr, 0, probability};
    if (!nb::isinstance<slimcv::bindings::array>(input))
        throw nb::value_error("random_noise requires an ndarray provider draw");
    const auto array = nb::borrow<slimcv::bindings::array>(input);
    check_buffer(array);
    if (array.size() != image.size())
        throw nb::value_error("random_noise draw has the wrong number of elements");
    return {static_cast<const double*>(array.data()), std::size_t(array.size()), probability};
}

}  // namespace

void bind_random_noise(nb::module_& module) {
    module.def("random_noise_round_to_nearest", [] { return std::fegetround() == FE_TONEAREST; });
    module.def("random_noise_apply_normal", [](const slimcv::bindings::array& image, const slimcv::bindings::array& noise, bool speckle) {
        check_buffer(image);
        check_buffer(noise);
        if (image.size() != noise.size())
            throw nb::value_error("random_noise provider draw has the wrong number of elements");
        auto output = make_output(image);
        check_buffer(image);
        check_buffer(noise);
        if (image.size() != noise.size() || !slimcv::bindings::shapes_equal(image, output))
            throw nb::value_error("random_noise buffer changed during allocation");
        const auto* values = static_cast<const double*>(image.data());
        const auto* samples = static_cast<const double*>(noise.data());
        const auto count = std::size_t(image.size());
        auto* result = output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::random_noise_normal_into(values, samples, result, count, speckle);
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("noise").noconvert(), nb::arg("speckle"));
    module.def("random_noise_apply_impulse", [](const slimcv::bindings::array& image, const nb::object& flipped,
               const nb::object& salted, double p, double q, double low) {
        check_buffer(image);
        auto output = make_output(image);
        check_buffer(image);
        if (!slimcv::bindings::shapes_equal(image, output))
            throw nb::value_error("random_noise image changed during allocation");
        const auto flip = prepare_draw(flipped, p, image);
        const auto salt = prepare_draw(salted, q, image);
        const auto* values = static_cast<const double*>(image.data());
        const auto count = std::size_t(image.size());
        auto* result = output.mutable_data();
        {
            nb::gil_scoped_release release;
            slimcv::random_noise_impulse_into(values, result, count, flip, salt, low);
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("flipped").none(), nb::arg("salted").none(),
       nb::arg("amount"), nb::arg("salt_ratio"), nb::arg("low"));
}
