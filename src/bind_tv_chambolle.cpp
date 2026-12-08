#include "slimcv/tv_chambolle.hpp"
#include "slimcv/tv_denoise.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unique_ptr.h>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace slimcv::detail {
TvDenoiseResult tv_chambolle_run_validated(const TvConstView&, const TvDenoiseWorkspace&,
    const TvDenoiseParameters&, TvDenoiseTrace*, bool);
}

namespace {
slimcv::TvScalarType scalar_type(const slimcv::bindings::array& value) {
    if (value.dtype().kind() != 'f' ||
        !slimcv::bindings::is_native_byteorder(value.dtype()))
        throw nb::type_error("TV stages require native float32 or float64 storage");
    if (value.itemsize() == 4) return slimcv::TvScalarType::float32;
    if (value.itemsize() == 8) return slimcv::TvScalarType::float64;
    throw nb::type_error("TV stages require native float32 or float64 storage");
}

std::vector<std::size_t> spatial_shape(const slimcv::bindings::array& value,
                                     Py_ssize_t first_axis = 0) {
    std::vector<std::size_t> shape;
    for (Py_ssize_t axis = first_axis; axis < value.ndim(); ++axis)
        shape.push_back(static_cast<std::size_t>(value.shape(axis)));
    return shape;
}

std::vector<std::ptrdiff_t> spatial_strides(const slimcv::bindings::array& value) {
    std::vector<std::ptrdiff_t> strides;
    for (Py_ssize_t axis = 0; axis < value.ndim(); ++axis)
        strides.push_back(static_cast<std::ptrdiff_t>(value.strides(axis)));
    return strides;
}

void require_writable(const slimcv::bindings::array& value) {
    if (!value.writeable()) throw nb::value_error("TV stage output is read-only");
}

void require_aligned_storage(const slimcv::bindings::array& value) {
    slimcv::bindings::check_array_storage(value);
}

void require_planes(const slimcv::bindings::array& value) {
    if (value.ndim() < 2 || value.ndim() > 5 ||
        value.shape(0) != value.ndim() - 1)
        throw nb::value_error("TV stage planes must have shape (D,)+spatial_shape");
    if (!(value.flags() & slimcv::bindings::array::c_style))
        throw nb::value_error("TV stage planes must be C contiguous");
}

slimcv::TvConstView const_view(const slimcv::bindings::array& value) {
    require_aligned_storage(value);
    return {value.data(), scalar_type(value), spatial_shape(value),
            spatial_strides(value)};
}

slimcv::TvView writable_view(slimcv::bindings::array& value) {
    require_aligned_storage(value);
    require_writable(value);
    return {value.mutable_data(), scalar_type(value), spatial_shape(value),
            spatial_strides(value)};
}

slimcv::TvConstPlanes const_planes(const slimcv::bindings::array& value) {
    require_aligned_storage(value);
    require_planes(value);
    return {value.data(), scalar_type(value), spatial_shape(value, 1)};
}

slimcv::TvPlanes writable_planes(slimcv::bindings::array& value) {
    require_aligned_storage(value);
    require_planes(value);
    require_writable(value);
    return {value.mutable_data(), scalar_type(value), spatial_shape(value, 1)};
}
}

// This bridge exposes only the private materialized stages. It performs no
// Python allocation, conversion, reduction, convergence or channel processing.
// Validate Python buffer metadata with the GIL held. The native entry validates
// shape/type/interval/alias relationships before writing; Python owners remain
// alive across the released-GIL call through the lambda's array arguments.
void bind_tv_chambolle(nb::module_& module) {
    module.attr("tv_chambolle_interface") = slimcv::tv_chambolle_interface;
    module.attr("tv_chambolle_capabilities") =
        nb::int_(slimcv::tv_chambolle_capabilities());
    module.def("tv_chambolle_divergence_into", [](slimcv::bindings::array p, slimcv::bindings::array d) {
        const auto input = const_planes(p);
        const auto output = writable_view(d);
        nb::gil_scoped_release release;
        slimcv::tv_chambolle_divergence_into(input, output);
    }, nb::arg("p").noconvert(), nb::arg("d").noconvert());
    module.def("tv_chambolle_gradient_into", [](slimcv::bindings::array out, slimcv::bindings::array g) {
        const auto input = const_view(out);
        const auto output = writable_planes(g);
        nb::gil_scoped_release release;
        slimcv::tv_chambolle_gradient_into(input, output);
    }, nb::arg("out").noconvert(), nb::arg("g").noconvert());
    module.def("tv_chambolle_norm_into", [](slimcv::bindings::array g, slimcv::bindings::array norm) {
        const auto input = const_planes(g);
        const auto output = writable_view(norm);
        nb::gil_scoped_release release;
        slimcv::tv_chambolle_norm_into(input, output);
    }, nb::arg("g").noconvert(), nb::arg("norm").noconvert());
    module.def("tv_chambolle_dual_into",
        [](slimcv::bindings::array p, slimcv::bindings::array g, slimcv::bindings::array denominator, double tau_work) {
            const auto output = writable_planes(p);
            const auto gradient = const_planes(g);
            const auto divisor = const_view(denominator);
            nb::gil_scoped_release release;
            slimcv::tv_chambolle_dual_into(output, gradient, divisor, tau_work);
        }, nb::arg("p").noconvert(), nb::arg("g").noconvert(),
           nb::arg("denominator").noconvert(), nb::arg("tau_work"));

    // A separate private finite-loop interface. Stage63 is never evidence of
    // loop support. Scalar/shape metadata and owner lifetimes are marshalled
    // with the GIL held; no dtype/itemsize or Python object access after release.
    module.attr("tv_chambolle_finite_interface") = slimcv::tv_denoise_interface;
    module.attr("tv_chambolle_finite_capabilities") = nb::int_(slimcv::tv_denoise_capabilities);
    module.attr("tv_chambolle_finite_profiles") = nb::make_tuple("1.24.4", "2.5.4");
    module.def("tv_chambolle_finite_run",
        [](slimcv::bindings::array image, slimcv::bindings::array p, slimcv::bindings::array g, slimcv::bindings::array d,
           double weight, double eps, std::size_t max_iterations,
           const std::string& profile, std::size_t buffer_elements, bool trace) {
            slimcv::TvReductionProfile reduction_profile;
            if (profile == "1.24.4") reduction_profile = slimcv::TvReductionProfile::numpy_1244_buffered;
            else if (profile.size() >= 2 && profile[0] == '2' && profile[1] == '.') reduction_profile = slimcv::TvReductionProfile::numpy_254_aligned_contiguous;
            else throw nb::value_error("TV finite loop requires an explicitly audited NumPy profile");
            if (image.ndim() < 1 || image.ndim() > 4 || image.size() == 0 || max_iterations < 1 || max_iterations > 20000) {
                PyErr_SetString(PyExc_NotImplementedError, "TV finite loop requires nonempty rank1..4 and iterations1..20000");
                throw nb::python_error();
            }
            auto input = const_view(image);
            std::vector<Py_ssize_t> shape;
            for (Py_ssize_t axis = 0; axis < image.ndim(); ++axis) shape.push_back(image.shape(axis));
            const slimcv::bindings::dtype dtype = image.dtype();
            auto out = slimcv::bindings::empty_c_array(dtype, shape.data(), int(shape.size()));
            auto norm = slimcv::bindings::empty_c_array(dtype, shape.data(), int(shape.size()));
            slimcv::bindings::revalidate_array(image, dtype, shape.data(), Py_ssize_t(shape.size()),
                false, false, false, false, "TV input changed during allocation");
            if (spatial_strides(image) != input.strides)
                throw nb::value_error("TV input strides changed during allocation");
            input.data = image.data();
            slimcv::TvDenoiseWorkspace workspace{
                writable_planes(p), writable_planes(g), writable_view(d),
                writable_view(out), writable_view(out), writable_view(norm),
                const_planes(p), const_planes(g), const_view(out), const_view(norm)};
            const slimcv::TvDenoiseParameters parameters{
                weight, eps, max_iterations, {reduction_profile, buffer_elements}};
            std::vector<slimcv::TvDenoiseTrace> rows(trace ? max_iterations : 0);
            slimcv::TvDenoiseResult result{};
            const char* reason = nullptr;
            auto* trace_data = trace ? rows.data() : nullptr;
            const auto squared_bytes = static_cast<std::size_t>(out.nbytes());
            {
                nb::gil_scoped_release release;
                // The shared SDK guard still requires a disjoint full-size
                // squared extent. Reserve it uninitialized for validation and
                // release it before the tiled reduction starts.
                {
                    std::unique_ptr<std::byte[]> reserved(new std::byte[squared_bytes]);
                    workspace.squared.data = reserved.get();
                    reason = slimcv::tv_denoise_ineligibility(input, workspace,
                        parameters, trace_data, rows.size());
                    workspace.squared.data = nullptr;
                }
                if (!reason)
                    result = slimcv::detail::tv_chambolle_run_validated(
                        input, workspace, parameters, trace_data, false);
            }
            if (reason != nullptr) {
                PyErr_SetString(PyExc_NotImplementedError, reason);
                throw nb::python_error();
            }
            nb::list trace_rows;
            if (trace) {
                for (std::size_t i = 0; i < result.iterations; ++i) {
                    const auto& row = rows[i];
                    trace_rows.append(nb::make_tuple(row.square_sum_bits, row.norm_sum_bits,
                        row.energy_bits, row.difference_bits, row.threshold_bits,
                        row.energy_is_float32, row.stopped));
                }
            }
            // Do not expose uninitialized internal out storage for the one-
            // iteration alias case. All numerical updates still ran in C++.
            nb::object returned = result.input_alias ? nb::object(image) : nb::object(out);
            return nb::make_tuple(returned, result.iterations, result.input_alias, trace_rows);
        }, nb::arg("image").noconvert(), nb::arg("p").noconvert(),
           nb::arg("g").noconvert(), nb::arg("d").noconvert(),
           nb::arg("weight"), nb::arg("eps"), nb::arg("max_iterations"),
           nb::arg("profile"), nb::arg("buffer_elements"), nb::arg("trace") = false);
}
