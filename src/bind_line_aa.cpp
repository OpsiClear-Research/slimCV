#include <slimcv/line_aa.hpp>
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_line_aa(nb::module_& module) {
    using namespace slimcv::bindings;
    module.def("draw_line_aa", [](Py_ssize_t r0, Py_ssize_t c0,
                                  Py_ssize_t r1, Py_ssize_t c1, int workers) -> nb::object {
        if (workers < 1 || workers > 1024)
            throw nb::value_error("drawing worker snapshot outside [1,1024]");
        slimcv::detail::DrawLineAAGeometry geometry;
        if (!slimcv::detail::draw_line_aa_prepare(r0, c0, r1, c1, geometry))
            return nb::none();
        std::size_t count;
        {
            optional_gil_release release(geometry.dr + geometry.dc >= 4095);
            count = slimcv::detail::draw_line_aa_count(geometry, workers);
        }
        // Audited C-int squared deltas bound the count well below Py_ssize_t.
        const Py_ssize_t shape[]{Py_ssize_t(count)};
        auto rows = empty_c_array<std::intptr_t>(shape);
        auto columns = empty_c_array<std::intptr_t>(shape);
        auto weights = empty_c_array<double>(shape);
        const slimcv::detail::DrawCoordinatePair output{
            rows.mutable_data(), columns.mutable_data(), 1, 1};
        auto* values = weights.mutable_data();
        {
            optional_gil_release release(count >= 4096);
            slimcv::detail::draw_line_aa_into(geometry, output, values, 1, workers);
        }
        return nb::make_tuple(rows, columns, weights);
    }, nb::arg("r0"), nb::arg("c0"), nb::arg("r1"), nb::arg("c1"), nb::arg("workers"));
}
