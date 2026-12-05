#include "slimcv/piecewise_affine.hpp"
#include "bind_array_storage.hpp"

#include <algorithm>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {

template <class T> using Contiguous = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;

template <class T> bool valid(const Contiguous<T>& value) {
    if (reinterpret_cast<std::uintptr_t>(value.data()) % alignof(T)) return false;
    try {
        slimcv::bindings::check_array_storage(value);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

template <class Row, class T> std::vector<Row> unpack(const T* data, std::size_t count) {
    std::vector<Row> rows(count);
    for (auto& row : rows) {
        std::copy_n(data, row.size(), row.begin());
        data += row.size();
    }
    return rows;
}

} // namespace

void bind_piecewise_affine(nb::module_& module) {
    module.def("piecewise_affine_fit", [](const Contiguous<double>& src, const Contiguous<double>& dst,
                                         const Contiguous<std::int32_t>& simplices) -> nb::object {
        if (src.ndim() != 2 || dst.ndim() != 2 || src.shape(1) != 2 || dst.shape(1) != 2 ||
            src.shape(0) != dst.shape(0) || simplices.ndim() != 2 || simplices.shape(1) != 3 ||
            simplices.shape(0) > 2 * static_cast<Py_ssize_t>(slimcv::piecewise_affine_max_controls) ||
            !valid(src) || !valid(dst) || !valid(simplices)) return nb::none();
        const auto count = static_cast<std::size_t>(simplices.shape(0));
        const auto ordered = unpack<slimcv::PiecewiseSimplex>(simplices.data(), count);
        slimcv::PiecewiseAffineMesh mesh;
        const auto* source = src.data();
        const auto* destination = dst.data();
        const auto size = static_cast<std::size_t>(src.shape(0));
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::piecewise_affine_fit_mesh(source, destination, size, ordered.data(), count, mesh);
        }
        if (!supported) return nb::none();
        slimcv::bindings::array_t<double> matrices({simplices.shape(0), Py_ssize_t{3}, Py_ssize_t{3}});
        auto* data = matrices.mutable_data();
        for (const auto& matrix : mesh.matrices) data = std::copy(matrix.begin(), matrix.end(), data);
        return matrices;
    }, nb::arg("src").noconvert(), nb::arg("dst").noconvert(), nb::arg("simplices").noconvert());
    module.def("piecewise_affine_apply", [](const Contiguous<double>& triangles,
                                            const Contiguous<double>& matrices,
                                            const Contiguous<double>& coords) -> nb::object {
        if (coords.ndim() != 2 || coords.shape(1) != 2 || triangles.ndim() != 3 ||
            triangles.shape(1) != 3 || triangles.shape(2) != 2 || matrices.ndim() != 3 ||
            matrices.shape(1) != 3 || matrices.shape(2) != 3 || matrices.shape(0) != triangles.shape(0) ||
            matrices.shape(0) > 2 * static_cast<Py_ssize_t>(slimcv::piecewise_affine_max_controls) ||
            !valid(triangles) || !valid(matrices) || !valid(coords)) return nb::none();
        const auto count = static_cast<std::size_t>(triangles.shape(0));
        const auto native_triangles = unpack<slimcv::PiecewiseTriangle>(triangles.data(), count);
        const auto native_matrices = unpack<slimcv::PiecewiseMatrix>(matrices.data(), count);
        const auto points = static_cast<std::size_t>(coords.shape(0));
        slimcv::bindings::array_t<double> output({coords.shape(0), Py_ssize_t{2}});
        const Py_ssize_t coords_shape[]{Py_ssize_t(points), 2};
        slimcv::bindings::revalidate_array(coords, slimcv::bindings::dtype::of<double>(), coords_shape, 2,
            true, true, false, false, "piecewise_affine coords changed during allocation");
        const auto* coordinates = coords.data();
        auto* result = output.mutable_data();
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::piecewise_affine_apply(native_triangles.data(), native_matrices.data(),
                count, coordinates, points, result);
        }
        return supported ? nb::object(output) : nb::none();
    }, nb::arg("triangles").noconvert(), nb::arg("matrices").noconvert(), nb::arg("coords").noconvert());
}
