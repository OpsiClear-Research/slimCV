#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include "slimcv/marching_cubes.hpp"
#include "bind_array_storage.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace nb = nanobind;
namespace {

using Point = std::array<float, 3>;
using Face = std::array<Py_ssize_t, 3>;

struct CompactMesh {
    std::vector<Point> vertices, normals;
    std::vector<Face> faces;
    std::vector<float> values;
};

template<class T, std::size_t N>
slimcv::bindings::array_t<T> to_array(std::vector<std::array<T, N>> data) {
    static_assert(sizeof(std::array<T, N>) == sizeof(T) * N);
    slimcv::bindings::array_t<T> output({static_cast<Py_ssize_t>(data.size()), static_cast<Py_ssize_t>(N)});
    if (!data.empty()) {
        std::memcpy(output.mutable_data(), data.data(), data.size() * sizeof(data[0]));
    }
    return output;
}

slimcv::bindings::array_t<float> to_array(std::vector<float> data) {
    slimcv::bindings::array_t<float> output(static_cast<Py_ssize_t>(data.size()));
    if (!data.empty()) {
        std::memcpy(output.mutable_data(), data.data(), data.size() * sizeof(float));
    }
    return output;
}

template<class Mesh>
nb::tuple arrays(Mesh& mesh) {
    // Each NumPy root must own its allocation. Release the corresponding
    // native vector after its single copy, before allocating the next root.
    auto vertices = to_array(std::move(mesh.vertices));
    auto faces = to_array(std::move(mesh.faces));
    auto normals = to_array(std::move(mesh.normals));
    return nb::make_tuple(vertices, faces, normals, to_array(std::move(mesh.values)));
}

template<class Points, class Triangles, class Gradients, class Strengths>
CompactMesh compact_mesh(Py_ssize_t count, Py_ssize_t face_count, Points points,
                         Triangles triangles, Gradients gradients, Strengths strengths);

template<class Compact>
nb::tuple extract_mesh(const slimcv::bindings::array& volume, double level, int step, bool classic,
                       const nb::object& mask, Compact compact, bool descent) {
    slimcv::bindings::array mask_storage;
    if (!mask.is_none()) mask_storage = slimcv::bindings::cast_array(mask);
    if (volume.ndim() != 3 || !(volume.flags() & slimcv::bindings::array::c_style)
        || !volume.dtype().is(slimcv::bindings::dtype::of<float>())
        || reinterpret_cast<std::uintptr_t>(volume.data()) % alignof(float) || step < 1) {
        throw nb::value_error("invalid native marching cubes volume or step");
    }
    slimcv::bindings::check_array_storage(volume);
    const std::uint8_t* active = nullptr;
    if (!mask.is_none()) {
        const auto& array = mask_storage;
        if (array.ndim() != 3 || !(array.flags() & slimcv::bindings::array::c_style) ||
            (!array.dtype().is(slimcv::bindings::dtype::of<bool>()) && !array.dtype().is(slimcv::bindings::dtype::of<std::uint8_t>()))) {
            throw nb::value_error("invalid native marching cubes mask");
        }
        for (int i = 0; i < 3; ++i) {
            if (volume.shape(i) != array.shape(i)) throw nb::value_error("invalid marching cubes mask shape");
        }
        slimcv::bindings::check_array_storage(array);
        active = static_cast<const std::uint8_t*>(array.data());
    }
    const auto* data = static_cast<const float*>(volume.data());
    const std::array<std::size_t, 3> shape{
        static_cast<std::size_t>(volume.shape(0)), static_cast<std::size_t>(volume.shape(1)),
        static_cast<std::size_t>(volume.shape(2))};
    slimcv::MarchingCubesMesh mesh;
    {
        nb::gil_scoped_release release;
        mesh = slimcv::marching_cubes(data, shape, level, static_cast<std::size_t>(step), classic, active);
    }
    if (!mesh.vertices.empty() && compact()) {
        CompactMesh result;
        {
            nb::gil_scoped_release release;
            result = compact_mesh(
                static_cast<Py_ssize_t>(mesh.vertices.size()), static_cast<Py_ssize_t>(mesh.faces.size()),
                [&](auto row, auto col) { return mesh.vertices[row][2 - col]; },
                [&](auto row, auto col) { return mesh.faces[row][descent ? 2 - col : col]; },
                [&](auto row, auto col) { return mesh.normals[row][2 - col]; },
                [&](auto row) { return mesh.values[row]; });
            mesh = {};
        }
        return arrays(result);
    }
    return arrays(mesh);
}

nb::tuple extract(const slimcv::bindings::array& volume, double level, int step, bool classic,
                  const nb::object& mask, const nb::object& compact, bool descent) {
    return extract_mesh(volume, level, step, classic, mask, [&] {
        return PyCallable_Check(compact.ptr()) ? nb::cast<bool>(compact()) : nb::cast<bool>(compact);
    }, descent);
}

template<class T>
auto mesh_reader(const slimcv::bindings::array_t<T, 0>& array) {
    const auto* data = reinterpret_cast<const unsigned char*>(array.data());
    const auto row_stride = array.strides(0);
    const auto column_stride = array.ndim() == 2 ? array.strides(1) : 0;
    return [=](Py_ssize_t row, Py_ssize_t column = 0) {
        return *reinterpret_cast<const T*>(data + row * row_stride + column * column_stride);
    };
}

Py_ssize_t find_root(std::vector<Py_ssize_t>& representative, Py_ssize_t index) {
    while (representative[index] != index) {
        representative[index] = representative[representative[index]];
        index = representative[index];
    }
    return index;
}

// Replicate the representative selection and face order of the public API.
template<class Points, class Triangles, class Gradients, class Strengths>
CompactMesh compact_mesh(Py_ssize_t count, Py_ssize_t face_count, Points points,
                         Triangles triangles, Gradients gradients, Strengths strengths) {
    CompactMesh result;
    std::vector<Py_ssize_t> representative(static_cast<std::size_t>(count));
    std::iota(representative.begin(), representative.end(), Py_ssize_t{0});
    result.faces.reserve(static_cast<std::size_t>(face_count));
    for (Py_ssize_t i = 0; i < face_count; ++i) {
        Face face{triangles(i, 0), triangles(i, 1), triangles(i, 2)};
        for (auto vertex : face) {
            if (vertex < 0 || vertex >= count)
                throw std::invalid_argument("invalid marching cubes vertex index");
        }
        bool valid = true;
        for (int first = 0; first < 2; ++first) {
            const auto a = face[first];
            for (int second = first + 1; second < 3; ++second) {
                const auto b = face[second];
                if (points(a, 0) == points(b, 0) && points(a, 1) == points(b, 1) &&
                    points(a, 2) == points(b, 2)) {
                    const auto root_a = find_root(representative, a);
                    const auto root_b = find_root(representative, b);
                    representative[std::max(root_a, root_b)] = std::min(root_a, root_b);
                    valid = false;
                }
            }
        }
        if (valid) result.faces.push_back(face);
    }
    std::vector<Py_ssize_t> compact(static_cast<std::size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (representative[i] == i) {
            compact[i] = static_cast<Py_ssize_t>(result.vertices.size());
            result.vertices.push_back({points(i, 0), points(i, 1), points(i, 2)});
            result.normals.push_back({gradients(i, 0), gradients(i, 1), gradients(i, 2)});
            result.values.push_back(strengths(i));
        }
    }
    for (auto& face : result.faces) {
        for (auto& vertex : face) vertex = compact[find_root(representative, vertex)];
    }
    return result;
}

nb::tuple remove_degenerate(const slimcv::bindings::array_t<float, 0>& vertices,
                            const slimcv::bindings::array_t<std::int32_t, 0>& faces,
                            const slimcv::bindings::array_t<float, 0>& normals,
                            const slimcv::bindings::array_t<float, 0>& values) {
    if (vertices.ndim() != 2 || vertices.shape(1) != 3 ||
        faces.ndim() != 2 || faces.shape(1) != 3 ||
        normals.ndim() != 2 || normals.shape(1) != 3 || normals.shape(0) != vertices.shape(0) ||
        values.ndim() != 1 || values.shape(0) != vertices.shape(0)) {
        throw nb::value_error("invalid native marching cubes mesh");
    }
    for (const auto* array : {static_cast<const slimcv::bindings::array*>(&vertices),
                              static_cast<const slimcv::bindings::array*>(&faces),
                              static_cast<const slimcv::bindings::array*>(&normals),
                              static_cast<const slimcv::bindings::array*>(&values)}) {
        slimcv::bindings::check_array_storage(*array);
        if (reinterpret_cast<std::uintptr_t>(array->data()) % alignof(float)) {
            throw nb::value_error("unaligned marching cubes mesh");
        }
        for (Py_ssize_t d = 0; d < array->ndim(); ++d) {
            if (array->strides(d) % static_cast<Py_ssize_t>(alignof(float))) {
                throw nb::value_error("unaligned marching cubes mesh stride");
            }
        }
    }
    const auto points = mesh_reader(vertices);
    const auto triangles = mesh_reader(faces);
    const auto gradients = mesh_reader(normals);
    const auto strengths = mesh_reader(values);
    const auto vertex_count = vertices.shape(0), face_count = faces.shape(0);
    CompactMesh result;
    {
        nb::gil_scoped_release release;
        result = compact_mesh(vertex_count, face_count, points, triangles, gradients, strengths);
    }
    return arrays(result);
}

}  // namespace

namespace slimcv::bindings {
bool surface_level_in_range(const array_t<float, array::c_style>& volume, const nb::float_& level) {
    // float(level) can call Python and change the input; validate the live
    // extent before borrowing it. Reductions must propagate *any* NaN.
    if (volume.ndim() != 3 || volume.size() < 1 || volume.dtype().num() != NPY_FLOAT ||
        !PyArray_ISCARRAY_RO(volume.array_ptr()) || !PyArray_ISNOTSWAPPED(volume.array_ptr()))
        throw nb::value_error("invalid native marching cubes volume");
    check_array_storage_with_buffers(volume);
    const auto* data = volume.data();
    const auto n = volume.size();
    const double iso = PyFloat_AS_DOUBLE(level.ptr());
    float low = data[0], high = low;
    {
        nb::gil_scoped_release release;
        // Once two samples bracket the level, neither a more extreme
        // sample nor a later NaN can make the NumPy range check fail.
        for (Py_ssize_t i = 1; i < n && (iso < low || iso > high); ++i) {
            const auto value = data[i];
            if (std::isnan(value)) { low = high = value; break; }
            if (value < low) low = value;
            if (value > high) high = value;
        }
    }
    // Compare actual float32 NumPy scalars: Python-float promotion (and
    // overflow policy at the float32 boundary) differs between NumPy 1 and 2.
    const auto dt = dtype::of<float>();
    auto scalar = [&](float v) {
        auto result = nb::steal<nb::object>(PyArray_Scalar(&v, dt.descr(), nullptr));
        if (!result) throw nb::python_error();
        return result;
    };
    return !(level < scalar(low) || level > scalar(high));
}

nb::tuple api_marching_mesh(const array& volume, double level, int step, bool classic, const nb::object& mask,
                            const nb::object& spacing, bool valid_direction, bool compact, bool descent,
                            bool& unit_spacing) {
    return extract_mesh(volume, level, step, classic, mask, [&] {
        // Do not run spacing callbacks on an empty mesh or before a direction
        // error. Non-unit spacing must be multiplied before testing degeneracy.
        if (!valid_direction) return false;
        auto eq = nb::module_::import_("numpy").attr("array_equal")(spacing, nb::make_tuple(1, 1, 1));
        const int unit = PyObject_IsTrue(eq.ptr());
        if (unit < 0) throw nb::python_error();
        unit_spacing = unit != 0;
        return compact && unit_spacing;
    }, descent);
}
} // namespace slimcv::bindings

void bind_marching_cubes(nb::module_& module) {
    module.def("measure_marching_cubes", &extract, nb::arg("volume").noconvert(),
               nb::arg("level"), nb::arg("step"), nb::arg("classic"), nb::arg("mask").none(),
               nb::arg("compact") = false, nb::arg("descent") = false);
    module.def("measure_marching_cubes_remove_degenerate", &remove_degenerate,
               nb::arg("vertices").noconvert(), nb::arg("faces").noconvert(),
               nb::arg("normals").noconvert(), nb::arg("values").noconvert());
    module.def("measure_marching_cubes_check_storage", &slimcv::bindings::check_array_storage,
               nb::arg("array").noconvert());
}
