#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/morphology_chords.hpp"
#include "slimcv/parallel_scan.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace sp = slimcv::spatial;
using namespace nb::literals;

void bind_chords_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_geometry_spatial(nanobind::module_& sub, nanobind::list& names);
void bind_tilted_transform(nanobind::module_& sub, nanobind::list& names);
void bind_histogram_exposure(nanobind::module_& sub, nanobind::list& names);

namespace {

slimcv::MorphologyMode parse_morph_mode(const std::string& mode) {
    if (mode == "reflect") return slimcv::MorphologyMode::reflect;
    if (mode == "constant") return slimcv::MorphologyMode::constant;
    if (mode == "nearest") return slimcv::MorphologyMode::nearest;
    if (mode == "mirror") return slimcv::MorphologyMode::mirror;
    if (mode == "wrap") return slimcv::MorphologyMode::wrap;
    if (mode == "max") return slimcv::MorphologyMode::maximum;
    if (mode == "min") return slimcv::MorphologyMode::minimum;
    if (mode == "ignore") return slimcv::MorphologyMode::ignore;
    throw nb::value_error(("unsupported mode, got '" + mode + "'").c_str());
}

b::array prepare_morph_input(nb::handle obj) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    if (!b::is_native_byteorder(arr)) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(arr, true, "unable to prepare contiguous image");
}

std::vector<std::size_t> size_shape_of(const b::array& arr) {
    std::vector<std::size_t> out(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        out[static_cast<std::size_t>(d)] = static_cast<std::size_t>(arr.shape(d));
    }
    return out;
}

std::vector<Py_ssize_t> py_shape_of(const b::array& arr) {
    return {arr.shape(), arr.shape() + arr.ndim()};
}

b::array chord_morph_py(
    nb::handle image_obj,
    nb::handle footprint_obj,
    const std::string& mode_str,
    double cval,
    bool erode) {
    const auto mode = parse_morph_mode(mode_str);
    auto input = prepare_morph_input(image_obj);
    if (input.ndim() == 0) {
        throw nb::value_error("morphology requires a non-scalar image");
    }
    const auto in_type = b::pixel_type(input.dtype());

    auto fp_raw = b::as_array(footprint_obj);
    b::check_array_storage_with_buffers(fp_raw);
    auto fp = b::as_c_array<bool>(fp_raw);
    if (fp.ndim() != input.ndim()) {
        throw nb::value_error("footprint and image must have the same rank");
    }

    const auto in_shape = size_shape_of(input);
    const auto fp_shape = size_shape_of(fp);
    const auto py_shape = py_shape_of(input);
    auto result = b::empty_c_array(input.dtype(), py_shape.data(), static_cast<int>(py_shape.size()));

    b::revalidate_array(input, input.dtype(), py_shape.data(), py_shape.size(),
                        true, true, false, true, "chord morphology image changed during setup");

    const void* in_ptr = input.data();
    void* out_ptr = result.mutable_data();
    const auto* fp_ptr = reinterpret_cast<const std::uint8_t*>(fp.data());
    const auto numel = static_cast<std::size_t>(input.size());

    {
        b::optional_gil_release release(numel >= 4096);
        slimcv::chord_morphology_into(in_ptr, out_ptr, in_type, in_shape, fp_ptr, fp_shape, erode, mode, cval);
    }
    return result;
}

b::array hit_or_miss_py(nb::handle image_obj, nb::handle s1_obj, nb::handle s2_obj) {
    auto img_raw = b::as_array(image_obj);
    b::check_array_storage_with_buffers(img_raw);
    auto img = b::as_c_array<bool>(img_raw);
    if (img.ndim() == 0) {
        throw nb::value_error("hit_or_miss requires a non-scalar image");
    }

    auto s1_raw = b::as_array(s1_obj);
    b::check_array_storage_with_buffers(s1_raw);
    auto s1 = b::as_c_array<bool>(s1_raw);
    if (s1.ndim() != img.ndim()) {
        throw nb::value_error("structure1 and image must have the same rank");
    }

    b::array_t<bool, b::array::c_style> s2;
    const std::uint8_t* s2_ptr = nullptr;
    std::vector<std::size_t> s2_shape;
    if (!s2_obj.is_none()) {
        auto s2_raw = b::as_array(s2_obj);
        b::check_array_storage_with_buffers(s2_raw);
        s2 = b::as_c_array<bool>(s2_raw);
        if (s2.ndim() != img.ndim()) {
            throw nb::value_error("structure2 and image must have the same rank");
        }
        s2_ptr = reinterpret_cast<const std::uint8_t*>(s2.data());
        s2_shape = size_shape_of(s2);
    }

    const auto shape = size_shape_of(img);
    const auto s1_shape = size_shape_of(s1);
    const auto py_shape = py_shape_of(img);
    auto result = b::alloc_c_array<bool>(py_shape);

    const auto* in_ptr = reinterpret_cast<const std::uint8_t*>(img.data());
    auto* out_ptr = reinterpret_cast<std::uint8_t*>(result.mutable_data());
    const auto* s1_ptr = reinterpret_cast<const std::uint8_t*>(s1.data());
    const auto numel = static_cast<std::size_t>(img.size());

    {
        b::optional_gil_release release(numel >= 4096);
        slimcv::hit_or_miss_into(in_ptr, out_ptr, shape, s1_ptr, s1_shape, s2_ptr, s2_shape);
    }
    return result;
}

b::array nonflat_morph_py(
    nb::handle image_obj,
    nb::handle se_obj,
    const std::string& mode_str,
    double cval,
    bool erode) {
    const auto mode = parse_morph_mode(mode_str);
    auto input = prepare_morph_input(image_obj);
    if (input.ndim() == 0) {
        throw nb::value_error("nonflat morphology requires a non-scalar image");
    }
    const auto in_type = b::pixel_type(input.dtype());

    auto se_raw = b::as_array(se_obj);
    b::check_array_storage_with_buffers(se_raw);
    auto se = b::as_c_array<double>(se_raw);
    if (se.ndim() != input.ndim()) {
        throw nb::value_error("structuring_element and image must have the same rank");
    }

    const auto in_shape = size_shape_of(input);
    const auto se_shape = size_shape_of(se);
    const auto py_shape = py_shape_of(input);
    auto result = b::empty_c_array(input.dtype(), py_shape.data(), static_cast<int>(py_shape.size()));

    b::revalidate_array(input, input.dtype(), py_shape.data(), py_shape.size(),
                        true, true, false, true, "nonflat morphology image changed during setup");

    const void* in_ptr = input.data();
    void* out_ptr = result.mutable_data();
    const double* se_ptr = se.data();
    const auto numel = static_cast<std::size_t>(input.size());

    {
        b::optional_gil_release release(numel >= 4096);
        slimcv::nonflat_morphology_into(in_ptr, out_ptr, in_type, in_shape, se_ptr, se_shape, erode, mode, cval);
    }
    return result;
}

b::array_t<double, b::array::c_style> prepare_points_2d(nb::handle obj, const char* name, std::size_t expected_cols = 2) {
    auto raw = b::as_array(obj, 2);
    if (raw.ndim() != 2 || static_cast<std::size_t>(raw.shape(1)) != expected_cols) {
        throw nb::value_error((std::string(name) + " must be a 2D array with " + std::to_string(expected_cols) + " columns").c_str());
    }
    return b::as_c_array<double>(raw);
}

b::array tilted_integral_image_py(nb::handle image_obj) {
    auto input = prepare_morph_input(image_obj);
    if (input.ndim() != 2) {
        throw nb::value_error("tilted_integral_image requires a 2D image");
    }
    const auto dtype = b::pixel_type(input.dtype());
    const auto rows = static_cast<std::size_t>(input.shape(0));
    const auto cols = static_cast<std::size_t>(input.shape(1));
    const Py_ssize_t py_in_shape[2]{input.shape(0), input.shape(1)};

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(rows + 1), static_cast<Py_ssize_t>(cols + 2)});
    b::revalidate_array(input, input.dtype(), py_in_shape, 2,
                        true, true, false, true, "tilted_integral_image input changed during setup");
    const void* in_ptr = input.data();
    double* out_ptr = out.mutable_data();
    {
        b::optional_gil_release release(rows * cols >= 4096);
        slimcv::tilted_integral_image_into(in_ptr, out_ptr, dtype, rows, cols);
    }
    return out;
}

bool is_scalar_int(nb::handle obj) {
    return PyLong_Check(obj.ptr()) || PyArray_IsScalar(obj.ptr(), Integer);
}

std::vector<std::size_t> parse_bins_nd(nb::handle bins_obj, std::size_t dims) {
    if (is_scalar_int(bins_obj)) {
        const Py_ssize_t bval = nb::cast<Py_ssize_t>(bins_obj);
        if (bval <= 0) {
            throw nb::value_error("bins must be positive");
        }
        return std::vector<std::size_t>(dims, static_cast<std::size_t>(bval));
    }
    if (!PySequence_Check(bins_obj.ptr()) && !PyArray_Check(bins_obj.ptr())) {
        throw nb::type_error("bins must be an int or a sequence of ints");
    }
    const auto seq = nb::cast<std::vector<Py_ssize_t>>(bins_obj);
    if (seq.size() != dims) {
        throw nb::value_error("bins sequence length must match feature dimension");
    }
    std::vector<std::size_t> out(dims);
    for (std::size_t d = 0; d < dims; ++d) {
        if (seq[d] <= 0) {
            throw nb::value_error("each bin count must be positive");
        }
        out[d] = static_cast<std::size_t>(seq[d]);
    }
    return out;
}

std::optional<std::vector<std::pair<double, double>>> parse_ranges_nd(nb::handle ranges_obj, std::size_t dims) {
    if (ranges_obj.is_none()) {
        return std::nullopt;
    }
    if (!PySequence_Check(ranges_obj.ptr()) && !PyArray_Check(ranges_obj.ptr())) {
        throw nb::type_error("ranges must be None or a sequence of (low, high) pairs");
    }
    const Py_ssize_t len = nb::len(ranges_obj);
    std::vector<std::pair<double, double>> out;
    // Allow (low, high) directly when dims == 1
    if (dims == 1 && len == 2 && !PySequence_Check(nb::handle(ranges_obj[0]).ptr())) {
        out.emplace_back(nb::cast<double>(ranges_obj[0]), nb::cast<double>(ranges_obj[1]));
        return out;
    }
    if (static_cast<std::size_t>(len) != dims) {
        throw nb::value_error("ranges length must match feature dimension");
    }
    out.reserve(dims);
    for (Py_ssize_t d = 0; d < len; ++d) {
        nb::handle item = ranges_obj[d];
        if (nb::len(item) != 2) {
            throw nb::value_error("each range entry must be a (low, high) pair");
        }
        out.emplace_back(nb::cast<double>(item[0]), nb::cast<double>(item[1]));
    }
    return out;
}

nb::tuple histogram_nd_py(
    nb::handle image_obj,
    nb::handle bins_obj,
    nb::handle ranges_obj,
    nb::handle mask_obj,
    bool density) {
    auto input = prepare_morph_input(image_obj);
    if (input.ndim() == 0) {
        throw nb::value_error("histogram_nd requires a non-scalar array");
    }
    const auto dtype = b::pixel_type(input.dtype());

    // Infer feature dims and sample count
    std::size_t dims = 1;
    std::size_t num_samples = static_cast<std::size_t>(input.size());
    std::vector<Py_ssize_t> spatial_shape;

    if (input.ndim() == 1) {
        dims = 1;
        spatial_shape = {input.shape(0)};
    } else if (input.ndim() == 2) {
        const auto cols = static_cast<std::size_t>(input.shape(1));
        bool treat_as_samples = false;
        if (cols > 1) {
            if (!is_scalar_int(bins_obj) && (PySequence_Check(bins_obj.ptr()) || PyArray_Check(bins_obj.ptr()))) {
                if (static_cast<std::size_t>(nb::len(bins_obj)) == cols) {
                    treat_as_samples = true;
                }
            }
            if (!ranges_obj.is_none() && (PySequence_Check(ranges_obj.ptr()) || PyArray_Check(ranges_obj.ptr()))) {
                const Py_ssize_t rlen = nb::len(ranges_obj);
                if (static_cast<std::size_t>(rlen) == cols &&
                    rlen > 0 && PySequence_Check(nb::handle(ranges_obj[0]).ptr())) {
                    treat_as_samples = true;
                }
            }
            if (!mask_obj.is_none()) {
                auto m_probe = b::as_array(mask_obj);
                if (m_probe.ndim() == 1 && m_probe.shape(0) == input.shape(0)) {
                    treat_as_samples = true;
                }
            }
        }
        if (treat_as_samples) {
            dims = cols;
            num_samples = static_cast<std::size_t>(input.shape(0));
            spatial_shape = {input.shape(0)};
        } else {
            dims = 1;
            spatial_shape = {input.shape(0), input.shape(1)};
        }
    } else {
        dims = static_cast<std::size_t>(input.shape(input.ndim() - 1));
        if (dims == 0) {
            throw nb::value_error("channel dimension must be positive");
        }
        num_samples = static_cast<std::size_t>(input.size()) / dims;
        spatial_shape.assign(input.shape(), input.shape() + input.ndim() - 1);
    }

    const auto bins = parse_bins_nd(bins_obj, dims);
    const auto ranges_opt = parse_ranges_nd(ranges_obj, dims);
    const auto* ranges_ptr = ranges_opt.has_value() ? &(*ranges_opt) : nullptr;

    b::array_t<bool, b::array::c_style> mask_arr;
    const std::uint8_t* mask_ptr = nullptr;
    if (!mask_obj.is_none()) {
        auto m_raw = b::as_array(mask_obj);
        b::check_array_storage_with_buffers(m_raw);
        mask_arr = b::as_c_array<bool>(m_raw);
        if (!b::shapes_equal(mask_arr, spatial_shape.data(), static_cast<Py_ssize_t>(spatial_shape.size()))) {
            throw nb::value_error("mask shape does not match spatial shape of image");
        }
        mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
    }

    slimcv::HistogramNDResult res;
    {
        const void* in_ptr = input.data();
        b::optional_gil_release release(num_samples * dims >= 4096);
        res = slimcv::histogram_nd_typed(in_ptr, dtype, num_samples, dims, bins, ranges_ptr, mask_ptr, density);
    }

    std::vector<Py_ssize_t> hist_shape(dims);
    for (std::size_t d = 0; d < dims; ++d) {
        hist_shape[d] = static_cast<Py_ssize_t>(res.bins[d]);
    }
    auto hist_out = b::alloc_c_array<double>(hist_shape);
    if (!res.hist.empty()) {
        std::memcpy(hist_out.mutable_data(), res.hist.data(), res.hist.size() * sizeof(double));
    }

    nb::list edges_list;
    for (std::size_t d = 0; d < dims; ++d) {
        auto e_arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.edges[d].size())});
        std::memcpy(e_arr.mutable_data(), res.edges[d].data(), res.edges[d].size() * sizeof(double));
        edges_list.append(std::move(e_arr));
    }

    return nb::make_tuple(std::move(hist_out), std::move(edges_list));
}

b::array backproject_histogram_py(
    nb::handle image_obj,
    nb::handle hist_obj,
    nb::handle ranges_obj,
    double scale) {
    auto input = prepare_morph_input(image_obj);
    const auto img_dtype = b::pixel_type(input.dtype());

    auto hist_raw = b::as_array(hist_obj);
    b::check_array_storage_with_buffers(hist_raw);
    auto hist_arr = b::as_c_array<double>(hist_raw);
    if (hist_arr.ndim() == 0) {
        throw nb::value_error("hist must have at least 1 dimension");
    }

    const auto dims = static_cast<std::size_t>(hist_arr.ndim());
    std::vector<std::size_t> bins(dims);
    for (std::size_t d = 0; d < dims; ++d) {
        if (hist_arr.shape(static_cast<Py_ssize_t>(d)) <= 0) {
            throw nb::value_error("hist dimensions must be positive");
        }
        bins[d] = static_cast<std::size_t>(hist_arr.shape(static_cast<Py_ssize_t>(d)));
    }

    Py_ssize_t rows = 0;
    Py_ssize_t cols = 0;
    if (input.ndim() == 2 && dims == 1) {
        rows = input.shape(0);
        cols = input.shape(1);
    } else if (input.ndim() == 3 && static_cast<std::size_t>(input.shape(2)) == dims) {
        rows = input.shape(0);
        cols = input.shape(1);
    } else {
        throw nb::value_error("image shape and hist dimensions are incompatible");
    }

    const auto ranges_opt = parse_ranges_nd(ranges_obj, dims);
    const auto* ranges_ptr = ranges_opt.has_value() ? &(*ranges_opt) : nullptr;

    auto out = b::alloc_c_array<double>({rows, cols});
    const std::size_t num_pixels = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const void* in_ptr = input.data();
    const double* hist_ptr = hist_arr.data();
    double* out_ptr = out.mutable_data();

    {
        b::optional_gil_release release(num_pixels * dims >= 4096);
        slimcv::backproject_histogram_typed(
            in_ptr, img_dtype, num_pixels, dims, hist_ptr, bins, ranges_ptr, scale, out_ptr);
    }
    return out;
}

} // namespace

void bind_chords_morphology(nanobind::module_& sub, nanobind::list& names) {
    sub.def("chord_erosion",
            [](nb::handle image, nb::handle footprint, const std::string& mode, double cval) {
                return chord_morph_py(image, footprint, mode, cval, true);
            },
            "image"_a, "footprint"_a, nb::kw_only(), "mode"_a = "reflect", "cval"_a = 0.0);
    sub.def("chord_dilation",
            [](nb::handle image, nb::handle footprint, const std::string& mode, double cval) {
                return chord_morph_py(image, footprint, mode, cval, false);
            },
            "image"_a, "footprint"_a, nb::kw_only(), "mode"_a = "reflect", "cval"_a = 0.0);
    sub.def("hit_or_miss",
            &hit_or_miss_py,
            "image"_a, "structure1"_a, "structure2"_a = nb::none());
    sub.def("nonflat_erosion",
            [](nb::handle image, nb::handle structuring_element, const std::string& mode, double cval) {
                return nonflat_morph_py(image, structuring_element, mode, cval, true);
            },
            "image"_a, "structuring_element"_a, nb::kw_only(), "mode"_a = "reflect", "cval"_a = 0.0);
    sub.def("nonflat_dilation",
            [](nb::handle image, nb::handle structuring_element, const std::string& mode, double cval) {
                return nonflat_morph_py(image, structuring_element, mode, cval, false);
            },
            "image"_a, "structuring_element"_a, nb::kw_only(), "mode"_a = "reflect", "cval"_a = 0.0);

    for (const char* name : {"chord_erosion", "chord_dilation", "hit_or_miss", "nonflat_erosion", "nonflat_dilation"}) {
        names.append(name);
    }
}

void bind_geometry_spatial(nanobind::module_& sub, nanobind::list& names) {
    nb::class_<sp::Delaunay2D>(sub, "Delaunay")
        .def(nb::new_([](nb::handle points_obj) {
            auto pts = prepare_points_2d(points_obj, "points", 2);
            const auto n = static_cast<std::size_t>(pts.shape(0));
            const double* ptr = pts.data();
            nb::gil_scoped_release release;
            return std::make_unique<sp::Delaunay2D>(ptr, n);
        }), "points"_a)
        .def_prop_ro("simplices", [](const sp::Delaunay2D& self) {
            const auto m = static_cast<Py_ssize_t>(self.num_simplices());
            auto out = b::alloc_c_array<std::int64_t>({m, Py_ssize_t{3}});
            if (m > 0) {
                std::memcpy(out.mutable_data(), self.simplices().data(), self.simplices().size() * sizeof(std::int64_t));
            }
            return out;
        })
        .def_prop_ro("neighbors", [](const sp::Delaunay2D& self) {
            const auto m = static_cast<Py_ssize_t>(self.num_simplices());
            auto out = b::alloc_c_array<std::int64_t>({m, Py_ssize_t{3}});
            if (m > 0) {
                std::memcpy(out.mutable_data(), self.neighbors().data(), self.neighbors().size() * sizeof(std::int64_t));
            }
            return out;
        })
        .def_prop_ro("points", [](const sp::Delaunay2D& self) {
            const auto n = static_cast<Py_ssize_t>(self.num_points());
            auto out = b::alloc_c_array<double>({n, Py_ssize_t{2}});
            if (n > 0) {
                std::memcpy(out.mutable_data(), self.points().data(), self.points().size() * sizeof(double));
            }
            return out;
        })
        .def("find_simplex", [](const sp::Delaunay2D& self, nb::handle query_obj) -> nb::object {
            auto raw = b::as_array(query_obj);
            if (raw.ndim() == 1 && raw.shape(0) == 2) {
                auto q = b::as_c_array<double>(raw);
                return nb::int_(self.find_simplex_one(q.data()[0], q.data()[1]));
            }
            if (raw.ndim() != 2 || raw.shape(1) != 2) {
                throw nb::value_error("query_points must have shape (Q, 2) or (2,)");
            }
            auto q = b::as_c_array<double>(raw);
            const auto nq = static_cast<std::size_t>(q.shape(0));
            auto out = b::alloc_c_array<std::int64_t>({q.shape(0)});
            const double* qptr = q.data();
            std::int64_t* optr = out.mutable_data();
            {
                b::optional_gil_release release(nq >= 256);
                self.find_simplex(qptr, nq, optr);
            }
            return out;
        }, "query_points"_a);

    nb::class_<sp::Voronoi2D>(sub, "Voronoi")
        .def(nb::new_([](nb::handle points_obj) {
            auto pts = prepare_points_2d(points_obj, "points", 2);
            const auto n = static_cast<std::size_t>(pts.shape(0));
            const double* ptr = pts.data();
            nb::gil_scoped_release release;
            return std::make_unique<sp::Voronoi2D>(ptr, n);
        }), "points"_a)
        .def_prop_ro("vertices", [](const sp::Voronoi2D& self) {
            const auto nv = static_cast<Py_ssize_t>(self.num_vertices());
            auto out = b::alloc_c_array<double>({nv, Py_ssize_t{2}});
            if (nv > 0) {
                std::memcpy(out.mutable_data(), self.vertices().data(), self.vertices().size() * sizeof(double));
            }
            return out;
        })
        .def_prop_ro("regions", [](const sp::Voronoi2D& self) {
            nb::list outer;
            for (const auto& reg : self.regions()) {
                nb::list inner;
                for (std::int64_t idx : reg) {
                    inner.append(nb::int_(idx));
                }
                outer.append(std::move(inner));
            }
            return outer;
        })
        .def_prop_ro("ridge_points", [](const sp::Voronoi2D& self) {
            const auto nr = static_cast<Py_ssize_t>(self.num_ridges());
            auto out = b::alloc_c_array<std::int64_t>({nr, Py_ssize_t{2}});
            if (nr > 0) {
                std::memcpy(out.mutable_data(), self.ridge_points().data(), self.ridge_points().size() * sizeof(std::int64_t));
            }
            return out;
        })
        .def_prop_ro("ridge_vertices", [](const sp::Voronoi2D& self) {
            nb::list outer;
            for (const auto& rv : self.ridge_vertices()) {
                nb::list pair;
                pair.append(nb::int_(rv[0]));
                pair.append(nb::int_(rv[1]));
                outer.append(std::move(pair));
            }
            return outer;
        })
        .def_prop_ro("points", [](const sp::Voronoi2D& self) {
            const auto n = static_cast<Py_ssize_t>(self.num_points());
            auto out = b::alloc_c_array<double>({n, Py_ssize_t{2}});
            if (n > 0) {
                std::memcpy(out.mutable_data(), self.points().data(), self.points().size() * sizeof(double));
            }
            return out;
        });

    nb::class_<sp::ConvexHullND>(sub, "ConvexHull")
        .def(nb::new_([](nb::handle points_obj) {
            auto raw = b::as_array(points_obj, 2);
            if (raw.ndim() != 2 || (raw.shape(1) != 2 && raw.shape(1) != 3)) {
                throw nb::value_error("points must be a 2D array with shape (N, 2) or (N, 3)");
            }
            auto pts = b::as_c_array<double>(raw);
            const auto n = static_cast<std::size_t>(pts.shape(0));
            const auto d = static_cast<std::size_t>(pts.shape(1));
            const double* ptr = pts.data();
            nb::gil_scoped_release release;
            return std::make_unique<sp::ConvexHullND>(ptr, n, d);
        }), "points"_a)
        .def_prop_ro("vertices", [](const sp::ConvexHullND& self) {
            const auto nv = static_cast<Py_ssize_t>(self.vertices().size());
            auto out = b::alloc_c_array<std::int64_t>({nv});
            if (nv > 0) {
                std::memcpy(out.mutable_data(), self.vertices().data(), self.vertices().size() * sizeof(std::int64_t));
            }
            return out;
        })
        .def_prop_ro("simplices", [](const sp::ConvexHullND& self) {
            const auto nf = static_cast<Py_ssize_t>(self.num_simplices());
            const auto d = static_cast<Py_ssize_t>(self.dim());
            auto out = b::alloc_c_array<std::int64_t>({nf, d});
            if (nf > 0) {
                std::memcpy(out.mutable_data(), self.simplices().data(), self.simplices().size() * sizeof(std::int64_t));
            }
            return out;
        })
        .def_prop_ro("volume", &sp::ConvexHullND::volume)
        .def_prop_ro("area", &sp::ConvexHullND::area)
        .def_prop_ro("points", [](const sp::ConvexHullND& self) {
            const auto n = static_cast<Py_ssize_t>(self.num_points());
            const auto d = static_cast<Py_ssize_t>(self.dim());
            auto out = b::alloc_c_array<double>({n, d});
            if (n > 0) {
                std::memcpy(out.mutable_data(), self.points().data(), self.points().size() * sizeof(double));
            }
            return out;
        });

    for (const char* name : {"Delaunay", "Voronoi", "ConvexHull"}) {
        names.append(name);
    }
}

void bind_tilted_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("tilted_integral_image", &tilted_integral_image_py, "image"_a);
    names.append("tilted_integral_image");
}

void bind_histogram_exposure(nanobind::module_& sub, nanobind::list& names) {
    sub.def("histogram_nd", &histogram_nd_py,
            "image"_a, "bins"_a = 16, nb::kw_only(),
            "ranges"_a = nb::none(), "mask"_a = nb::none(), "density"_a = false);
    sub.def("backproject_histogram", &backproject_histogram_py,
            "image"_a, "hist"_a, nb::kw_only(),
            "ranges"_a = nb::none(), "scale"_a = 1.0);

    names.append("histogram_nd");
    names.append("backproject_histogram");
}
