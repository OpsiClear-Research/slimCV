#include "bind_api_common.hpp"
#include "slimcv/feature_affine_cov.hpp"
#include "slimcv/medial_axis_3d.hpp"
#include "slimcv/topology_persistence.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_topology_measure(nanobind::module_& sub, nanobind::list& names);
void bind_medial_3d_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_affine_feature(nanobind::module_& sub, nanobind::list& names);

namespace {

template <class T>
void pack_nonzero_u8(const T* src, std::size_t n, std::vector<std::uint8_t>& dst) {
    dst.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = (src[i] != T(0)) ? std::uint8_t{1} : std::uint8_t{0};
    }
}

const std::uint8_t* extract_binary_u8(const b::array& arr, std::size_t n, std::vector<std::uint8_t>& owned) {
    if (n == 0) {
        return nullptr;
    }
    const int dt = arr.dtype().num();
    if ((dt == NPY_BOOL || dt == NPY_UINT8) && b::is_aligned_c(arr) && b::is_native_byteorder(arr.dtype())) {
        return static_cast<const std::uint8_t*>(arr.data());
    }
    if (dt == NPY_BOOL || dt == NPY_UINT8) {
        auto c_arr = b::as_c_array<std::uint8_t>(arr);
        owned.assign(c_arr.data(), c_arr.data() + n);
        return owned.data();
    }
    if (dt == NPY_INT32) {
        auto c_arr = b::as_c_array<std::int32_t>(arr);
        pack_nonzero_u8(c_arr.data(), n, owned);
        return owned.data();
    }
    if (dt == NPY_INT64) {
        auto c_arr = b::as_c_array<std::int64_t>(arr);
        pack_nonzero_u8(c_arr.data(), n, owned);
        return owned.data();
    }
    if (dt == NPY_FLOAT) {
        auto c_arr = b::as_c_array<float>(arr);
        pack_nonzero_u8(c_arr.data(), n, owned);
        return owned.data();
    }
    auto c_arr = b::as_c_array<double>(arr);
    pack_nonzero_u8(c_arr.data(), n, owned);
    return owned.data();
}

nb::list persistent_homology_py(
    nb::handle image_obj,
    nb::handle max_dim_obj,
    double persistence_threshold) {

    auto arr = b::as_array(image_obj);
    b::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error("persistent_homology: image must have real numeric or bool dtype");
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("persistent_homology: image must be 2D or 3D");
    }

    int max_dim = -1;
    if (!max_dim_obj.is_none()) {
        if (PyBool_Check(max_dim_obj.ptr()) || !PyIndex_Check(max_dim_obj.ptr())) {
            throw nb::type_error("persistent_homology: max_dim must be an integer or None");
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(max_dim_obj.ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (v < 0 || v > 16) {
            throw nb::value_error("persistent_homology: max_dim must be in [0, 16]");
        }
        max_dim = static_cast<int>(v);
    }

    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        if (arr.shape(d) < 0) {
            throw nb::value_error("persistent_homology: dimensions must be non-negative");
        }
        shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(arr.shape(d));
    }

    auto f64 = b::as_c_array<double>(arr);
    const double* data_ptr = (f64.size() > 0) ? f64.data() : nullptr;

    std::vector<std::vector<slimcv::PersistencePair>> diagrams;
    {
        nb::gil_scoped_release release;
        diagrams = slimcv::persistent_homology_cubical(
            data_ptr,
            std::span<const std::size_t>(shape.data(), shape.size()),
            max_dim,
            persistence_threshold);
    }

    nb::list out;
    for (const auto& pairs : diagrams) {
        const Py_ssize_t n_pairs = static_cast<Py_ssize_t>(pairs.size());
        auto pair_arr = b::alloc_c_array<double>({n_pairs, 2});
        double* dst = pair_arr.mutable_data();
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            dst[2 * i + 0] = pairs[i].birth;
            dst[2 * i + 1] = pairs[i].death;
        }
        out.append(std::move(pair_arr));
    }
    return out;
}

nb::tuple betti_numbers_py(nb::handle binary_image_obj) {
    auto arr = b::as_array(binary_image_obj);
    b::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error("betti_numbers: binary_image must have real numeric or bool dtype");
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("betti_numbers: binary_image must be 2D or 3D");
    }

    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    std::size_t n = 1;
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        if (arr.shape(d) < 0) {
            throw nb::value_error("betti_numbers: dimensions must be non-negative");
        }
        const std::size_t ext = static_cast<std::size_t>(arr.shape(d));
        shape[static_cast<std::size_t>(d)] = ext;
        n *= ext;
    }

    std::vector<std::uint8_t> owned;
    const std::uint8_t* ptr = extract_binary_u8(arr, n, owned);

    std::vector<std::int64_t> betti;
    {
        nb::gil_scoped_release release;
        betti = slimcv::betti_numbers_binary(ptr, std::span<const std::size_t>(shape.data(), shape.size()));
    }

    nb::list items;
    for (const std::int64_t bval : betti) {
        items.append(nb::int_(bval));
    }
    return nb::tuple(items);
}

nb::object medial_axis_3d_py(nb::handle image_obj, bool return_distance) {
    auto arr = b::as_array(image_obj);
    b::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error("medial_axis_3d: image must have real numeric or bool dtype");
    }
    if (arr.ndim() != 3) {
        throw nb::value_error("medial_axis_3d: image must be a 3D array");
    }

    const Py_ssize_t d_py = arr.shape(0);
    const Py_ssize_t h_py = arr.shape(1);
    const Py_ssize_t w_py = arr.shape(2);
    if (d_py < 0 || h_py < 0 || w_py < 0) {
        throw nb::value_error("medial_axis_3d: dimensions must be non-negative");
    }

    const std::size_t depth = static_cast<std::size_t>(d_py);
    const std::size_t rows = static_cast<std::size_t>(h_py);
    const std::size_t cols = static_cast<std::size_t>(w_py);
    const std::size_t n = depth * rows * cols;

    std::vector<std::uint8_t> owned;
    const std::uint8_t* ptr = extract_binary_u8(arr, n, owned);

    static_assert(sizeof(bool) == 1);
    auto skel_arr = b::alloc_c_array<bool>({d_py, h_py, w_py});
    auto* skel_ptr = reinterpret_cast<std::uint8_t*>(skel_arr.mutable_data());

    if (!return_distance) {
        {
            nb::gil_scoped_release release;
            slimcv::medial_axis_3d_into(ptr, depth, rows, cols, skel_ptr, nullptr);
        }
        return std::move(skel_arr);
    }

    auto dist_arr = b::alloc_c_array<double>({d_py, h_py, w_py});
    double* dist_ptr = dist_arr.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::medial_axis_3d_into(ptr, depth, rows, cols, skel_ptr, dist_ptr);
    }
    return nb::make_tuple(std::move(skel_arr), std::move(dist_arr));
}

slimcv::AffineRegionMethod parse_affine_method(const std::string& method_str) {
    std::string key = method_str;
    for (char& ch : key) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (key == "harris_affine") {
        return slimcv::AffineRegionMethod::harris_affine;
    }
    if (key == "hessian_affine") {
        return slimcv::AffineRegionMethod::hessian_affine;
    }
    throw nb::value_error(("detect_affine_regions: unsupported method '" + method_str +
                           "' (expected 'harris_affine' or 'hessian_affine')").c_str());
}

nb::tuple detect_affine_regions_py(
    nb::handle image_obj,
    const std::string& method_str,
    double threshold,
    int max_iters,
    double sigma_init,
    Py_ssize_t max_regions) {

    const auto method = parse_affine_method(method_str);
    if (max_regions < 0) {
        throw nb::value_error("detect_affine_regions: max_regions must be non-negative");
    }

    auto arr = b::as_array(image_obj);
    b::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error("detect_affine_regions: image must have real numeric or bool dtype");
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("detect_affine_regions: image must be 2D (H, W) or 3D (H, W, 3|4)");
    }

    const Py_ssize_t h_py = arr.shape(0);
    const Py_ssize_t w_py = arr.shape(1);
    if (h_py < 0 || w_py < 0) {
        throw nb::value_error("detect_affine_regions: image dimensions must be non-negative");
    }
    const std::size_t rows = static_cast<std::size_t>(h_py);
    const std::size_t cols = static_cast<std::size_t>(w_py);
    const std::size_t n = rows * cols;

    if (arr.ndim() == 3 && arr.shape(2) != 3 && arr.shape(2) != 4) {
        throw nb::value_error("detect_affine_regions: 3D image must have 3 (RGB) or 4 (RGBA) channels");
    }

    double int_scale = 1.0;
    const int num = arr.dtype().num();
    if (num == NPY_UINT8) int_scale = 1.0 / 255.0;
    else if (num == NPY_UINT16) int_scale = 1.0 / 65535.0;
    else if (num == NPY_INT8) int_scale = 1.0 / 127.0;
    else if (num == NPY_INT16) int_scale = 1.0 / 32767.0;

    std::vector<double> gray(n);
    if (n > 0) {
        auto f64 = b::as_c_array<double>(arr);
        const double* src = f64.data();
        if (arr.ndim() == 2) {
            for (std::size_t i = 0; i < n; ++i) {
                gray[i] = src[i] * int_scale;
            }
        } else {
            const std::size_t c = static_cast<std::size_t>(arr.shape(2));
            for (std::size_t i = 0; i < n; ++i) {
                const double* px = src + i * c;
                gray[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * int_scale;
            }
        }
    }

    slimcv::AffineRegionResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::detect_affine_regions(
            n > 0 ? gray.data() : nullptr,
            rows,
            cols,
            method,
            threshold,
            max_iters,
            sigma_init,
            static_cast<std::size_t>(max_regions));
    }

    const Py_ssize_t m = static_cast<Py_ssize_t>(res.count);
    auto kp_arr = b::alloc_c_array<double>({m, 2});
    auto sh_arr = b::alloc_c_array<double>({m, 2, 2});
    auto resp_arr = b::alloc_c_array<double>({m});

    if (m > 0) {
        std::memcpy(kp_arr.mutable_data(), res.keypoints.data(), res.keypoints.size() * sizeof(double));
        std::memcpy(sh_arr.mutable_data(), res.shapes.data(), res.shapes.size() * sizeof(double));
        std::memcpy(resp_arr.mutable_data(), res.responses.data(), res.responses.size() * sizeof(double));
    }

    return nb::make_tuple(std::move(kp_arr), std::move(sh_arr), std::move(resp_arr));
}

} // namespace

void bind_topology_measure(nanobind::module_& sub, nanobind::list& names) {
    sub.def("persistent_homology", &persistent_homology_py,
            "image"_a, nb::kw_only(), "max_dim"_a = nb::none(), "persistence_threshold"_a = 0.0);
    names.append("persistent_homology");

    sub.def("betti_numbers", &betti_numbers_py, "binary_image"_a);
    names.append("betti_numbers");

    static PyMethodDef topo_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(persistent_homology, "image, *, max_dim=None, persistence_threshold=0.0"),
        SLIMCV_EXPOSE_SIGNATURE(betti_numbers, "binary_image"),
    };
    for (auto& def : topo_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_medial_3d_morphology(nanobind::module_& sub, nanobind::list& names) {
    sub.def("medial_axis_3d", &medial_axis_3d_py,
            "image"_a, nb::kw_only(), "return_distance"_a = false);
    names.append("medial_axis_3d");

    static PyMethodDef medial_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(medial_axis_3d, "image, *, return_distance=False"),
    };
    for (auto& def : medial_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_affine_feature(nanobind::module_& sub, nanobind::list& names) {
    sub.def("detect_affine_regions", &detect_affine_regions_py,
            "image"_a, nb::kw_only(),
            "method"_a = "harris_affine",
            "threshold"_a = 1e-4,
            "max_iters"_a = 16,
            "sigma_init"_a = 1.6,
            "max_regions"_a = 500);
    names.append("detect_affine_regions");

    static PyMethodDef affine_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(detect_affine_regions, "image, *, method='harris_affine', threshold=1e-4, max_iters=16, sigma_init=1.6, max_regions=500"),
    };
    for (auto& def : affine_functions) {
        b::expose_signature(sub, def);
    }
}
