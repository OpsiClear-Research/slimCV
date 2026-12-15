#include "bind_api_common.hpp"
#include "slimcv/codecs_tiff_hdr.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

struct PyByteSource {
    const std::uint8_t* ptr = nullptr;
    std::size_t size = 0;
    b::array arr_owner;
    std::string owned;
    Py_buffer view{};
    bool has_view = false;

    explicit PyByteSource(nb::handle obj) {
        if (PyBytes_Check(obj.ptr())) {
            char* c_ptr = nullptr;
            Py_ssize_t c_len = 0;
            if (PyBytes_AsStringAndSize(obj.ptr(), &c_ptr, &c_len) != 0) {
                throw nb::python_error();
            }
            ptr = reinterpret_cast<const std::uint8_t*>(c_ptr);
            size = static_cast<std::size_t>(c_len);
            return;
        }
        if (PyByteArray_Check(obj.ptr())) {
            ptr = reinterpret_cast<const std::uint8_t*>(PyByteArray_AS_STRING(obj.ptr()));
            size = static_cast<std::size_t>(PyByteArray_GET_SIZE(obj.ptr()));
            return;
        }
        if (PyArray_Check(obj.ptr())) {
            auto arr = nb::borrow<b::array>(obj);
            if (arr.ndim() != 1 || arr.dtype().num() != NPY_UBYTE) {
                throw nb::value_error("Encoded byte buffer array must be 1D uint8");
            }
            arr_owner = b::as_c_array<std::uint8_t>(arr);
            ptr = reinterpret_cast<const std::uint8_t*>(arr_owner.data());
            size = static_cast<std::size_t>(arr_owner.shape(0));
            return;
        }
        if (PyObject_CheckBuffer(obj.ptr())) {
            if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_SIMPLE) == 0) {
                has_view = true;
                ptr = static_cast<const std::uint8_t*>(view.buf);
                size = static_cast<std::size_t>(view.len);
                return;
            }
            PyErr_Clear();
            if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_FULL_RO) == 0) {
                const bool ok = (view.ndim <= 1 && view.itemsize == 1);
                PyBuffer_Release(&view);
                if (!ok) {
                    throw nb::value_error("Encoded byte buffer must be 1D uint8 bytes-like");
                }
                nb::object b_obj = nb::module_::import_("builtins").attr("bytes")(obj);
                auto raw = nb::cast<nb::bytes>(b_obj);
                owned.assign(raw.c_str(), raw.size());
                ptr = reinterpret_cast<const std::uint8_t*>(owned.data());
                size = owned.size();
                return;
            }
            PyErr_Clear();
        }
        throw nb::type_error("data must be bytes, bytearray, memoryview, or 1D uint8 ndarray");
    }

    ~PyByteSource() {
        if (has_view) {
            PyBuffer_Release(&view);
        }
    }

    PyByteSource(const PyByteSource&) = delete;
    PyByteSource& operator=(const PyByteSource&) = delete;
};

b::array native_contiguous(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

slimcv::PixelType tiff_pixel_type_from_typenum(int typenum) {
    switch (typenum) {
        case NPY_UBYTE: return slimcv::PixelType::uint8;
        case NPY_USHORT: return slimcv::PixelType::uint16;
        case NPY_SHORT: return slimcv::PixelType::int16;
        case NPY_FLOAT: return slimcv::PixelType::float32;
        case NPY_DOUBLE: return slimcv::PixelType::float64;
        default:
            throw nb::value_error(
                "Unsupported TIFF image dtype (expected uint8, uint16, int16, float32, or float64)");
    }
}

nb::object decode_tiff_py(nb::handle data) {
    PyByteSource src(data);
    slimcv::io::DecodedTiff res;
    {
        nb::gil_scoped_release release;
        res = slimcv::io::decode_tiff(src.ptr, src.size);
    }

    std::vector<Py_ssize_t> shape;
    if (res.is_stack) {
        shape.push_back(static_cast<Py_ssize_t>(res.depth));
    }
    shape.push_back(static_cast<Py_ssize_t>(res.height));
    shape.push_back(static_cast<Py_ssize_t>(res.width));
    if (res.channels > 1) {
        shape.push_back(static_cast<Py_ssize_t>(res.channels));
    }

    auto alloc_and_copy = [&]<typename T>() -> nb::object {
        auto arr = b::alloc_c_array<T>(shape);
        if (!res.data.empty()) {
            std::memcpy(arr.mutable_data(), res.data.data(), res.data.size());
        }
        return nb::cast<nb::object>(arr);
    };

    switch (res.dtype) {
        case slimcv::PixelType::uint8: return alloc_and_copy.template operator()<std::uint8_t>();
        case slimcv::PixelType::uint16: return alloc_and_copy.template operator()<std::uint16_t>();
        case slimcv::PixelType::int16: return alloc_and_copy.template operator()<std::int16_t>();
        case slimcv::PixelType::float32: return alloc_and_copy.template operator()<float>();
        case slimcv::PixelType::float64: return alloc_and_copy.template operator()<double>();
        default:
            throw nb::value_error("Unsupported decoded TIFF dtype");
    }
}

nb::bytes encode_tiff_py(nb::handle image, const std::string& compression) {
    auto arr = native_contiguous(image);
    const slimcv::PixelType pt = tiff_pixel_type_from_typenum(arr.dtype().num());
    const auto comp = slimcv::io::parse_tiff_compression(compression);

    std::size_t depth = 1;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;

    if (arr.ndim() == 2) {
        height = static_cast<std::size_t>(arr.shape(0));
        width = static_cast<std::size_t>(arr.shape(1));
    } else if (arr.ndim() == 3) {
        const std::size_t d0 = static_cast<std::size_t>(arr.shape(0));
        const std::size_t d1 = static_cast<std::size_t>(arr.shape(1));
        const std::size_t d2 = static_cast<std::size_t>(arr.shape(2));
        if (d2 == 1 || d2 == 3 || d2 == 4) {
            height = d0;
            width = d1;
            channels = d2;
        } else {
            depth = d0;
            height = d1;
            width = d2;
        }
    } else if (arr.ndim() == 4) {
        depth = static_cast<std::size_t>(arr.shape(0));
        height = static_cast<std::size_t>(arr.shape(1));
        width = static_cast<std::size_t>(arr.shape(2));
        channels = static_cast<std::size_t>(arr.shape(3));
    } else {
        throw nb::value_error("encode_tiff expects (H, W), (H, W, C), (Z, H, W), or (Z, H, W, C) array");
    }

    const void* ptr = arr.data();
    std::vector<std::uint8_t> encoded;
    {
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_tiff(ptr, pt, depth, height, width, channels, comp);
    }
    return nb::bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
}

nb::object decode_hdr_py(nb::handle data) {
    PyByteSource src(data);
    slimcv::io::DecodedHdr res;
    {
        nb::gil_scoped_release release;
        res = slimcv::io::decode_hdr(src.ptr, src.size);
    }
    auto out = b::alloc_c_array<float>(
        {static_cast<Py_ssize_t>(res.height), static_cast<Py_ssize_t>(res.width), 3});
    if (!res.data.empty()) {
        std::memcpy(out.mutable_data(), res.data.data(), res.data.size() * sizeof(float));
    }
    return nb::cast<nb::object>(out);
}

nb::bytes encode_hdr_py(nb::handle image) {
    auto arr = native_contiguous(image);
    if (arr.ndim() != 3 || arr.shape(2) != 3) {
        throw nb::value_error("encode_hdr expects an (H, W, 3) RGB image");
    }
    const int typenum = arr.dtype().num();
    if (typenum != NPY_FLOAT && typenum != NPY_DOUBLE) {
        throw nb::value_error("encode_hdr expects float32 or float64 image");
    }
    const slimcv::PixelType pt = (typenum == NPY_FLOAT)
        ? slimcv::PixelType::float32
        : slimcv::PixelType::float64;
    const auto height = static_cast<std::size_t>(arr.shape(0));
    const auto width = static_cast<std::size_t>(arr.shape(1));
    const void* ptr = arr.data();

    std::vector<std::uint8_t> encoded;
    {
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_hdr(ptr, pt, height, width);
    }
    return nb::bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
}

nb::object decode_exr_py(nb::handle data) {
    PyByteSource src(data);
    slimcv::io::DecodedExr res;
    {
        nb::gil_scoped_release release;
        res = slimcv::io::decode_exr(src.ptr, src.size);
    }
    std::vector<Py_ssize_t> shape{
        static_cast<Py_ssize_t>(res.height),
        static_cast<Py_ssize_t>(res.width),
    };
    if (res.channels > 1) {
        shape.push_back(static_cast<Py_ssize_t>(res.channels));
    }
    auto out = b::alloc_c_array<float>(shape);
    if (!res.data.empty()) {
        std::memcpy(out.mutable_data(), res.data.data(), res.data.size() * sizeof(float));
    }
    return nb::cast<nb::object>(out);
}

nb::bytes encode_exr_py(
    nb::handle image,
    const std::string& pixel_type,
    const std::string& compression) {
    auto arr = native_contiguous(image);
    const int typenum = arr.dtype().num();
    if (typenum == NPY_HALF) {
        arr = nb::cast<b::array>(arr.attr("astype")(nb::module_::import_("numpy").attr("float32")));
    } else if (typenum != NPY_FLOAT && typenum != NPY_DOUBLE) {
        throw nb::value_error("encode_exr expects float16, float32, or float64 image");
    }
    const slimcv::PixelType pt = (arr.dtype().num() == NPY_DOUBLE)
        ? slimcv::PixelType::float64
        : slimcv::PixelType::float32;

    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("encode_exr expects (H, W), (H, W, 1), (H, W, 3), or (H, W, 4) image");
    }
    const auto height = static_cast<std::size_t>(arr.shape(0));
    const auto width = static_cast<std::size_t>(arr.shape(1));
    const std::size_t channels = (arr.ndim() == 2) ? 1 : static_cast<std::size_t>(arr.shape(2));

    const auto exr_pt = slimcv::io::parse_exr_pixel_type(pixel_type);
    const auto exr_comp = slimcv::io::parse_exr_compression(compression);
    const void* ptr = arr.data();

    std::vector<std::uint8_t> encoded;
    {
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_exr(ptr, pt, height, width, channels, exr_pt, exr_comp);
    }
    return nb::bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
}

} // namespace

void bind_codecs_b_io(nanobind::module_& sub, nanobind::list& names) {
    sub.def("decode_tiff", &decode_tiff_py, "data"_a);
    names.append("decode_tiff");

    sub.def("encode_tiff", &encode_tiff_py, "image"_a, "compression"_a = "none");
    names.append("encode_tiff");

    sub.def("decode_hdr", &decode_hdr_py, "data"_a);
    names.append("decode_hdr");

    sub.def("encode_hdr", &encode_hdr_py, "image"_a);
    names.append("encode_hdr");

    sub.def("decode_exr", &decode_exr_py, "data"_a);
    names.append("decode_exr");

    sub.def("encode_exr", &encode_exr_py, "image"_a, "pixel_type"_a = "half", "compression"_a = "rle");
    names.append("encode_exr");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(decode_tiff, "data"),
        SLIMCV_EXPOSE_SIGNATURE(encode_tiff, "image, compression='none'"),
        SLIMCV_EXPOSE_SIGNATURE(decode_hdr, "data"),
        SLIMCV_EXPOSE_SIGNATURE(encode_hdr, "image"),
        SLIMCV_EXPOSE_SIGNATURE(decode_exr, "data"),
        SLIMCV_EXPOSE_SIGNATURE(encode_exr, "image, pixel_type='half', compression='rle'"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
