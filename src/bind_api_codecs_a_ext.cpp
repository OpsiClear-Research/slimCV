#include "bind_api_common.hpp"
#include "slimcv/codecs_png_jpeg.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

struct PyBufferGuard {
    Py_buffer view{};
    bool active = false;

    ~PyBufferGuard() {
        if (active) {
            PyBuffer_Release(&view);
        }
    }
};

template <typename DecodeFn>
nb::object decode_buffer_impl(nb::handle data_obj, DecodeFn&& decode_fn) {
    slimcv::io::DecodedImage decoded;
    if (PyBytes_Check(data_obj.ptr())) {
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(data_obj.ptr()));
        const auto len = static_cast<std::size_t>(PyBytes_GET_SIZE(data_obj.ptr()));
        if (len == 0) {
            throw nb::value_error("Encoded image buffer must not be empty");
        }
        nb::gil_scoped_release release;
        decoded = decode_fn(std::span<const std::uint8_t>(ptr, len));
    } else {
        PyBufferGuard guard;
        if (PyObject_GetBuffer(data_obj.ptr(), &guard.view, PyBUF_SIMPLE) != 0) {
            throw nb::python_error();
        }
        guard.active = true;
        if (guard.view.len <= 0) {
            throw nb::value_error("Encoded image buffer must not be empty");
        }
        const auto* ptr = static_cast<const std::uint8_t*>(guard.view.buf);
        const auto len = static_cast<std::size_t>(guard.view.len);
        std::vector<std::uint8_t> copy(ptr, ptr + len);
        nb::gil_scoped_release release;
        decoded = decode_fn(std::span<const std::uint8_t>(copy.data(), copy.size()));
    }

    std::vector<Py_ssize_t> shape{
        static_cast<Py_ssize_t>(decoded.height),
        static_cast<Py_ssize_t>(decoded.width)
    };
    if (decoded.channels > 1) {
        shape.push_back(static_cast<Py_ssize_t>(decoded.channels));
    }

    if (decoded.bit_depth == 16) {
        auto out = b::alloc_c_array<std::uint16_t>(shape);
        if (!decoded.data.empty()) {
            std::memcpy(out.mutable_data(), decoded.data.data(), decoded.data.size());
        }
        return out;
    }

    auto out = b::alloc_c_array<std::uint8_t>(shape);
    if (!decoded.data.empty()) {
        std::memcpy(out.mutable_data(), decoded.data.data(), decoded.data.size());
    }
    return out;
}

nb::object decode_png_py(nb::handle data) {
    return decode_buffer_impl(data, [](std::span<const std::uint8_t> bytes) {
        return slimcv::io::decode_png_bytes(bytes);
    });
}

nb::bytes encode_png_py(nb::handle image_obj, int compression_level) {
    auto arr = b::as_array(image_obj);
    b::check_array_storage_with_buffers(arr);

    if (arr.ndim() != 2 && !(arr.ndim() == 3 && arr.shape(2) >= 1 && arr.shape(2) <= 4)) {
        throw nb::value_error("encode_png expects (H, W) or (H, W, 1|2|3|4) image");
    }
    if (arr.shape(0) <= 0 || arr.shape(1) <= 0) {
        throw nb::value_error("encode_png requires non-empty image");
    }
    if (compression_level < 0 || compression_level > 9) {
        throw nb::value_error("compression_level must be in 0..9");
    }

    const std::size_t h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(arr.shape(1));
    const std::size_t ch = (arr.ndim() == 2) ? 1 : static_cast<std::size_t>(arr.shape(2));
    const int tnum = arr.dtype().num();

    std::vector<std::uint8_t> encoded;
    if (tnum == NPY_UINT8) {
        auto u8 = b::as_c_array<std::uint8_t>(arr, true, "encode_png expects contiguous uint8 image");
        const std::uint8_t* ptr = u8.data();
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_png_bytes(ptr, h, w, ch, 8, compression_level);
    } else if (tnum == NPY_UINT16) {
        auto u16 = b::as_c_array<std::uint16_t>(arr, true, "encode_png expects contiguous uint16 image");
        const std::uint16_t* ptr = u16.data();
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_png_bytes(ptr, h, w, ch, 16, compression_level);
    } else {
        throw nb::value_error("encode_png expects uint8 or uint16 image");
    }

    return nb::bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
}

nb::object decode_jpeg_py(nb::handle data) {
    return decode_buffer_impl(data, [](std::span<const std::uint8_t> bytes) {
        return slimcv::io::decode_jpeg_bytes(bytes);
    });
}

nb::bytes encode_jpeg_py(nb::handle image_obj, int quality, const std::string& subsampling) {
    auto arr = b::as_array(image_obj);
    b::check_array_storage_with_buffers(arr);

    if (arr.ndim() != 2 && !(arr.ndim() == 3 && (arr.shape(2) == 1 || arr.shape(2) == 3))) {
        throw nb::value_error("encode_jpeg expects (H, W), (H, W, 1), or (H, W, 3) image");
    }
    if (arr.shape(0) <= 0 || arr.shape(1) <= 0) {
        throw nb::value_error("encode_jpeg requires non-empty image");
    }
    if (arr.dtype().num() != NPY_UINT8) {
        throw nb::value_error("encode_jpeg expects uint8 image");
    }
    if (quality < 1 || quality > 100) {
        throw nb::value_error("quality must be in 1..100");
    }
    if (subsampling != "420" && subsampling != "444") {
        throw nb::value_error("subsampling must be '420' or '444'");
    }

    const std::size_t h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(arr.shape(1));
    const std::size_t ch = (arr.ndim() == 2) ? 1 : static_cast<std::size_t>(arr.shape(2));

    auto u8 = b::as_c_array<std::uint8_t>(arr, true, "encode_jpeg expects contiguous uint8 image");
    const std::uint8_t* ptr = u8.data();

    std::vector<std::uint8_t> encoded;
    {
        nb::gil_scoped_release release;
        encoded = slimcv::io::encode_jpeg_bytes(ptr, h, w, ch, quality, subsampling);
    }

    return nb::bytes(reinterpret_cast<const char*>(encoded.data()), encoded.size());
}

} // namespace

void bind_codecs_a_io(nanobind::module_& sub, nanobind::list& names);

void bind_codecs_a_io(nanobind::module_& sub, nanobind::list& names) {
    sub.def("decode_png", &decode_png_py, "data"_a);
    names.append("decode_png");

    sub.def("encode_png", &encode_png_py, "image"_a, "compression_level"_a = 6);
    names.append("encode_png");

    sub.def("decode_jpeg", &decode_jpeg_py, "data"_a);
    names.append("decode_jpeg");

    sub.def("encode_jpeg", &encode_jpeg_py,
            "image"_a, "quality"_a = 90, "subsampling"_a = "420");
    names.append("encode_jpeg");

    static PyMethodDef codecs_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(decode_png, "data"),
        SLIMCV_EXPOSE_SIGNATURE(encode_png, "image, compression_level=6"),
        SLIMCV_EXPOSE_SIGNATURE(decode_jpeg, "data"),
        SLIMCV_EXPOSE_SIGNATURE(encode_jpeg, "image, quality=90, subsampling='420'"),
    };
    for (auto& def : codecs_functions) {
        b::expose_signature(sub, def);
    }
}
