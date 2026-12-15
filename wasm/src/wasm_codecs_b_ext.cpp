#include "wasm_io_gray.hpp"
#include "slimcv/codecs_tiff_hdr.hpp"

#include <emscripten/bind.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::codecs_b_ext {

namespace {

WasmInputView require_byte_buffer(std::uintptr_t ptr, int dt, const std::vector<double>& sh, const char* fn) {
    const auto iv = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (iv.dtype != WasmDType::UInt8 || iv.shape.size() != 1) {
        throw std::invalid_argument(std::string(fn) + " expects a 1D uint8 byte buffer");
    }
    return iv;
}

WasmArray io_decode_tiff(std::uintptr_t ptr, int dt, const std::vector<double>& sh, bool as_gray) {
    const auto iv = require_byte_buffer(ptr, dt, sh, "io_decode_tiff");
    const auto res = slimcv::io::decode_tiff(iv.as_typed<std::uint8_t>(), iv.n);

    std::vector<std::size_t> out_shape;
    if (res.is_stack) {
        out_shape.push_back(res.depth);
    }
    out_shape.push_back(res.height);
    out_shape.push_back(res.width);
    const auto dtype = from_pixel_type(res.dtype);
    if (res.channels > 1) {
        if (as_gray) {
            return io_data_future::decoded_gray_f64(res.data.data(), dtype, std::move(out_shape), res.channels);
        }
        out_shape.push_back(res.channels);
    }

    WasmArray out(dtype, std::move(out_shape));
    if (!res.data.empty()) {
        std::memcpy(out.bytes.data(), res.data.data(), res.data.size());
    }
    return out;
}

WasmArray io_encode_tiff(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::string& compression) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.dtype != WasmDType::UInt8 &&
        iv.dtype != WasmDType::UInt16 &&
        iv.dtype != WasmDType::Int16 &&
        iv.dtype != WasmDType::Float32 &&
        iv.dtype != WasmDType::Float64) {
        throw std::invalid_argument(
            "io_encode_tiff supports uint8, uint16, int16, float32, and float64 images");
    }

    std::size_t depth = 1;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;

    if (iv.shape.size() == 2) {
        height = iv.shape[0];
        width = iv.shape[1];
    } else if (iv.shape.size() == 3) {
        const std::size_t d0 = iv.shape[0];
        const std::size_t d1 = iv.shape[1];
        const std::size_t d2 = iv.shape[2];
        if (d2 == 1 || d2 == 3 || d2 == 4) {
            height = d0;
            width = d1;
            channels = d2;
        } else {
            depth = d0;
            height = d1;
            width = d2;
        }
    } else if (iv.shape.size() == 4) {
        depth = iv.shape[0];
        height = iv.shape[1];
        width = iv.shape[2];
        channels = iv.shape[3];
    } else {
        throw std::invalid_argument(
            "io_encode_tiff expects (H, W), (H, W, C), (Z, H, W), or (Z, H, W, C) array");
    }

    const auto comp = slimcv::io::parse_tiff_compression(compression);
    const auto encoded = slimcv::io::encode_tiff(
        iv.ptr, to_pixel_type(iv.dtype), depth, height, width, channels, comp);
    return WasmArray::from_vector(encoded, {encoded.size()});
}

WasmArray io_decode_hdr(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto iv = require_byte_buffer(ptr, dt, sh, "io_decode_hdr");
    const auto res = slimcv::io::decode_hdr(iv.as_typed<std::uint8_t>(), iv.n);
    return WasmArray::from_vector(res.data, {res.height, res.width, 3});
}

WasmArray io_encode_hdr(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 3 || iv.shape[2] != 3) {
        throw std::invalid_argument("io_encode_hdr expects an (H, W, 3) RGB image");
    }
    if (iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64) {
        throw std::invalid_argument("io_encode_hdr expects float32 or float64 image");
    }
    const auto encoded = slimcv::io::encode_hdr(
        iv.ptr, to_pixel_type(iv.dtype), iv.shape[0], iv.shape[1]);
    return WasmArray::from_vector(encoded, {encoded.size()});
}

WasmArray io_decode_exr(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto iv = require_byte_buffer(ptr, dt, sh, "io_decode_exr");
    const auto res = slimcv::io::decode_exr(iv.as_typed<std::uint8_t>(), iv.n);
    std::vector<std::size_t> out_shape{res.height, res.width};
    if (res.channels > 1) {
        out_shape.push_back(res.channels);
    }
    return WasmArray::from_vector(res.data, out_shape);
}

WasmArray io_encode_exr(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::string& pixel_type,
    const std::string& compression) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument(
            "io_encode_exr expects (H, W), (H, W, 1), (H, W, 3), or (H, W, 4) image");
    }
    if (iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64) {
        throw std::invalid_argument("io_encode_exr expects float32 or float64 image");
    }
    const std::size_t height = iv.shape[0];
    const std::size_t width = iv.shape[1];
    const std::size_t channels = (iv.shape.size() == 2) ? 1 : iv.shape[2];
    const auto exr_pt = slimcv::io::parse_exr_pixel_type(pixel_type);
    const auto exr_comp = slimcv::io::parse_exr_compression(compression);
    const auto encoded = slimcv::io::encode_exr(
        iv.ptr, to_pixel_type(iv.dtype), height, width, channels, exr_pt, exr_comp);
    return WasmArray::from_vector(encoded, {encoded.size()});
}

} // namespace

} // namespace slimcv::wasm::codecs_b_ext

EMSCRIPTEN_BINDINGS(slimcv_codecs_b_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::codecs_b_ext;

    function("io_decode_tiff", &io_decode_tiff);
    function("io_encode_tiff", &io_encode_tiff);
    function("io_decode_hdr", &io_decode_hdr);
    function("io_encode_hdr", &io_encode_hdr);
    function("io_decode_exr", &io_decode_exr);
    function("io_encode_exr", &io_encode_exr);
}
