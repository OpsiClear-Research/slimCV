#include "wasm_io_gray.hpp"
#include "slimcv/codecs_png_jpeg.hpp"

#include <emscripten/bind.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::codecs_a {

namespace {

WasmArray decoded_to_wasm_array(const slimcv::io::DecodedImage& img, bool as_gray) {
    std::vector<std::size_t> shape{img.height, img.width};
    const WasmDType dt = (img.bit_depth == 16) ? WasmDType::UInt16 : WasmDType::UInt8;
    if (img.channels > 1) {
        if (as_gray) {
            return io_data_future::decoded_gray_f64(img.data.data(), dt, std::move(shape), img.channels);
        }
        shape.push_back(img.channels);
    }
    WasmArray out(dt, std::move(shape));
    if (!img.data.empty()) {
        std::memcpy(out.bytes.data(), img.data.data(), img.data.size());
    }
    return out;
}

WasmArray io_decode_png(std::uintptr_t ptr, std::size_t len, bool as_gray) {
    if (!ptr || len == 0) {
        throw std::invalid_argument("Empty PNG buffer");
    }
    const auto* raw = reinterpret_cast<const std::uint8_t*>(ptr);
    const auto decoded = slimcv::io::decode_png_bytes(std::span<const std::uint8_t>(raw, len));
    return decoded_to_wasm_array(decoded, as_gray);
}

WasmArray io_encode_png(
    std::uintptr_t ptr,
    int dtype_code,
    const std::vector<double>& shape_js,
    int compression_level) {
    const auto iv = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (iv.dtype != WasmDType::UInt8 && iv.dtype != WasmDType::UInt16) {
        throw std::invalid_argument("PNG encoder expects uint8 or uint16 image");
    }
    if (iv.shape.size() != 2 && !(iv.shape.size() == 3 && iv.shape[2] >= 1 && iv.shape[2] <= 4)) {
        throw std::invalid_argument("PNG encoder expects (H, W) or (H, W, 1|2|3|4)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 2) ? 1 : iv.shape[2];
    const int bit_depth = (iv.dtype == WasmDType::UInt16) ? 16 : 8;

    const auto encoded = slimcv::io::encode_png_bytes(iv.ptr, h, w, ch, bit_depth, compression_level);
    return WasmArray::from_vector(encoded, {encoded.size()});
}

WasmArray io_decode_jpeg(std::uintptr_t ptr, std::size_t len) {
    if (!ptr || len == 0) {
        throw std::invalid_argument("Empty JPEG buffer");
    }
    const auto* raw = reinterpret_cast<const std::uint8_t*>(ptr);
    const auto decoded = slimcv::io::decode_jpeg_bytes(std::span<const std::uint8_t>(raw, len));
    return decoded_to_wasm_array(decoded, false);
}

WasmArray io_encode_jpeg(
    std::uintptr_t ptr,
    int dtype_code,
    const std::vector<double>& shape_js,
    int quality,
    const std::string& subsampling) {
    const auto iv = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (iv.dtype != WasmDType::UInt8) {
        throw std::invalid_argument("JPEG encoder expects uint8 image");
    }
    if (iv.shape.size() != 2 && !(iv.shape.size() == 3 && (iv.shape[2] == 1 || iv.shape[2] == 3))) {
        throw std::invalid_argument("JPEG encoder expects (H, W), (H, W, 1), or (H, W, 3)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 2) ? 1 : iv.shape[2];

    const auto encoded = slimcv::io::encode_jpeg_bytes(
        static_cast<const std::uint8_t*>(iv.ptr), h, w, ch, quality, subsampling);
    return WasmArray::from_vector(encoded, {encoded.size()});
}

} // namespace

} // namespace slimcv::wasm::codecs_a

EMSCRIPTEN_BINDINGS(slimcv_codecs_a_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::codecs_a;

    function("io_decode_png", &io_decode_png);
    function("io_encode_png", &io_encode_png);
    function("io_decode_jpeg", &io_decode_jpeg);
    function("io_encode_jpeg", &io_encode_jpeg);
}
