#include "wasm_capi_detail.hpp"
#include <emscripten/emscripten.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>

namespace {

bool valid_dtype_code(int dt_code, slimcv::wasm::WasmDType& out_dt) {
    if (dt_code < 0 || dt_code > static_cast<int>(slimcv::wasm::WasmDType::Complex128)) {
        return false;
    }
    out_dt = static_cast<slimcv::wasm::WasmDType>(dt_code);
    return true;
}

bool safe_mul(std::size_t a, std::size_t b, std::size_t& out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
int slimcv_invert_raw(std::uintptr_t in_ptr, int dt_code, std::size_t n, int signed_float, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        if (n > 0 && (in_ptr == 0 || out_ptr == 0)) return -1;
        if (n == 0) return 0;
        return slimcv::wasm::capi_detail::invert_buffer(
            reinterpret_cast<const void*>(in_ptr),
            reinterpret_cast<void*>(out_ptr),
            n,
            dt,
            signed_float != 0);
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_transpose_2d_raw(std::uintptr_t in_ptr, int dt_code, std::size_t rows, std::size_t cols, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        if (rows == 0 || cols == 0) return 0;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        return slimcv::wasm::capi_detail::transpose_2d_raw(in_ptr, out_ptr, dt, rows, cols);
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_rgb2gray_2d_raw(std::uintptr_t in_ptr, int dt_code, std::size_t h, std::size_t w, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        std::size_t pixels = 0;
        if (!safe_mul(h, w, pixels)) return -1;
        if (pixels == 0) return 0;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        return slimcv::wasm::capi_detail::rgb2gray_raw(
            reinterpret_cast<const void*>(in_ptr),
            dt,
            pixels,
            reinterpret_cast<void*>(out_ptr));
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_sobel_2d_raw(std::uintptr_t in_ptr, int dt_code, std::size_t h, std::size_t w, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        std::size_t total = 0;
        if (!safe_mul(h, w, total) || h == 0 || w == 0) return -1;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        return slimcv::wasm::capi_detail::sobel_2d_reflect_raw(
            reinterpret_cast<const void*>(in_ptr),
            dt,
            h,
            w,
            reinterpret_cast<void*>(out_ptr));
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_gaussian_2d_raw(std::uintptr_t in_ptr, int dt_code, std::size_t h, std::size_t w,
                        double sr, double sc, int mode_code, double cval,
                        double truncate, int preserve_range, int out_dt_code, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        std::size_t total = 0;
        if (!safe_mul(h, w, total) || h == 0 || w == 0) return -1;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        return slimcv::wasm::capi_detail::gaussian_2d_raw(
            reinterpret_cast<const void*>(in_ptr),
            dt,
            h,
            w,
            sr,
            sc,
            mode_code,
            cval,
            truncate,
            preserve_range != 0,
            out_dt_code,
            reinterpret_cast<void*>(out_ptr));
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_median_3x3_raw(std::uintptr_t in_ptr, int dt_code, std::size_t h, std::size_t w,
                       int is_cross, int mode_code, double cval, std::uintptr_t out_ptr) {
    try {
        slimcv::wasm::WasmDType dt{};
        if (!valid_dtype_code(dt_code, dt)) return -1;
        std::size_t total = 0;
        if (!safe_mul(h, w, total) || h < 3 || w < 3) return -1;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        return slimcv::wasm::capi_detail::median_3x3_raw(
            reinterpret_cast<const void*>(in_ptr),
            dt,
            h,
            w,
            is_cross != 0,
            mode_code,
            cval,
            reinterpret_cast<void*>(out_ptr));
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_adjust_gamma_f64_raw(std::uintptr_t in_ptr, std::size_t n, double gamma, double gain, std::uintptr_t out_ptr) {
    try {
        if (!std::isfinite(gamma) || !std::isfinite(gain) || gamma < 0.0 || gain < 0.0) {
            return -2;
        }
        if (n > 0 && (in_ptr == 0 || out_ptr == 0)) return -1;
        if (n == 0) return 0;
        return slimcv::wasm::capi_detail::adjust_gamma_f64_raw(
            reinterpret_cast<const double*>(in_ptr),
            n,
            gamma,
            gain,
            reinterpret_cast<double*>(out_ptr));
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_label_bool_2d_raw(std::uintptr_t in_ptr, std::size_t h, std::size_t w,
                          int bg_val, int conn, std::uintptr_t out_ptr, std::uintptr_t out_num_ptr) {
    try {
        std::size_t total = 0;
        if (!safe_mul(h, w, total) || total == 0 ||
            total >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return -1;
        }
        if (in_ptr == 0 || out_ptr == 0 || out_num_ptr == 0) return -1;
        if (conn < 1 || conn > 2) return -1;
        const std::uint8_t bg = (bg_val == 1) ? 1 : 0;
        const std::size_t num = slimcv::wasm::capi_detail::label_bool_2d_raw(
            reinterpret_cast<const std::uint8_t*>(in_ptr),
            reinterpret_cast<std::int32_t*>(out_ptr),
            h,
            w,
            bg,
            conn == 2);
        *reinterpret_cast<double*>(out_num_ptr) = static_cast<double>(num);
        return 0;
    } catch (...) {
        return -2;
    }
}

EMSCRIPTEN_KEEPALIVE
int slimcv_binary_erosion_2d_raw(std::uintptr_t in_ptr, std::size_t h, std::size_t w,
                              std::uintptr_t fp_ptr, std::size_t fh, std::size_t fw,
                              int mode_code, std::uintptr_t out_ptr) {
    try {
        std::size_t total = 0;
        if (!safe_mul(h, w, total) || h < 3 || w < 3) return -1;
        if (in_ptr == 0 || out_ptr == 0) return -1;
        if (fp_ptr != 0) {
            std::size_t fp_n = 0;
            if (!safe_mul(fh, fw, fp_n) || fh == 0 || fw == 0 || fp_n > 256) return -1;
        }
        return slimcv::wasm::capi_detail::binary_erosion_2d_raw(
            reinterpret_cast<const std::uint8_t*>(in_ptr),
            reinterpret_cast<std::uint8_t*>(out_ptr),
            h,
            w,
            reinterpret_cast<const std::uint8_t*>(fp_ptr),
            fh,
            fw,
            mode_code);
    } catch (...) {
        return -2;
    }
}

} // extern "C"
