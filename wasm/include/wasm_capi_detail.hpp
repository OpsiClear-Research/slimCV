#pragma once

#include "wasm_ndarray.hpp"
#include <cstddef>
#include <cstdint>

namespace slimcv::wasm::capi_detail {

int invert_buffer(const void* src, void* dst, std::size_t n, WasmDType dt, bool signed_float);
int transpose_2d_raw(std::uintptr_t src_ptr, std::uintptr_t dst_ptr, WasmDType dt, std::size_t rows, std::size_t cols);
int rgb2gray_raw(const void* src, WasmDType dt, std::size_t pixels, void* dst);
int sobel_2d_reflect_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w, void* dst);
int gaussian_2d_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w,
                    double sr, double sc, int mode_code, double cval,
                    double truncate, bool preserve_range, int out_dt_code, void* dst);
int median_3x3_raw(const void* src, WasmDType dt, std::size_t h, std::size_t w,
                   bool cross_only, int mode_code, double cval, void* dst);
int adjust_gamma_f64_raw(const double* src, std::size_t n, double gamma, double gain, double* dst);
std::size_t label_bool_2d_raw(const std::uint8_t* keys, std::int32_t* output,
                              std::size_t rows, std::size_t width,
                              std::uint8_t bg_val, bool diagonal);
int binary_erosion_2d_raw(const std::uint8_t* src, std::uint8_t* dst,
                          std::size_t h, std::size_t w,
                          const std::uint8_t* fp_u8, std::size_t fh, std::size_t fw,
                          int mode_code);

} // namespace slimcv::wasm::capi_detail
