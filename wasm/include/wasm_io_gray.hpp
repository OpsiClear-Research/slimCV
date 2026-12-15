#pragma once

#include "wasm_ndarray.hpp"

namespace slimcv::wasm::io_data_future {

WasmArray decoded_gray_f64(const void* data, WasmDType dtype,
                           std::vector<std::size_t> spatial_shape, std::size_t channels);

} // namespace slimcv::wasm::io_data_future
