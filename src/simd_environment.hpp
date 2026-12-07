#pragma once
#include <cstdlib>

namespace slimcv::detail {
inline bool simd_enabled_by_environment() {
#ifdef _MSC_VER
    char* value = nullptr;
    std::size_t length = 0;
    const bool disabled = _dupenv_s(&value, &length, "SLIMCV_DISABLE_SIMD") == 0 && value != nullptr;
    std::free(value);
    return !disabled;
#else
    return std::getenv("SLIMCV_DISABLE_SIMD") == nullptr;
#endif
}
}
