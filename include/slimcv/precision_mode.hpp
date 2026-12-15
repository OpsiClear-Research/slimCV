#pragma once

namespace slimcv {

/// Controls whether a kernel prioritizes bit-exact legacy reference parity
/// (`precise`) or mathematically optimal fast execution (`fast`).
enum class PrecisionMode {
    precise,
    fast,
};

}  // namespace slimcv
