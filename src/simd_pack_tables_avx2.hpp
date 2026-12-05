#pragma once
#include <array>
#include <cstddef>

namespace slimcv::simd {
template<std::size_t Lanes> struct alignas(32) PackTable {
    std::array<std::array<int, 8>, std::size_t{1} << Lanes> indices{};
    std::array<unsigned char, std::size_t{1} << Lanes> counts{};
};

extern const PackTable<4> pack_table_4;
extern const PackTable<8> pack_table_8;

template<std::size_t Lanes> const PackTable<Lanes>& pack_table() {
    static_assert(Lanes == 4 || Lanes == 8);
    if constexpr (Lanes == 4) return pack_table_4;
    else return pack_table_8;
}
} // namespace slimcv::simd
