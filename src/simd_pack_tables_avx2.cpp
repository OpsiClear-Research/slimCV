#include "simd_pack_tables_avx2.hpp"

namespace slimcv::simd {
namespace {
template<std::size_t Lanes> consteval PackTable<Lanes> make_pack_table() {
    PackTable<Lanes> table;
    constexpr auto words_per_lane = 8 / Lanes;
    for (std::size_t mask = 0; mask < table.indices.size(); ++mask) {
        std::size_t position = 0;
        // Pack selected lanes first, preserving order within both groups.
        for (int selected = 1; selected >= 0; --selected) {
            for (std::size_t lane = 0; lane < Lanes; ++lane) {
                if (bool(mask & (std::size_t{1} << lane)) != bool(selected)) continue;
                for (std::size_t word = 0; word < words_per_lane; ++word)
                    table.indices[mask][position++] = int(lane * words_per_lane + word);
                if (selected) ++table.counts[mask];
            }
        }
    }
    return table;
}
} // namespace

extern constinit const PackTable<4> pack_table_4 = make_pack_table<4>();
extern constinit const PackTable<8> pack_table_8 = make_pack_table<8>();
} // namespace slimcv::simd
