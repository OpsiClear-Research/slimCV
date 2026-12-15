#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace slimcv::detail {

/// Converts an integer or IEEE-754 floating-point value into an unsigned
/// order-preserving key suitable for LSD/MSD radix sorting.
template <class T>
inline auto order_preserving_radix_key(T value) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        std::uint32_t bits{};
        std::memcpy(&bits, &value, sizeof(bits));
        if (bits == 0x80000000u) bits = 0u;
        const std::uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return bits ^ mask;
    } else if constexpr (std::is_same_v<T, double>) {
        std::uint64_t bits{};
        std::memcpy(&bits, &value, sizeof(bits));
        constexpr std::uint64_t sign = std::uint64_t{1} << 63;
        if (bits == sign) bits = 0u;
        const std::uint64_t mask = (bits & sign) ? ~std::uint64_t{0} : sign;
        return bits ^ mask;
    } else {
        using U = std::make_unsigned_t<T>;
        constexpr U sign_bit =
            std::is_signed_v<T> ? U(U{1} << (std::numeric_limits<U>::digits - 1)) : U{0};
        return static_cast<U>(static_cast<U>(value) ^ sign_bit);
    }
}

/// Parallel/serial stable 8-bit LSD radix sort of 64-bit unsigned keys.
void radix_sort_u64(std::uint64_t* values, std::size_t count, int workers = 1);

/// Parallel/serial stable 8-bit LSD radix sort of 32-bit unsigned keys.
void radix_sort_u32(std::uint32_t* values, std::size_t count, int workers = 1);

/// Parallel/serial stable 8-bit LSD radix sort of (64-bit key, 64-bit index) pairs.
void radix_sort_pairs_u64(std::uint64_t* keys, std::size_t* indices, std::size_t count, int workers = 1);

/// Parallel/serial stable 8-bit LSD radix sort of (32-bit key, 64-bit index) pairs.
void radix_sort_pairs_u32(std::uint32_t* keys, std::size_t* indices, std::size_t count, int workers = 1);

}  // namespace slimcv::detail
